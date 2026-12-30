"""wildwatch study: features -> classifier -> every table in results/."""
from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score

from .classify import center_by_site, em_prior_shift, fit_probe
from .data import load, location_sets
from .estimators import Site
from .study import run_site, summarise

ANN = Path("data/annotations/eccv_18_annotation_files")


def load_features(files: list[Path], file_names: pd.Series) -> tuple[np.ndarray, np.ndarray]:
    """Features in table order, and a mask of images that have one."""
    parts = [np.load(f) for f in files]
    names = np.concatenate([p["names"] for p in parts])
    if len(set(names)) != len(names):
        raise ValueError("an image appears in two shards")
    x = np.concatenate([p["feats"] for p in parts])
    row = pd.Series(np.arange(len(names)), index=names).reindex(file_names)
    have = row.notna().to_numpy()
    out = np.zeros((len(file_names), x.shape[1]), np.float32)
    out[have] = x[row[have].astype(int)]
    return out, have


def split_masks(im: pd.DataFrame, seed=0):
    """Fit = train + half the cis_val bursts (the only seen source of empties)."""
    val = im.split == "cis_val"
    seqs = np.sort(im.seq_id[val].unique())
    half = set(np.random.default_rng(seed).permutation(seqs)[: len(seqs) // 2])
    first = val & im.seq_id.isin(half)
    return ((im.split == "train") | first).to_numpy(), (val & ~first).to_numpy()


def _job(a):
    return run_site(*a[:-1], reps=a[-1])


def study(out: Path, reps: int, workers: int) -> None:
    out.mkdir(parents=True, exist_ok=True)
    im, y, names = load(ANN)
    x, have = load_features(sorted(Path("data").glob("features_*.npz")), im.file_name)
    print(f"{have.sum()} of {len(im)} images have features")
    im, y, x = im[have].reset_index(drop=True), y[have], x[have]
    seen, unseen = location_sets(im)
    loc = im.location.to_numpy()
    fit, val = split_masks(im)
    where = {**{v: "seen" for v in seen}, **{v: "unseen" for v in unseen}}
    evals = {v: (loc == v) & ((im.split == "cis_test").to_numpy() | (where[v] == "unseen")) for v in where}
    sp, meta, raw, acc, tables = names[1:], {}, [], [], []

    for variant, seed in [("centred", 0), ("plain", 0), ("centred", 1), ("centred", 2)]:
        z = center_by_site(x, loc) if variant == "centred" else x
        predict, info = fit_probe(z[fit], y[fit], z[val], y[val], seed)
        p = predict(z)
        meta[f"{variant}_{seed}"] = info
        prior = p[fit].mean(0)
        jobs = []
        for v, k in evals.items():
            top = np.eye(len(names))[p[k].argmax(1)]
            em = em_prior_shift(p[k], prior)
            t = y[k].mean(0)
            acc.append((variant, seed, where[v], v, k.sum(), (y[k] * top).sum(1).mean(),
                        balanced_accuracy_score(y[k].argmax(1), p[k].argmax(1))))
            for j, s in enumerate(names):
                if j:
                    raw.append((variant, seed, where[v], v, s, t[j], top.mean(0)[j], p[k].mean(0)[j], em.mean(0)[j]))
            jobs.append((Site.from_images(im.seq_id[k].to_numpy(), y[k][:, 1:], p[k][:, 1:]), sp, v, reps))
        with ProcessPoolExecutor(workers) as ex:
            t = pd.concat(ex.map(_job, [(a, b, c, r) for a, b, c, r in jobs]))
        tables.append(t.assign(variant=variant, seed=seed, where=t.location.map(where)))
        print(variant, seed, info, flush=True)
        if (variant, seed) == ("centred", 0):
            np.savez("data/predictions.npz", p=p.astype(np.float32), id=im.id.to_numpy(str))

    raw = pd.DataFrame(raw, columns=["variant", "seed", "where", "location", "species", "truth", "count", "soft", "em"])
    acc = pd.DataFrame(acc, columns=["variant", "seed", "where", "location", "images", "accuracy", "balanced_accuracy"])
    full = pd.concat(tables)
    raw.to_csv(out / "raw_counts.csv", index=False, float_format="%.6g")
    acc.to_csv(out / "accuracy.csv", index=False, float_format="%.6g")
    full.to_csv(out / "intervals_full.csv.gz", index=False, float_format="%.5g")
    summarise(full, ("variant", "seed", "where", "budget", "method", "stratum")).to_csv(
        out / "intervals.csv", index=False, float_format="%.5g")
    meta |= dict(images=int(have.sum()), fit=int(fit.sum()), val=int(val.sum()), reps=reps)
    (out / "meta.json").write_text(json.dumps(meta, indent=2))
    print(verdicts(raw, full))


def verdicts(raw: pd.DataFrame, full: pd.DataFrame) -> str:
    """Score each hypothesis against the wording it was given in advance."""
    out = []
    here = raw[raw.truth > 0]
    for (v, s), g in here.groupby(["variant", "seed"]):
        e = {c: (g[c] - g.truth).abs().groupby([g["where"], g.location]).mean().groupby(level=0).mean() for c in ("count", "soft", "em")}
        out.append(f"H1 {v}/{s}: count MAE seen {e['count']['seen']:.4f} unseen {e['count']['unseen']:.4f} "
                   f"ratio {e['count']['unseen'] / e['count']['seen']:.2f} | unseen soft {e['soft']['unseen']:.4f} em {e['em']['unseen']:.4f}")
    u = full[full["where"] == "unseen"]
    p = u[(u.variant == "centred") & (u.seed == 0)]

    def cov(m, b, st):
        return p[(p.method == m) & (p.budget == b) & (p.stratum == st)].groupby("location").coverage.mean().mean()

    out.append(f"H2 common@100: iid {cov('ppi_iid', 100, 'common'):.3f} cluster {cov('ppi_cluster', 100, 'common'):.3f}")
    out.append(f"H3 rare@50: cluster {cov('ppi_cluster', 50, 'rare (<5%)'):.3f} guarded {cov('ppi_guarded', 50, 'rare (<5%)'):.3f}")
    for (v, s), g in u[(u.budget == 100) & (u.stratum == "common")].groupby(["variant", "seed"]):
        w = g.pivot_table(index="location", columns="method", values="mse")
        r = w.labels_cluster / w.ppi_cluster
        out.append(f"H4 {v}/{s}: MSE ratio mean {r.mean():.2f}, per site {r.round(2).to_dict()}")
    t = p[(p.budget == 50) & (p.method == "labels_cluster") & (p.truth > 0)]
    out.append(f"H5: labels-only@50 mean abs err {t.groupby('location').abs_err.mean().mean():.4f} rmse {np.sqrt(t.groupby('location').mse.mean().mean()):.4f}")
    return "\n".join(out)


def main() -> None:
    a = argparse.ArgumentParser(prog="wildwatch")
    a.add_argument("command", choices=["study"])
    a.add_argument("--out", type=Path, default=Path("results"))
    a.add_argument("--reps", type=int, default=1000)
    a.add_argument("--workers", type=int, default=6)
    k = a.parse_args()
    study(k.out, k.reps, k.workers)


if __name__ == "__main__":
    main()
