"""Score the detector-based classifier: accuracy, 'sure' threshold, intervals."""
from __future__ import annotations

import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from .cli import ANN, _job, split_masks
from .data import load, location_sets
from .estimators import Site
from .study import summarise

OUT = Path("results/detector")


def threshold(score: np.ndarray, right: np.ndarray, target=0.95, least=50) -> float:
    """Lowest score above which accuracy is at least the target."""
    o = np.argsort(-score)
    acc = np.cumsum(right[o]) / np.arange(1, len(o) + 1)
    ok = np.flatnonzero((acc >= target) & (np.arange(len(o)) >= least))
    return float(score[o][ok[-1]]) if len(ok) else 1.0


def main(reps=1000, workers=5) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    im, y, names = load(ANN)
    z = np.load("data/predictions_v2.npz")
    row = pd.Series(np.arange(len(im)), index=im.id)[z["id"]].to_numpy()
    p = z["p"]
    _, val = split_masks(im)
    val, im, y = val[row], im.iloc[row].reset_index(drop=True), y[row]
    top = p.argmax(1)
    right = y[np.arange(len(y)), top] > 0
    score = p.max(1) / p.sum(1)
    # "Empty" is never called sure: with no box found, the score says nothing about
    # an animal the detector missed.
    sure = top != 0
    t = threshold(score[val & sure], right[val & sure])
    score = np.where(sure, score, 0.0)
    Path("models/threshold.json").write_text(json.dumps(dict(threshold=round(t, 4))))
    seen, unseen = location_sets(im.assign(split=im.split.replace("cis_test", "train")))
    loc, sp = im.location.to_numpy(), im.split.to_numpy()
    rows, jobs, raw = [], [], []
    for where, sites in (("seen", seen), ("unseen", unseen)):
        for v in sites:
            k = (loc == v) & ((sp == "cis_test") | (where == "unseen"))
            s = score[k] >= t
            truth, count = y[k].mean(0)[1:], np.bincount(top[k], minlength=len(names))[1:] / k.sum()
            here = truth > 0
            rows.append((where, v, k.sum(), right[k].mean(), s.mean(), right[k][s].mean(), np.abs(count - truth)[here].mean()))
            raw += [(where, v, n, a, b) for n, a, b in zip(names[1:], truth, count)]
            jobs.append((Site.from_images(im.seq_id[k].to_numpy(), y[k][:, 1:], p[k][:, 1:]), names[1:], v, reps))
    acc = pd.DataFrame(rows, columns=["where", "location", "images", "accuracy", "sure_share", "sure_accuracy", "count_mae"])
    with ProcessPoolExecutor(workers) as ex:
        full = pd.concat(ex.map(_job, jobs))
    full["where"] = np.where(full.location.isin(seen), "seen", "unseen")
    acc.to_csv(OUT / "accuracy.csv", index=False, float_format="%.5g")
    pd.DataFrame(raw, columns=["where", "location", "species", "truth", "count"]).to_csv(OUT / "raw_counts.csv", index=False, float_format="%.5g")
    s = summarise(full, ("where", "budget", "method", "stratum"))
    s.to_csv(OUT / "intervals.csv", index=False, float_format="%.5g")
    u = full[full["where"] == "unseen"]
    w = u[(u.budget == 100) & (u.stratum == "common")].pivot_table(index="location", columns="method", values="mse")
    r = (w.labels_cluster / w.ppi_cluster).to_numpy()
    g = np.random.default_rng(0)

    def ci(a):
        return np.quantile(g.choice(a, (4000, len(a))).mean(1), [0.025, 0.975]).round(3).tolist()

    per = {}
    k = np.isin(loc, unseen)
    for j, n in enumerate(names):
        a, b = y[k][:, j] > 0, top[k] == j
        if a.sum():
            per[n] = dict(images=int(a.sum()), recall=round(float((a & b).sum() / a.sum()), 3), precision=round(float((a & b).sum() / max(b.sum(), 1)), 3))
    ua = acc[acc["where"] == "unseen"]
    meta = dict(threshold=t, validation_accuracy=float(right[val].mean()),
                pooled_accuracy=dict(seen=float(right[sp == "cis_test"].mean()), unseen=float(right[k].mean())),
                unseen_accuracy=float(ua.accuracy.mean()), unseen_accuracy_ci=ci(ua.accuracy.to_numpy()),
                unseen_sure_share=float((score[k] >= t).mean()), unseen_sure_accuracy=float(right[k][score[k] >= t].mean()),
                h4=float(r.mean()), h4_ci=ci(r), h4_median=float(np.median(r)), species=per)
    (OUT / "meta.json").write_text(json.dumps(meta, indent=1))
    print(acc.round(3).to_string(index=False))
    print(acc.groupby("where")[["accuracy", "sure_share", "sure_accuracy", "count_mae"]].mean().round(4))
    print(s[(s["where"] == "unseen") & s.budget.isin([50, 100]) & s.method.str.startswith("ppi") & (s.stratum != "absent")]
          [["budget", "method", "stratum", "coverage", "worst_site", "width", "rmse"]].round(3).to_string(index=False))
    print(json.dumps(meta, indent=1))


if __name__ == "__main__":
    main()
