"""Recompute headline numbers from predictions with separate, plain code."""
import numpy as np, pandas as pd
from scipy import stats
from wildwatch.cli import ANN
from wildwatch.data import load, location_sets
im, y, names = load(ANN); z = np.load("data/predictions.npz"); p = z["p"]
assert (im.id.to_numpy(str) == z["id"]).all()
seen, unseen = location_sets(im); top = p.argmax(1)
def mae(loc, k):
    t = y[k].mean(0)[1:]; c = np.bincount(top[k], minlength=16)[1:] / k.sum(); return np.abs(c - t)[t > 0].mean()
L, sp = im.location.to_numpy(), im.split.to_numpy()
a = np.array([mae(v, (L == v) & (sp == "cis_test")) for v in seen]); b = np.array([mae(v, L == v) for v in unseen])
r = np.random.default_rng(0); bs = [r.choice(b, 10).mean() / r.choice(a, 10).mean() for _ in range(4000)]
print(f"H1 count MAE seen {a.mean():.4f} unseen {b.mean():.4f} ratio {b.mean()/a.mean():.2f} site-bootstrap {np.quantile(bs,[.025,.975]).round(2)}")
# coverage by an image-level loop: camera 46, 100 bursts, labels only and tuned PPI
k = L == 46; seq, Y, P = im.seq_id[k].to_numpy(), y[k][:, 1:], p[k][:, 1:].astype(float)
truth, F = Y.mean(0), P.mean(0); ids = np.unique(seq); where = {s: np.flatnonzero(seq == s) for s in ids}; hit = {"iid": [], "cluster": []}
for _ in range(400):
    pick = r.choice(ids, 100, replace=False); g = [where[s] for s in pick]; n = np.array([len(i) for i in g])
    yc = np.array([Y[i].sum(0) for i in g]); fc = np.array([P[i].sum(0) for i in g]); al = np.concatenate(g)
    A = yc - n[:, None] * Y[al].mean(0); B = fc - n[:, None] * P[al].mean(0)
    lam = np.clip((A * B).sum(0) / np.maximum((B * B).sum(0), 1e-30), 0, 1); e = Y[al] - lam * P[al]; pt = lam * F + e.mean(0)
    se1 = np.sqrt(e.var(0, ddof=1) / len(al) * (1 - len(al) / k.sum()))
    d = np.array([(e_).sum(0) for e_ in np.split(e - e.mean(0), np.cumsum(n)[:-1])])
    se2 = np.sqrt((d**2).sum(0) / 99 / 100 / n.mean() ** 2 * (1 - 100 / len(ids)))
    for nm, h in (("iid", 1.96 * se1), ("cluster", stats.t.ppf(.975, 99) * se2)): hit[nm].append(np.abs(pt - truth) <= h + 1e-12)
c = truth >= .05; d = pd.read_csv("results/intervals_full.csv.gz")
d = d[(d.variant == "centred") & (d.seed == 0) & (d.location == 46) & (d.budget == 100) & (d.stratum == "common")]
for nm in hit: print(nm, "independent", round(np.mean(np.array(hit[nm])[:, c]), 3), "pipeline", round(d[d.method == "ppi_" + nm].coverage.mean(), 3))
