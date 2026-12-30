"""Instrument check: real bursts and labels, INVENTED predictions. Not a result."""
from pathlib import Path
import numpy as np, pandas as pd
from wildwatch.data import load, location_sets
from wildwatch.estimators import Site
from wildwatch.study import run_site, summarise
im, y, names = load(Path("data/annotations/eccv_18_annotation_files"))
_, unseen = location_sets(im); rng = np.random.default_rng(0); out = []
for loc in unseen:
    k = (im.location == loc).to_numpy(); seq = im.seq_id[k].to_numpy(); t = y[k]
    _, inv = np.unique(seq, return_inverse=True)
    wrong = (rng.random(inv.max() + 1) < 0.3)[inv]; guess = np.eye(16)[rng.integers(0, 16, inv.max() + 1)][inv]
    f = np.where(wrong[:, None], guess, t)
    out.append(run_site(Site.from_images(seq, t[:, 1:], f[:, 1:]), names[1:], loc, reps=200))
pd.set_option("display.width", 200); df = pd.concat(out)
print(summarise(df[df.budget.isin([50, 100])]).round(3).to_string(index=False))
c = df[(df.location == 0) & (df.budget == 100) & (df.stratum == "common")]; print("control, one image per sequence:", c.groupby("method").coverage.mean().round(3).to_dict())
