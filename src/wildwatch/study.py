"""Monte Carlo over real label samples: which intervals keep their promise."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .estimators import METHODS, Site, estimate

BUDGETS = (25, 50, 100, 200)


def stratum(truth: float) -> str:
    return "absent" if truth == 0 else "rare (<5%)" if truth < 0.05 else "common"


def run_site(site: Site, names, loc, budgets=BUDGETS, reps=1000, seed=0) -> pd.DataFrame:
    """The labels are hidden, then revealed for a random sample of sequences.
    All methods see the same sample in each replicate."""
    rng = np.random.default_rng([seed, int(loc)])
    truth, rows = site.truth, []
    for m in budgets:
        if m > len(site.size) // 2:
            continue
        acc = {k: np.zeros((4, len(names))) for k in METHODS}
        for _ in range(reps):
            idx = rng.choice(len(site.size), m, replace=False)
            for k, kw in METHODS.items():
                p, lo, hi = estimate(site, idx, **kw)
                acc[k] += np.stack([(lo <= truth) & (truth <= hi), hi - lo, np.abs(p - truth), (p - truth) ** 2])
        for k, a in acc.items():
            a = a / reps
            for j, s in enumerate(names):
                rows.append((loc, m, k, s, truth[j], stratum(truth[j]), a[0, j], a[1, j], a[2, j], a[3, j]))
    cols = ["location", "budget", "method", "species", "truth", "stratum", "coverage", "width", "abs_err", "mse"]
    return pd.DataFrame(rows, columns=cols)


def summarise(df: pd.DataFrame, by=("budget", "method", "stratum"), seed=0, boots=2000) -> pd.DataFrame:
    """Average species within a site, then sites; interval resamples sites."""
    per = df.groupby([*by, "location"])[["coverage", "width", "mse"]].mean().reset_index()
    rng, rows = np.random.default_rng(seed), []
    for key, g in per.groupby(list(by)):
        c = g.coverage.to_numpy()
        b = c[rng.integers(0, len(c), (boots, len(c)))].mean(1)
        rows.append((*key, len(c), c.mean(), *np.quantile(b, [0.025, 0.975]), c.min(), g.width.mean(), np.sqrt(g.mse.mean())))
    return pd.DataFrame(rows, columns=[*by, "sites", "coverage", "cov_lo", "cov_hi", "worst_site", "width", "rmse"])
