"""Species proportions at one camera site, from many predictions and few labels.

The target is the finite-population proportion theta_s = (images at the site that
show species s) / (images at the site). A classifier scores every image. A person
labels a simple random sample of *sequences* (bursts), because that is the unit
that gets reviewed and because frames in a burst are near duplicates.

Every estimator here is the difference (GREG / PPI++) estimator
    theta = lam * mean_all(f) + ratio_labelled(y - lam * f)
with lam = 0 giving labels-only. Methods differ in lam and in the variance:

iid       treats labelled images as independent, as plain PPI does
cluster   uses between-sequence variation with a finite-population correction
guarded   cluster, plus two pseudo-sequences (one missed animal, one false alarm),
          so that a sample containing no error cannot claim zero uncertainty

The cluster-robust idea is not new: see Broska & Howes (arXiv 2610.09601) for
PPI++, and the survey-sampling literature for the difference estimator.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import stats


@dataclass
class Site:
    """Per-sequence sufficient statistics; C sequences, S species."""

    size: np.ndarray  # (C,) images per sequence
    y: np.ndarray  # (C, S) sum of labels
    f: np.ndarray  # (C, S) sum of predictions
    yy: np.ndarray  # (C, S) sum of label^2
    yf: np.ndarray
    ff: np.ndarray

    @classmethod
    def from_images(cls, seq: np.ndarray, y: np.ndarray, f: np.ndarray) -> "Site":
        _, inv = np.unique(seq, return_inverse=True)
        c = inv.max() + 1

        def agg(v):
            out = np.zeros((c, v.shape[1]))
            np.add.at(out, inv, v)
            return out

        y, f = y.astype(float), f.astype(float)
        return cls(np.bincount(inv).astype(float), agg(y), agg(f), agg(y * y), agg(y * f), agg(f * f))

    @property
    def truth(self) -> np.ndarray:
        return self.y.sum(0) / self.size.sum()

    @property
    def raw(self) -> np.ndarray:
        """Mean prediction with no correction."""
        return self.f.sum(0) / self.size.sum()


def _lam(n, y, f):
    """Variance-minimising weight on the predictions, clipped to [0, 1]."""
    a = y - (y.sum(0) / n.sum()) * n[:, None]
    b = f - (f.sum(0) / n.sum()) * n[:, None]
    den = (b * b).sum(0)
    num = (a * b).sum(0)
    return np.clip(np.divide(num, den, out=np.zeros_like(num), where=den > 0), 0, 1)


def estimate(site: Site, idx: np.ndarray, lam="tuned", var="cluster", alpha=0.05):
    """Return (point, lower, upper), each (S,), from the labelled sequences idx."""
    n = site.size[idx]
    y, f = site.y[idx], site.f[idx]
    m, big_m, tot = len(idx), len(site.size), n.sum()
    if m < 2:
        raise ValueError("need at least two labelled sequences")
    lam = _lam(n, y, f) if isinstance(lam, str) else np.full(y.shape[1], float(lam))
    u = y - lam * f
    r = u.sum(0) / tot
    point = lam * site.raw + r
    if var == "iid":
        ss = (site.yy[idx] - 2 * lam * site.yf[idx] + lam**2 * site.ff[idx]).sum(0) - tot * r**2
        v = np.maximum(ss, 0) / (tot - 1) / tot * (1 - tot / site.size.sum())
        q = stats.norm.ppf(1 - alpha / 2)
    elif var in ("cluster", "guarded"):
        nbar = tot / m
        ss = ((u - r * n[:, None]) ** 2).sum(0)
        k = m
        if var == "guarded":
            ss, k = ss + 2 * nbar**2, m + 2
        v = ss / (k - 1) / (k * nbar**2) * (1 - m / big_m)
        q = stats.t.ppf(1 - alpha / 2, m - 1)
    else:
        raise ValueError(var)
    h = q * np.sqrt(v)
    return point, np.clip(point - h, 0, 1), np.clip(point + h, 0, 1)


METHODS = {
    "labels_iid": dict(lam=0.0, var="iid"),
    "labels_cluster": dict(lam=0.0, var="cluster"),
    "ppi_iid": dict(lam="tuned", var="iid"),
    "ppi_cluster": dict(lam="tuned", var="cluster"),
    "ppi_guarded": dict(lam="tuned", var="guarded"),
    "labels_guarded": dict(lam=0.0, var="guarded"),
}
