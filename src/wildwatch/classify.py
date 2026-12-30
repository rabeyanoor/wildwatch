"""Species probabilities from frozen features, with label-free adaptations."""
from __future__ import annotations

import numpy as np
import torch
from sklearn.metrics import balanced_accuracy_score


def center_by_site(x: np.ndarray, loc: np.ndarray) -> np.ndarray:
    """Subtract each camera's mean feature: a fixed camera's background is mostly
    a constant, and removing it needs no labels."""
    out = x.astype(np.float32).copy()
    for v in np.unique(loc):
        out[loc == v] -= out[loc == v].mean(0)
    return out


def fit_probe(x, y, xv, yv, seed=0, decays=(1e-4, 1e-3, 1e-2), steps=600):
    """Softmax regression; weight decay picked on seen-location validation data."""
    torch.manual_seed(seed)
    mu, sd = x.mean(0), x.std(0) + 1e-6
    a = torch.from_numpy((x - mu) / sd).float()
    t = torch.from_numpy(y / y.sum(1, keepdims=True)).float()
    v = torch.from_numpy((xv - mu) / sd).float()
    freq = t.mean(0)
    w = torch.where(freq > 0, freq.clamp_min(1e-9) ** -0.5, torch.zeros(()))
    w = w / (w * freq).sum()
    best = None
    for wd in decays:
        net = torch.nn.Linear(a.shape[1], t.shape[1])
        opt = torch.optim.AdamW(net.parameters(), lr=3e-3, weight_decay=wd * 100)
        for _ in range(steps):
            i = torch.randint(len(a), (1024,))
            loss = -(w * t[i] * net(a[i]).log_softmax(1)).sum(1).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        with torch.no_grad():
            p = net(v).argmax(1).numpy()
        score = balanced_accuracy_score(yv.argmax(1), p)
        if best is None or score > best[0]:
            best = (score, wd, net)
    score, wd, net = best

    def predict(z):
        with torch.no_grad():
            return net(torch.from_numpy((z - mu) / sd).float()).softmax(1).numpy()

    return predict, dict(val_balanced_accuracy=float(score), weight_decay=wd)


def em_prior_shift(p: np.ndarray, prior: np.ndarray, iters=200) -> np.ndarray:
    """Saerens EM: re-estimate a site's species mix from predictions alone."""
    prior = np.maximum(prior, 1e-6)
    q = prior.copy()
    for _ in range(iters):
        r = p * (q / prior)
        r /= r.sum(1, keepdims=True)
        new = r.mean(0)
        if np.abs(new - q).max() < 1e-7:
            break
        q = new
    return r
