import io
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from wildwatch.classify import center_by_site, em_prior_shift, fit_probe
from wildwatch.estimators import Site
from wildwatch.study import run_site, summarise

ANN = Path(__file__).parents[1] / "data/annotations/eccv_18_annotation_files"


@pytest.mark.skipif(not ANN.exists(), reason="annotations not downloaded")
def test_annotations_and_location_split():
    from wildwatch.data import load, location_sets

    im, y, names = load(ANN)
    seen, unseen = location_sets(im)
    assert (len(im), len(seen), len(unseen)) == (57864, 10, 10)
    assert names[0] == "empty" and y.shape == (57864, 16)
    assert im.groupby("seq_id").location.nunique().max() == 1


def test_centering_removes_a_constant_background():
    rng = np.random.default_rng(0)
    x, loc = rng.normal(size=(200, 5)), np.repeat([1, 2], 100)
    shifted = x + np.where(loc == 1, 7.0, -3.0)[:, None]
    np.testing.assert_allclose(center_by_site(x, loc), center_by_site(shifted, loc), atol=1e-5)


def test_probe_learns_and_em_recovers_a_shifted_prior():
    rng = np.random.default_rng(0)
    mu = rng.normal(size=(3, 8)) * 1.2

    def draw(n, p):
        c = rng.choice(3, n, p=p)
        return (mu[c] + rng.normal(size=(n, 8))).astype(np.float32), np.eye(3)[c]

    p0, p1 = [1 / 3] * 3, [0.8, 0.15, 0.05]
    predict, info = fit_probe(*draw(4000, p0), *draw(1000, p0), steps=300)
    assert info["val_balanced_accuracy"] > 0.8
    x, y = draw(5000, p1)
    p = predict(x)
    before = np.abs(p.mean(0) - y.mean(0)).sum()
    assert np.abs(em_prior_shift(p, np.array(p0)).mean(0) - y.mean(0)).sum() < 0.6 * before


def test_study_table_is_complete_and_reproducible():
    rng = np.random.default_rng(1)
    seq = np.repeat(np.arange(300), 3)
    y = np.eye(3)[np.repeat(rng.integers(0, 3, 300), 3)][:, 1:]
    s = Site.from_images(seq, y, y * 0.9)
    a, b = (run_site(s, ["a", "b"], 4, budgets=(25, 50, 200), reps=20) for _ in range(2))
    assert a.equals(b) and sorted(a.budget.unique()) == [25, 50]
    assert summarise(a).coverage.between(0, 1).all()


@pytest.mark.parametrize("height,rows", [(747, slice(0, 18)), (768, slice(720, 768))])
def test_info_strip_is_cropped(height, rows):
    from wildwatch.extract import SIZE, preprocess

    a = np.full((height, 1024, 3), 90, np.uint8)
    b = a.copy()
    b[rows] = 255
    enc = []
    for arr in (a, b):
        f = io.BytesIO()
        Image.fromarray(arr).save(f, "PNG")
        enc.append(preprocess(f.getvalue()))
    assert enc[0].shape == (3, *SIZE)
    assert (enc[0] == enc[1]).all()
