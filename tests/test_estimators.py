import numpy as np
import pytest

from wildwatch.estimators import METHODS, Site, estimate


def make_site(rng, seqs=1500, p=(0.4, 0.15), acc=0.8, bias=0.15, max_len=5):
    """Bursts share one label and (mostly) one prediction: strong dependence."""
    n = rng.integers(1, max_len + 1, seqs)
    lab = rng.choice(3, seqs, p=[1 - sum(p), *p])
    pred = np.where(rng.random(seqs) < acc, lab, rng.choice(3, seqs))
    pred = np.where((lab == 0) & (rng.random(seqs) < bias), 1, pred)
    seq = np.repeat(np.arange(seqs), n)
    eye = np.eye(3)[:, 1:]
    return Site.from_images(seq, eye[np.repeat(lab, n)], eye[np.repeat(pred, n)])


def coverage(site, method, m, reps=1500, seed=1):
    rng = np.random.default_rng(seed)
    hit = np.zeros(site.y.shape[1])
    width = 0.0
    for _ in range(reps):
        idx = rng.choice(len(site.size), m, replace=False)
        _, lo, hi = estimate(site, idx, **METHODS[method])
        hit += (lo <= site.truth) & (site.truth <= hi)
        width += (hi - lo).mean()
    return hit / reps, width / reps


@pytest.fixture(scope="module")
def site():
    return make_site(np.random.default_rng(0))


def test_sufficient_statistics_match_images():
    rng = np.random.default_rng(3)
    seq, y, f = rng.integers(0, 9, 60), rng.integers(0, 2, (60, 2)), rng.random((60, 2))
    s = Site.from_images(seq, y, f)
    np.testing.assert_allclose(s.truth, y.mean(0))
    np.testing.assert_allclose(s.raw, f.mean(0))
    np.testing.assert_allclose(s.yf.sum(0), (y * f).sum(0))


def test_labelling_everything_returns_the_truth(site):
    p, lo, hi = estimate(site, np.arange(len(site.size)), var="cluster")
    np.testing.assert_allclose(p, site.truth)
    np.testing.assert_allclose(hi - lo, 0, atol=1e-9)


def test_cluster_interval_converges_to_nominal(site):
    """Tuned PPI is asymptotic: short of 95% at 50 sequences, on target at 800."""
    small, _ = coverage(site, "ppi_cluster", 50)
    large, _ = coverage(site, "ppi_cluster", 800)
    assert small.min() < 0.92
    assert (np.abs(large - 0.95) < 0.02).all()


def test_guard_covers_at_small_budgets(site):
    for m in (50, 100):
        assert (coverage(site, "ppi_guarded", m)[0] > 0.93).all()


def test_iid_interval_undercovers_on_bursts(site):
    cov, _ = coverage(site, "ppi_iid", 100)
    assert (cov < 0.88).all()


def test_iid_is_right_when_bursts_have_one_frame():
    s = make_site(np.random.default_rng(5), max_len=1)
    cov, _ = coverage(s, "ppi_iid", 150)
    assert (cov > 0.925).all()


def test_predictions_narrow_the_interval(site):
    assert coverage(site, "ppi_cluster", 100, 300)[1] < 0.9 * coverage(site, "labels_cluster", 100, 300)[1]


def test_useless_predictions_do_no_harm():
    s = make_site(np.random.default_rng(6), acc=0.0, bias=0.0)
    assert coverage(s, "ppi_cluster", 100, 300)[1] < 1.05 * coverage(s, "labels_cluster", 100, 300)[1]


def test_guard_never_claims_certainty_on_unseen_species():
    s = make_site(np.random.default_rng(7), p=(0.4, 0.004), acc=1.0, bias=0.0)
    s.f[:, 1] = s.yf[:, 1] = s.ff[:, 1] = 0  # the model has never heard of species 2
    assert coverage(s, "ppi_cluster", 50)[0][1] < 0.5
    assert coverage(s, "ppi_guarded", 50)[0][1] > 0.95
