"""Tests for the GBM closed form and the simulation models."""
import numpy as np
import pytest
from scipy.stats import norm

from ruin.models import garch, gbm, merton, student_t
from ruin.models.simulate import mc_ruin


# ---- GBM closed form --------------------------------------------------------
def test_zero_drift_reflection_principle():
    sigma, b, H = 0.02, 0.5, 500
    expected = 2 * norm.cdf(np.log(b) / (sigma * np.sqrt(H)))
    assert gbm.first_passage_prob(0.0, sigma, b, H) == pytest.approx(expected, rel=1e-12)


def test_long_horizon_limit_positive_drift():
    nu, sigma, b = 0.0004, 0.02, 0.5
    limit = b ** (2 * nu / sigma**2)            # = exp(2 nu a / sigma^2)
    assert gbm.first_passage_prob(nu, sigma, b, 1e8) == pytest.approx(limit, rel=1e-6)


def test_negative_drift_ruin_certain_eventually():
    assert gbm.first_passage_prob(-0.0005, 0.02, 0.5, 1e7) == pytest.approx(1.0, abs=1e-9)


def test_closed_form_monotonic_and_above_terminal():
    nu, s = 0.0003, 0.025
    p = [gbm.first_passage_prob(nu, s, 0.5, H) for H in (252, 756, 1260, 2520)]
    assert all(np.diff(p) > 0)
    pb = [gbm.first_passage_prob(nu, s, b, 1260) for b in (0.5, 0.3, 0.1)]
    assert all(np.diff(pb) < 0)
    terminal = norm.cdf((np.log(0.5) - nu * 1260) / (s * np.sqrt(1260)))
    assert p[2] > terminal


def test_discrete_correction_lowers_probability():
    assert gbm.first_passage_prob(0.0, 0.03, 0.5, 252, discrete=True) < \
        gbm.first_passage_prob(0.0, 0.03, 0.5, 252)


@pytest.mark.parametrize("nu,sigma", [(0.0, 0.03), (0.0004, 0.025), (-0.0003, 0.02)])
def test_daily_mc_matches_discrete_closed_form(nu, sigma):
    rng = np.random.default_rng(42)
    H = [252, 1260]
    out = mc_ruin(gbm.sampler({"nu": nu, "sigma": sigma}), rng, [0.5], H, 40000)
    for j, h in enumerate(H):
        cf = gbm.first_passage_prob(nu, sigma, 0.5, h, discrete=True)
        assert abs(out["p"][0, j] - cf) < 4 * out["se"][0, j] + 1e-3


# ---- simulation engine --------------------------------------------------------
def test_mc_deterministic_decline():
    draw = lambda rng, n, m: np.full((n, m), -0.01)       # wealth = exp(-0.01 t)
    out = mc_ruin(draw, np.random.default_rng(0), [0.5], [60, 80], 10)
    # hits 0.5 at t = ln2/0.01 = 69.3 -> day 70
    assert out["p"][0].tolist() == [0.0, 1.0]


# ---- estimators recover parameters -------------------------------------------
def test_student_t_fit_recovers_df():
    rng = np.random.default_rng(1)
    r = 0.0005 + 0.012 * rng.standard_t(4, 20000)
    p = student_t.fit(r)
    assert 3.3 < p["df"] < 4.8 and p["scale"] == pytest.approx(0.012, rel=0.08)


def test_merton_fit_finds_jumps():
    rng = np.random.default_rng(2)
    p_true = {"m": 0.0005, "s": 0.015, "lam": 0.02, "mu_J": -0.08, "s_J": 0.04}
    r = merton.sampler(p_true)(rng, 20000, 1)[:, 0]
    p = merton.fit(r)
    assert 0.01 < p["lam"] < 0.04
    assert -0.12 < p["mu_J"] < -0.04
    assert p["loglik"] > p["loglik_normal"]


def test_garch_fit_recovers_persistence():
    rng = np.random.default_rng(3)
    prm = {"mu": 0.0, "omega": 2e-6, "alpha": 0.08, "beta": 0.9, "sample_var": 1e-4}
    r = garch.sampler(prm, burn_in=500)(rng, 8000, 1)[:, 0]
    p = garch.fit(r)
    assert 0.94 < p["persistence"] < 0.995


def test_merton_threshold_isolates_rare_jumps():
    rng = np.random.default_rng(5)
    p_true = {"m": 0.0005, "s": 0.012, "lam": 0.01, "mu_J": -0.10, "s_J": 0.03}
    r = merton.sampler(p_true)(rng, 30000, 1)[:, 0]
    p = merton.fit_threshold(r, 3.0)
    assert 0.008 < p["lam"] < 0.02            # rare (a few normal 3-sd days also qualify)
    assert p["mu_J"] < -0.05
    assert p["s"] == pytest.approx(0.012, rel=0.1)


def test_block_bootstrap_preserves_persistence():
    from ruin.models import bootstrap
    rng = np.random.default_rng(9)
    # AR(1)-like persistent returns: block bootstrap should keep positive autocorrelation
    e = rng.normal(0, 0.01, 20000); r = np.zeros_like(e)
    for t in range(1, len(e)):
        r[t] = 0.3 * r[t - 1] + e[t]
    sim = bootstrap.sampler(r, 63)(rng, 5000, 4)
    ac = np.mean([np.corrcoef(sim[:-1, j], sim[1:, j])[0, 1] for j in range(4)])
    assert ac > 0.2
    assert abs(sim.mean() - r.mean()) < 5e-4
