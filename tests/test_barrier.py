"""Unit tests for first-passage logic and the empirical portfolio machinery."""
import numpy as np
import pandas as pd
import pytest

from ruin.barrier import first_passage_time, hits_by_horizon, running_min, terminal_below
from ruin.empirical import _draw_weights, newey_west_se, portfolio_wealth


# ---- first passage vs terminal --------------------------------------------
def test_dip_and_recover_is_ruin_but_not_terminal():
    w = np.array([1.0, 0.8, 0.45, 0.7, 1.1])         # dips below 0.5, ends above
    assert hits_by_horizon(w, [0.5], [4])[0, 0]
    assert not terminal_below(w, [0.5], [4])[0, 0]


def test_touching_barrier_exactly_counts():
    w = np.array([1.0, 0.5, 0.9])
    assert hits_by_horizon(w, [0.5], [2])[0, 0]


def test_never_below_is_not_ruin():
    w = np.array([1.0, 0.51, 0.6, 0.55])
    assert not hits_by_horizon(w, [0.5], [3]).any()


def test_horizon_boundary_inclusive_and_exclusive():
    w = np.array([1.0, 0.9, 0.8, 0.4, 0.9])          # hit occurs on day 3
    h = hits_by_horizon(w, [0.5], [2, 3, 4])[0]
    assert h.tolist() == [False, True, True]
    assert first_passage_time(w, 0.5) == 3


def test_nested_barriers():
    w = np.array([1.0, 0.6, 0.25, 0.35])              # min 0.25
    h = hits_by_horizon(w, [0.5, 0.3, 0.1], [3])[:, 0]
    assert h.tolist() == [True, True, False]


def test_start_value_excluded_from_check():
    # W_0 is always 1; even a (pathological) barrier at 1.0 must use t >= 1 only
    w = np.array([1.0, 1.2, 1.3])
    assert not hits_by_horizon(w, [1.0], [2])[0, 0]


def test_unobserved_days_are_skipped():
    w = np.array([1.0, np.nan, np.nan, 0.8, np.nan, 0.9])
    assert not hits_by_horizon(w, [0.5], [5])[0, 0]
    w2 = np.array([1.0, np.nan, 0.4, np.nan, 0.9])
    assert hits_by_horizon(w2, [0.5], [4])[0, 0]
    np.testing.assert_allclose(running_min(np.array([np.nan, 3.0, np.nan, 2.0, 5.0])),
                               [np.nan, 3, 3, 2, 2])


def test_terminal_uses_last_observed_value():
    w = np.array([1.0, 0.9, 0.3, np.nan])
    assert terminal_below(w, [0.5], [3])[0, 0]


def test_vectorised_over_paths():
    W = np.array([[1, 1, 1], [0.4, 0.9, 1.2], [0.9, 0.6, 0.2]], float)   # time x paths
    h = hits_by_horizon(W, [0.5], [1, 2])[0]
    assert h.tolist() == [[True, False, False], [True, False, True]]
    assert first_passage_time(W, 0.5).tolist() == [1, -1, 2]


def test_first_passage_implies_terminal_subset():
    rng = np.random.default_rng(0)
    W = np.exp(np.cumsum(rng.normal(0, 0.05, (300, 500)), axis=0))
    W = np.vstack([np.ones(500), W])
    fp = hits_by_horizon(W, [0.7], [300])[0, 0]
    te = terminal_below(W, [0.7], [300])[0, 0]
    assert np.all(fp >= te) and fp.sum() > te.sum()


# ---- portfolios -------------------------------------------------------------
def test_draw_weights_distinct_and_equal():
    w = _draw_weights(np.random.default_rng(1), 20, 5, 1000)
    assert np.allclose(w.sum(axis=0), 1.0)
    assert np.all((w > 0).sum(axis=0) == 5)


def test_portfolio_wealth_buy_and_hold_and_missing():
    R = np.array([[1, 1, 1], [2, 0.5, 1], [np.nan, 0.4, 1]], float)
    wts = np.array([[0.5, 0], [0.5, 0.5], [0, 0.5]])
    W = portfolio_wealth(R, wts)
    np.testing.assert_allclose(W[:2], [[1, 1], [1.25, 0.75]])
    assert np.isnan(W[2, 0]) and W[2, 1] == pytest.approx(0.7)


def test_diversification_portfolio_can_avoid_ruin():
    # one stock crashes 90%, other doubles: single stock ruined, 2-stock portfolio not (at 50%)
    R = np.array([[1, 1], [0.1, 2.0]])
    W = portfolio_wealth(R, np.array([[0.5], [0.5]]))
    assert hits_by_horizon(R, [0.5], [1])[0, 0].tolist() == [True, False]
    assert not hits_by_horizon(W, [0.5], [1])[0, 0, 0]


# ---- HAC standard error ----------------------------------------------------
def test_newey_west_iid_close_to_naive_and_larger_when_autocorrelated():
    rng = np.random.default_rng(3)
    x = rng.normal(size=4000)
    assert newey_west_se(x, 0) == pytest.approx(x.std() / np.sqrt(len(x)), rel=1e-3)
    ar = np.zeros(4000)
    for t in range(1, 4000):
        ar[t] = 0.9 * ar[t - 1] + rng.normal()
    assert newey_west_se(ar, 50) > 2 * newey_west_se(ar, 0)


# ---- Phase 5 helpers ---------------------------------------------------------
def test_variance_ratio_iid_near_one_and_trending_above():
    from ruin.compare import variance_ratio
    rng = np.random.default_rng(11)
    iid = pd.Series(rng.normal(0, 0.01, 20000))
    assert abs(variance_ratio(iid, 21) - 1) < 0.1
    e = rng.normal(0, 0.01, 20000); ar = np.zeros_like(e)
    for t in range(1, len(e)):
        ar[t] = 0.3 * ar[t - 1] + e[t]
    assert variance_ratio(pd.Series(ar), 21) > 1.5


def test_ratio_table_ci_and_zero_empirical():
    from ruin.compare import ratio_table
    emp = pd.DataFrame({"barrier_loss": [0.5, 0.9], "T": [1, 1], "n": [1, 1],
                        "p_ruin": [0.10, 0.0], "se_hac": [0.02, 0.0]})
    mod = pd.DataFrame({"model": ["gbm_mc"] * 2, "barrier_loss": [0.5, 0.9], "T": [1, 1], "n": [1, 1],
                        "p_model": [0.05, 0.001], "se_mc": [0.001, 0.0001], "se_between": [np.nan] * 2})
    r = ratio_table(emp, mod).set_index("barrier_loss")
    assert r.loc[0.5, "ratio"] == pytest.approx(0.5)
    assert r.loc[0.5, "ratio_lo"] < 0.5 < r.loc[0.5, "ratio_hi"]
    assert np.isnan(r.loc[0.9, "ratio"]) and r.loc[0.9, "diff_pp"] == pytest.approx(0.1)
