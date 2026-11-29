"""Phase 7 tests: no look-ahead in indicators, AUC, exit-rule mechanics."""
import numpy as np
import pytest

from ruin.mitigation import apply_exit_rule, auc, trailing_indicators


def test_indicators_do_not_look_ahead():
    rng = np.random.default_rng(0)
    P = np.exp(np.cumsum(rng.normal(0, 0.02, (600, 3)), axis=0))
    B = np.exp(np.cumsum(rng.normal(0, 0.01, 600)))
    a = trailing_indicators(P, B, 400, 252)
    P2, B2 = P.copy(), B.copy()
    P2[401:] *= 0.01                       # crash AFTER the start date
    B2[401:] *= 0.5
    b = trailing_indicators(P2, B2, 400, 252)
    for k in a:
        np.testing.assert_allclose(a[k], b[k], equal_nan=True)


def test_indicator_values_simple_case():
    P = np.column_stack([np.r_[np.full(100, 100.0), np.linspace(100, 50, 201)]])   # steady fall
    B = np.linspace(1, 2, 301)
    out = trailing_indicators(P, B, 300, 250, min_obs=100)
    assert out["CurDD"][0] == pytest.approx(0.5)
    assert out["MaxDD"][0] == pytest.approx(0.5)
    assert out["NegMom"][0] == pytest.approx(0.5)


def test_auc_perfect_random_and_ties():
    y = np.array([0, 0, 1, 1])
    assert auc(np.array([1, 2, 3, 4.0]), y) == 1.0
    assert auc(np.array([4, 3, 2, 1.0]), y) == 0.0
    assert auc(np.array([1, 1, 1, 1.0]), y) == 0.5
    assert np.isnan(auc(np.array([1, 2.0]), np.array([0, 0])))


def test_fixed_stop_exits_at_actual_gap_price():
    W = np.array([[1.0], [0.9], [0.4], [0.9]])       # gaps from 0.9 to 0.4 through a 0.5 stop
    trig, idx = apply_exit_rule(W, "fixed", 0.5)
    assert trig[0] and idx[0] == 2 and W[idx[0], 0] == 0.4


def test_trailing_stop_uses_running_peak():
    W = np.array([[1.0], [2.0], [1.5], [1.39], [3.0]])  # peak 2.0; 30% trailing stop at 1.4
    trig, idx = apply_exit_rule(W, "trailing", 0.7)
    assert trig[0] and idx[0] == 3
    trig2, _ = apply_exit_rule(W, "fixed", 0.7)          # never below 0.7 of purchase
    assert not trig2[0]


def test_vectorised_gbm_matches_closed_form():
    import pandas as pd
    from ruin.config import load_config
    from ruin.mitigation import indicator_panel
    from ruin.models import gbm
    cfg = load_config()
    rng = np.random.default_rng(1)
    cal = pd.bdate_range("2010-01-01", periods=400)
    prices = pd.DataFrame(np.exp(np.cumsum(rng.normal(0.0005, 0.02, (400, 2)), axis=0)), index=cal, columns=["A", "B"])
    bench = pd.Series(np.exp(np.cumsum(rng.normal(0, 0.01, 400))), index=cal)
    paths = pd.DataFrame({"start_date": cal[300], "T": 1, "ticker": ["A", "B"], "hit_0.50": [False, True]})
    pnl = indicator_panel(cfg, prices, bench, paths, window=252)
    for _, r in pnl.iterrows():
        assert r["GBM_P_0.50"] == pytest.approx(gbm.first_passage_prob(r["_nu"], r["_sigma"], 0.5, 252, True), rel=1e-9)


def test_exit_reinvestment_in_index():
    import pandas as pd
    from ruin.config import load_config
    from ruin.mitigation import exit_rule_study
    cfg = load_config()
    H = cfg.ruin.horizon_days(1)
    cal = pd.bdate_range("2015-01-01", periods=H + 1)
    stock = np.r_[1.0, 0.45, np.full(H - 1, 0.45)]               # falls 55% on day 1, stays
    idx = np.r_[100.0, 100.0, np.linspace(100, 150, H - 1)]       # index +50% after the exit day
    prices = pd.DataFrame({"X": stock}, index=cal)
    paths = pd.DataFrame({"start_date": [cal[0]], "T": [1], "ticker": ["X"]})
    cash, _ = exit_rule_study(cfg, prices, paths, horizons=(1,), rules=(("fixed", 0.5),))
    inv, _ = exit_rule_study(cfg, prices, paths, horizons=(1,), rules=(("fixed", 0.5),),
                             reinvest=pd.Series(idx, index=cal))
    c = cash.set_index("strategy").loc["fixed_50"]
    r = inv.set_index("strategy").loc["fixed_50"]
    assert c["median_term"] == pytest.approx(0.45)
    assert r["median_term"] == pytest.approx(0.45 * 1.5)
    assert r["hold_beats_exit_if_trig"] == 0.0


def test_reinvested_ruin_counts_index_crash():
    import pandas as pd
    from ruin.config import load_config
    from ruin.mitigation import exit_rule_study
    cfg = load_config()
    H = cfg.ruin.horizon_days(1)
    cal = pd.bdate_range("2015-01-01", periods=H + 1)
    stock = np.r_[1.0, 0.5, np.full(H - 1, 0.5)]
    idx = np.r_[100.0, 100.0, np.full(H - 1, 15.0)]               # index then falls 85%: 0.5*0.15 < 0.1
    prices = pd.DataFrame({"X": stock}, index=cal)
    paths = pd.DataFrame({"start_date": [cal[0]], "T": [1], "ticker": ["X"]})
    inv, _ = exit_rule_study(cfg, prices, paths, horizons=(1,), rules=(("fixed", 0.5),),
                             reinvest=pd.Series(idx, index=cal))
    assert inv.set_index("strategy").loc["fixed_50", "ruin90"] == 1.0
