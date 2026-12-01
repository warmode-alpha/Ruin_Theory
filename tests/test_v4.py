"""Tests for the v4 referee-response modules."""
import numpy as np
import pandas as pd
import pytest

from ruin.config import load_config
from ruin.v4.exits import _metrics, exit_study
from ruin.v4.inference import effn_ci, mbb_ci, summarise_v4
from ruin.v4.mechanism import lo_mackinlay
from ruin.v4.panel import _sme_flags
from ruin.v4.predict import fit_logit


def test_lo_mackinlay_iid_near_one():
    r = np.random.default_rng(0).normal(0, 0.01, 20000)
    vr, z = lo_mackinlay(r, 21)
    assert abs(vr - 1) < 0.08 and abs(z) < 3


def test_lo_mackinlay_detects_positive_autocorrelation():
    e = np.random.default_rng(1).normal(0, 0.01, 20000)
    r = e.copy()
    for t in range(1, len(r)):
        r[t] = 0.3 * r[t - 1] + e[t]
    vr, z = lo_mackinlay(r, 21)
    assert vr > 1.5 and z > 5


def test_effn_interval_wider_for_longer_horizon():
    x = np.random.default_rng(2).uniform(0.2, 0.4, 125)
    lo1, hi1, n1 = effn_ci(x, 1)
    lo10, hi10, n10 = effn_ci(x, 10)
    assert n1 == pytest.approx((125 + 11) / 12)
    assert n10 == pytest.approx((125 + 119) / 120)
    assert (hi10 - lo10) > (hi1 - lo1)


def test_mbb_contains_mean():
    x = np.random.default_rng(3).normal(0.3, 0.05, 200)
    lo, hi = mbb_ci(x, 12)
    assert lo < x.mean() < hi


def test_summarise_v4_columns():
    s = pd.date_range("2006-01-01", periods=60, freq="MS")
    sh = pd.DataFrame({"start_date": s, "T": 1, "n": 1, "barrier_loss": 0.5, "p": np.linspace(0.1, 0.3, 60),
                       "q": 0.0, "n_paths": 100})
    out = summarise_v4(sh)
    assert {"p_ruin", "effn_lo", "mbb_lo", "ex_gfc", "post2010", "loyo_min"} <= set(out.columns)
    assert out["p_ruin"].iloc[0] == pytest.approx(0.2)


def test_sme_flag_from_lot_sizes():
    dates = pd.bdate_range("2020-01-01", periods=80)
    d = pd.concat([
        pd.DataFrame({"ticker": "SME", "date": dates, "traded_qty": np.random.default_rng(0).integers(1, 20, 80) * 1200}),
        pd.DataFrame({"ticker": "MAIN", "date": dates, "traded_qty": np.random.default_rng(1).integers(1000, 90000, 80)}),
    ])
    f = _sme_flags(d, pd.DatetimeIndex([dates[-1]])).set_index("ticker")["sme"]
    assert bool(f["SME"]) and not bool(f["MAIN"])


def test_ce_below_mean_and_floor():
    m = _metrics(np.array([0.0, 1.0, 3.0]), np.array([0.0, 0.9, 0.95]))
    assert m["ce2"] < m["mean"] and m["ce5"] < m["ce2"]
    assert m["ruin90"] == pytest.approx(1 / 3)


def test_exit_next_open_waits_for_unlocked_day():
    cfg = load_config()
    H = cfg.ruin.horizon_days(1)
    cal = pd.bdate_range("2010-01-01", periods=H + 5)
    p = np.ones(H + 5)
    p[10:] = 0.6                       # 40% drop on day 10 -> fixed 30% stop triggers at close of day 10
    p[11] = 0.55                       # day 11 locked at lower circuit
    p[12:] = 0.5
    prices = pd.DataFrame({"A": p}, index=cal)
    of = pd.DataFrame({"A": np.ones(H + 5)}, index=cal)
    lk = pd.DataFrame({"A": np.zeros(H + 5, bool)}, index=cal)
    lk.iloc[11, 0] = True
    paths = pd.DataFrame({"start_date": [cal[0]], "T": [1], "ticker": ["A"]})
    nifty = pd.Series(np.ones(H + 5), index=cal)
    cash = pd.Series(np.ones(H + 5), index=cal)
    agg, ps = exit_study(cfg, prices, paths, nifty, cash, of, lk, horizons=(1,), rules=(("fixed", 0.7),),
                         reinvest="cash", cost=0.0)
    row = ps[ps["strategy"] == "fixed_30"].iloc[0]
    assert row["mean"] == pytest.approx(0.5)      # filled at the open of day 12 (first unlocked day)
    assert row["share_delayed"] == pytest.approx(1.0)


def test_logit_recovers_sign():
    rng = np.random.default_rng(4)
    X = rng.normal(size=(4000, 2))
    y = (rng.random(4000) < 1 / (1 + np.exp(-(0.5 + 2 * X[:, 0])))).astype(float)
    w = fit_logit(X, y, lam=0.0)
    assert w[1] > 1.5 and abs(w[2]) < 0.2
