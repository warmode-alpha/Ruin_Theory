"""Prowess loader: return construction, delisting extension, mark-to-last-trade."""
import numpy as np
import pandas as pd
import pytest

from ruin.config import load_config
from ruin.data.prowess_source import build_long, extend_exited
from ruin.empirical import _ffill_rows


@pytest.fixture(scope="module")
def cfg():
    return load_config()


def _raw(close, flags, rets):
    n = len(close)
    return pd.DataFrame({
        "co_code": 1, "company_name": "X", "date": pd.bdate_range("2020-01-01", periods=n).date,
        "closing_price": close, "ex_date_flags": flags, "returns": rets,
        "traded_qty": 10.0, "traded_value_rs_million": 1.0, "market_cap_rs_million": 1.0})


def test_total_return_index_rules(cfg):
    # day1 unflagged: close ratio (Prowess placeholder 1.0 ignored)
    # day2 XD: Prowess return (includes the dividend)
    # day3 XA: Prowess return 0.40 = unadjusted demerger -> ex-day return 0
    close = [100.0, 110.0, 104.0, 40.0]
    flags = [None, None, "XD", "XA"]
    rets = [1.0, 1.0, 0.96, 0.40]
    long, fixes = build_long(cfg, _raw(close, flags, rets), pd.Series({1: "X"}))
    g = long["adj_close"].to_numpy()
    r = g[1:] / g[:-1]
    assert r == pytest.approx([1.10, 0.96, 1.0])
    assert set(fixes["rule"]) == {"returns_placeholder_1_used_close_ratio",
                                  "flagged_unadjusted_set_ex_day_return_0"}
    assert long["adj_close"].iloc[-1] == pytest.approx(40.0)        # anchored to last close
    assert long["traded_value"].iloc[0] == 1e6


def test_extend_exited_delta():
    idx = pd.bdate_range("2020-01-01", periods=6)
    w = pd.DataFrame({"A": [10, 9, 8, np.nan, np.nan, np.nan], "B": [5, 5, 5, 5, np.nan, np.nan],
                      "C": [1, 1, 1, 1, 1, 1.0]}, index=idx)
    ex = pd.DataFrame({"ticker": ["A", "B", "C"], "exited": [True, True, False],
                       "exit_class": ["liquidation", "merger", "alive"], "delta": [-0.3, 0.0, np.nan]})
    out, log = extend_exited(w, ex)
    assert out["A"].iloc[3:].tolist() == pytest.approx([5.6] * 3)
    assert out["B"].iloc[4:].tolist() == [5, 5]
    assert out["C"].equals(w["C"])
    out2, _ = extend_exited(w, ex, delta_other=-1.0)
    assert (out2["A"].iloc[3:] == 0).all() and out2["B"].iloc[4:].tolist() == [5, 5]
    assert set(log["ticker"]) == {"A", "B"}


def test_ffill_rows_marks_to_last_trade():
    a = np.array([[1.0, 1.0], [np.nan, 0.9], [np.nan, 0.8], [0.5, np.nan]])
    out = _ffill_rows(a)
    assert out[:, 0].tolist() == [1.0, 1.0, 1.0, 0.5]
    assert out[:, 1].tolist() == pytest.approx([1.0, 0.9, 0.8, 0.8])
