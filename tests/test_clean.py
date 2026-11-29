"""Phase 2 tests: gap filling, large-move flags, exclusion rules."""
import numpy as np
import pandas as pd
import pytest

from ruin.config import load_config
from ruin.data.clean import build_calendar, clean, clean_one


@pytest.fixture(scope="module")
def cfg():
    return load_config()


def _frame(ticker, dates, px, vol=1e6):
    n = len(dates)
    return pd.DataFrame({"date": dates, "ticker": ticker, "close": px, "adj_close": px,
                         "volume": np.full(n, vol, dtype=float), "delisted": False,
                         "delisting_reason": None, "split_ratio": 0.0, "dividend": 0.0})


def test_ffill_short_gap_and_keep_long_gap(cfg):
    cal = pd.bdate_range("2020-01-01", periods=40)
    px = np.linspace(100, 140, 40)
    keep = np.ones(40, bool); keep[5:8] = False; keep[20:30] = False   # 3-day gap, 10-day gap
    d = _frame("X", cal[keep], px[keep])
    s, _, long_gaps, big = clean_one(d, cal, cfg)
    assert s["ffilled"].sum() == 3
    assert s.loc[cal[5:8], "adj_close"].eq(px[4]).all()          # carried forward
    assert s.loc[cal[20:30], "adj_close"].isna().all()           # long gap left missing
    assert long_gaps == [(cal[20], cal[29], 10)]
    assert len(big) == 0                                         # regression: no spurious flags


def test_large_move_flagged_not_dropped(cfg):
    cal = pd.bdate_range("2020-01-01", periods=10)
    px = np.array([100, 101, 102, 30, 31, 32, 33, 34, 35, 36.0])  # -70% day
    s, _, _, big = clean_one(_frame("X", cal, px), cal, cfg)
    assert len(big) == 1 and big.index[0] == cal[3]
    assert s["adj_close"].notna().all()


def test_exclusion_rules(cfg):
    cal = pd.bdate_range("2010-01-01", periods=252 * 4)
    n = len(cal)
    good = _frame("GOOD", cal, np.full(n, 100.0), vol=1e6)          # 1e8 INR/day
    short = _frame("SHORT", cal[: 252 * 2], np.full(252 * 2, 100.0))
    illiq = _frame("ILLIQ", cal, np.full(n, 10.0), vol=1e3)          # 1e4 INR/day
    zv = _frame("ZEROV", cal, np.full(n, 100.0)); zv.loc[::10, "volume"] = 0.0  # 10% zero
    raw = pd.concat([good, short, illiq, zv], ignore_index=True)
    uni = pd.DataFrame({"ticker": ["GOOD", "SHORT", "ILLIQ", "ZEROV", "NONE"],
                        "name": "", "industry": ""})
    res = clean(raw, ["NONE"], uni, cfg)
    st = res.stock_report.set_index("ticker")["status"].to_dict()
    assert st == {"GOOD": "included", "SHORT": "excluded:min_history",
                  "ILLIQ": "excluded:low_traded_value", "ZEROV": "excluded:zero_volume",
                  "NONE": "excluded:no_data"}
    assert list(res.adj_close_wide.columns) == ["GOOD"]


def test_calendar_drops_sparse_vendor_dates():
    cal = pd.bdate_range("2020-01-01", periods=20)
    frames = [_frame(f"S{i}", cal, np.full(20, 10.0)) for i in range(10)]
    stray = _frame("S0", [pd.Timestamp("2020-01-04")], [10.0])        # a Saturday, 1 of 10 stocks
    raw = pd.concat(frames + [stray], ignore_index=True)
    out = build_calendar(raw, 0.2)
    assert pd.Timestamp("2020-01-04") not in out and len(out) == 20
