"""Phase 2 tests: vendor-error rules, gap filling, volume semantics, corrections, eligibility."""
import numpy as np
import pandas as pd
import pytest

from ruin.config import load_config
from ruin.data.clean import build_calendar, clean, to_calendar, vendor_fix
from ruin.data.corrections import apply_manual, spike_mask, stale_mask
from ruin.data.eligibility import cpi_with_extrapolation, month_starts


@pytest.fixture(scope="module")
def cfg():
    return load_config()


def _frame(ticker, dates, px, vol=1e6):
    n = len(dates)
    px = np.asarray(px, float)
    vol = np.full(n, vol, float) if np.isscalar(vol) else np.asarray(vol, float)
    return pd.DataFrame({"date": pd.DatetimeIndex(dates), "ticker": ticker, "close": px,
                         "adj_close": px, "volume": vol, "delisted": False,
                         "delisting_reason": None, "split_ratio": 0.0, "dividend": 0.0})


# ---- automatic vendor-error rules ----------------------------------------
def test_spike_removed_only_if_reverting():
    p = pd.Series([100, 101, 400, 102, 103, 30, 31.0])   # spike at 2; permanent drop at 5
    m = spike_mask(p, 0.6)
    assert m.tolist() == [False, False, True, False, False, False, False]


def test_stale_block_detected():
    p = pd.Series([10, 11, 11, 11, 11, 11, 11, 12.0])
    v = pd.Series([5, 5, 0, 0, 0, 0, 0, 5.0])
    m = stale_mask(p, v, 5)
    assert m.tolist() == [False, False, True, True, True, True, True, False]
    assert not stale_mask(p, v, 6).any()


def test_leading_stale_block_moves_start(cfg):
    dates = pd.bdate_range("2010-01-01", periods=12)
    px = [50] * 7 + [51, 52, 53, 54, 55]
    vol = [0] * 7 + [1e5] * 5
    out, log = vendor_fix(_frame("X", dates, px, vol), cfg)
    assert out["date"].min() == dates[7]
    assert set(log["rule"]) == {"stale", "stale_leading"}


# ---- calendar, gaps, volume semantics ------------------------------------
def test_ffill_short_gap_keep_long_gap(cfg):
    cal = pd.bdate_range("2020-01-01", periods=40)
    px = np.linspace(100, 140, 40)
    keep = np.ones(40, bool); keep[5:8] = False; keep[20:30] = False
    f, _ = vendor_fix(_frame("X", cal[keep], px[keep]), cfg)
    s, long_gaps, big = to_calendar(f, cal, cfg)
    assert s["ffilled"].sum() == 3
    assert s.loc[cal[5:8], "adj_close"].eq(px[4]).all()
    assert s.loc[cal[20:30], "adj_close"].isna().all()
    assert long_gaps == [(cal[20], cal[29], 10)]
    assert len(big) == 0


def test_volume_semantics(cfg):
    cal = pd.bdate_range("2020-01-01", periods=5)
    px = [10, 10, 11, 11, 12]
    vol = [100, 0, 0, 100, 100]          # day1: no trade (unchanged), day2: missing (changed)
    f, _ = vendor_fix(_frame("X", cal, px, vol), cfg)
    s, _, _ = to_calendar(f, cal, cfg)
    assert s["vol_status"].tolist() == ["traded", "no_trade", "missing", "traded", "traded"]


def test_review_move_flagged_not_altered(cfg):
    cal = pd.bdate_range("2020-01-01", periods=10)
    px = [100, 101, 102, 30, 31, 32, 33, 34, 35, 36]
    f, _ = vendor_fix(_frame("X", cal, px), cfg)
    s, _, big = to_calendar(f, cal, cfg)
    assert list(big.index) == [cal[3]] and s["adj_close"].notna().all()


def test_calendar_drops_sparse_vendor_dates():
    cal = pd.bdate_range("2020-01-01", periods=20)
    raw = pd.concat([_frame(f"S{i}", cal, np.full(20, 10.0)) for i in range(10)]
                    + [_frame("S0", [pd.Timestamp("2020-01-04")], [10.0])], ignore_index=True)
    out = build_calendar(raw, 0.2)
    assert pd.Timestamp("2020-01-04") not in out and len(out) == 20


def test_static_exclusions(cfg):
    cal = pd.bdate_range("2010-01-01", periods=252 * 4)
    raw = pd.concat([_frame("GOOD", cal, np.linspace(100, 200, len(cal))),
                     # shorter than min_history_years x 252 observed days (0.5y = 126 in v3)
                     _frame("SHORT", cal[:100], np.linspace(100, 200, 100))], ignore_index=True)
    uni = pd.DataFrame({"ticker": ["GOOD", "SHORT", "NONE"], "name": "", "industry": ""})
    import dataclasses
    c2 = dataclasses.replace(cfg, data=dataclasses.replace(
        cfg.data, sample_start="2000-01-01", corporate_actions_file=cfg.data.reference_dir / "none.csv"))
    res = clean(raw, ["NONE"], uni, c2)
    st = res.stock_report.set_index("ticker")["status"].to_dict()
    assert st == {"GOOD": "included", "SHORT": "excluded:min_history", "NONE": "excluded:no_data"}


# ---- manual corrections ---------------------------------------------------
def _table(rows):
    t = pd.DataFrame(rows, columns=["ticker", "date", "end_date", "action", "factor"])
    t["date"] = pd.to_datetime(t["date"]); t["end_date"] = pd.to_datetime(t["end_date"])
    return t


def test_scale_before_removes_unadjusted_split():
    cal = pd.bdate_range("2020-01-01", periods=6)
    raw = _frame("X", cal, [500, 505, 101, 102, 103, 104])          # 5:1 split on day 2
    out, _ = apply_manual(raw, _table([["X", cal[2], None, "scale_before", 0.2]]))
    r = out["adj_close"].pct_change().iloc[2]
    assert abs(r - (101 / 101 - 1)) < 1e-9


def test_scale_window_and_truncate_and_demerger():
    cal = pd.bdate_range("2020-01-01", periods=8)
    raw = pd.concat([
        _frame("W", cal, [10, 10, 2, 2, 2, 10, 10, 10]),
        _frame("T", cal, [1, 1, 50, 51, 52, 53, 54, 55]),
        _frame("D", cal, [100, 100, 40, 41, 42, 43, 44, 45]),
    ], ignore_index=True)
    t = _table([["W", cal[2], cal[5], "scale_window", 5],
                ["T", cal[2], None, "truncate_before", None],
                ["D", cal[2], None, "demerger", None]])
    out, log = apply_manual(raw, t)
    w = out[out.ticker == "W"]["adj_close"].tolist()
    assert w == [10, 10, 10, 10, 10, 10, 10, 10]
    assert out[out.ticker == "T"]["date"].min() == cal[2]
    d = out[out.ticker == "D"].set_index("date")["adj_close"]
    assert d.pct_change().loc[cal[2]] == pytest.approx(0.0)
    assert d.loc[cal[3]] / d.loc[cal[2]] == pytest.approx(41 / 40)   # later returns untouched


# ---- eligibility helpers --------------------------------------------------
def test_cpi_extrapolation():
    cpi = pd.Series({2023: 100.0, 2024: 110.0})
    out, ex = cpi_with_extrapolation(cpi, range(2023, 2027))
    assert ex == [2025, 2026]
    assert out.loc[2026] == pytest.approx(110 * 1.1 ** 2)


def test_month_starts():
    cal = pd.DatetimeIndex(["2020-01-02", "2020-01-03", "2020-02-03", "2020-02-04"])
    assert list(month_starts(cal)) == [pd.Timestamp("2020-01-02"), pd.Timestamp("2020-02-03")]


def test_gap_jump_truncation(cfg):
    from ruin.data.clean import gap_jump_truncate
    cal = pd.bdate_range("2020-01-01", periods=40)
    px = np.r_[np.full(10, 100.0), np.full(20, np.nan), np.full(10, 20.0)]   # -80% across 20-day gap
    keep = ~np.isnan(px)
    f, _ = vendor_fix(_frame("X", cal[keep], px[keep]), cfg, cal)
    s, lg, _ = to_calendar(f, cal, cfg)
    assert gap_jump_truncate(s, lg, 0.35, set()) == cal[30]
    assert gap_jump_truncate(s, lg, 0.35, {cal[30]}) is None        # verified genuine: kept


def test_spike_hidden_by_stray_date_is_caught(cfg):
    cal = pd.bdate_range("2020-01-08", periods=5)                      # Wed, Thu, Fri, Mon, Tue
    stray = pd.Timestamp("2020-01-11")                                 # Saturday vendor row
    dates = [cal[0], cal[1], cal[2], stray, cal[3], cal[4]]
    d = _frame("X", dates, [100, 101, 50, 50, 100, 101])               # spike on Fri, repeated Sat
    _, log_raw = vendor_fix(d, cfg)                                    # without calendar: hidden
    assert "spike" not in set(log_raw["rule"])
    f, log = vendor_fix(d, cfg, cal)                                   # on calendar dates: caught
    assert "spike" in set(log["rule"]) and cal[2] not in set(f["date"])
