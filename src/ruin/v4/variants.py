"""Empirical P(ruin) for sub-populations and alternative ruin definitions.

Each variant reruns the Phase 3 estimator (ruin.empirical.run) unchanged, either on a
filtered eligibility table (who can be drawn at s) or on transformed prices (what counts as
wealth), with the same seeds. Characteristics are measured at s (panel.start_characteristics).

Population variants
  base            all liquidity-eligible stocks (v3 headline)
  bucket_X        eligible stocks in point-in-time size class X (Large/Mid/Small/Micro)
  top500_pit      eligible and in the point-in-time top 500 by market cap (Nifty 500 proxy)
  survivors       eligible stocks that never exit in the sample (exited firms removed)
  nifty500_today  eligible stocks that are in the NSE Nifty 500 list of Nov-2026 (the
                  hindsight sample a study built from today's index would use)
  ex_penny        start price >= Rs 10
  ex_sme          not on the SME platform at s
  ex_penny_sme    both filters
  nifty500_pit    eligible and a member of the Nifty 500 at s, membership rebuilt from the published
                  index changes (ruin.data.external.pit_membership); _trim: rebuilt set trimmed to
                  501 members by market-cap rank; nifty50_pit / nifty50_pit_trim likewise
  clean_actions   paths of stocks with an unadjusted corporate action (ex-day return set to 0)
                  anywhere in the sample are excluded (demerger robustness)

Definition variants (same population as base)
  real            barrier on CPI-deflated wealth: W_t / (CPI_t / CPI_s); India CPI (World Bank,
                  annual, log-linearly interpolated to days)
  relative        barrier on wealth relative to the Nifty 50 TRI: W_t / (I_t / I_s)
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..config import Config
from ..empirical import per_start_shares, run
from .inference import summarise_v4


def _run(cfg, prices, elig, n_draws):
    stock, port = run(cfg, prices, elig, n_draws=n_draws)
    return stock, port, per_start_shares(stock, port, cfg.ruin.barrier_losses)


def population_variants(cfg: Config, prices: pd.DataFrame, elig: pd.DataFrame, chars: pd.DataFrame,
                        exits: pd.DataFrame, nifty500_today: set, unadj_tickers: set,
                        n_draws: int = 1000, which=None, pit: pd.DataFrame | None = None) -> pd.DataFrame:
    e = elig.merge(chars[["start_date", "ticker", "bucket", "top500", "penny", "sme"]],
                   on=["start_date", "ticker"], how="left")
    pit_cols = []
    if pit is not None and len(pit):
        pit_cols = [c for c in pit.columns if c not in ("start_date", "ticker")]
        e = e.merge(pit, on=["start_date", "ticker"], how="left")
        for c in pit_cols:
            e[c] = e[c].fillna(False).astype(bool)
    exited = set(exits.loc[exits["exited"], "ticker"])
    masks = {
        "base": np.ones(len(e), bool),
        "bucket_Large": e["bucket"].eq("Large"), "bucket_Mid": e["bucket"].eq("Mid"),
        "bucket_Small": e["bucket"].eq("Small"), "bucket_Micro": e["bucket"].eq("Micro"),
        "top500_pit": e["top500"].fillna(False).astype(bool),
        "survivors": ~e["ticker"].isin(exited),
        "nifty500_today": e["ticker"].isin(nifty500_today),
        "ex_penny": ~e["penny"].fillna(False).astype(bool),
        "ex_sme": ~e["sme"].fillna(False).astype(bool),
        "ex_penny_sme": ~(e["penny"].fillna(False).astype(bool) | e["sme"].fillna(False).astype(bool)),
        "clean_actions": ~e["ticker"].isin(unadj_tickers),
        **{c: e[c] for c in pit_cols},
    }
    out = []
    for name, m in masks.items():
        if which and name not in which:
            continue
        ee = e.copy()
        ee["eligible"] = ee["eligible"] & np.asarray(m, bool)
        _, _, sh = _run(cfg, prices, ee[elig.columns], n_draws)
        s = summarise_v4(sh)
        cnt = ee[ee["eligible"]].groupby("start_date").size()
        out.append(s.assign(variant=name, avg_pop=float(cnt.mean())))
    return pd.concat(out, ignore_index=True)


def definition_variants(cfg: Config, prices: pd.DataFrame, elig: pd.DataFrame, cpi: pd.Series,
                        nifty: pd.Series, n_draws: int = 1000) -> pd.DataFrame:
    cal = prices.index
    out = []
    defl = cpi.reindex(cal)
    rel = nifty.reindex(cal).ffill()
    ok = rel.notna()
    for name, d in [("real", defl), ("relative", rel)]:
        px = prices.div(d, axis=0)
        e = elig if name == "real" else elig[elig["start_date"].isin(cal[ok])]
        _, _, sh = _run(cfg, px, e, n_draws)
        out.append(summarise_v4(sh).assign(variant=name))
    return pd.concat(out, ignore_index=True)


def daily_cpi(cpi_csv, calendar: pd.DatetimeIndex) -> pd.Series:
    """Annual CPI (value = year average, placed mid-year), log-linear interpolation to days,
    extrapolated with the last year's growth beyond the last published year."""
    c = pd.read_csv(cpi_csv)
    ycol = [x for x in c.columns if "year" in x.lower()][0]
    vcol = [x for x in c.columns if x != ycol][0]
    c = c[[ycol, vcol]].dropna().astype(float).sort_values(ycol)
    t = pd.to_datetime(c[ycol].astype(int).astype(str) + "-07-01")
    x = (t - pd.Timestamp("2000-01-01")).dt.days.to_numpy(float)
    y = np.log(c[vcol].to_numpy(float))
    xc = (calendar - pd.Timestamp("2000-01-01")).days.to_numpy(float)
    g = (y[-1] - y[-2]) / (x[-1] - x[-2])
    yc = np.interp(xc, x, y)
    yc = np.where(xc > x[-1], y[-1] + g * (xc - x[-1]), yc)
    return pd.Series(np.exp(yc), index=calendar, name="cpi")


def value_weighted_single(stock_paths: pd.DataFrame, chars: pd.DataFrame, barrier_losses) -> pd.DataFrame:
    """P(ruin) for a single stock picked with probability proportional to market cap at s
    (= share of investable market value that is ruined), per start date, then summarised."""
    d = stock_paths.merge(chars[["start_date", "ticker", "mcap"]], on=["start_date", "ticker"], how="inner")
    rows = []
    for b in barrier_losses:
        h = f"hit_{b:.2f}"
        g = d.assign(wh=d[h] * d["mcap"]).groupby(["start_date", "T"]).agg(num=("wh", "sum"), den=("mcap", "sum"),
                                                                          n_paths=("ticker", "size")).reset_index()
        rows.append(g.assign(p=g["num"] / g["den"], q=np.nan, n=1, barrier_loss=b))
    sh = pd.concat(rows, ignore_index=True)
    return summarise_v4(sh)
