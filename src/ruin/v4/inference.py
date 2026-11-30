"""Inference for estimates built from overlapping monthly start dates.

p_s is the ruin share among paths starting in month s; the estimate is p = mean_s p_s.
Adjacent T-year windows overlap by (12T-1)/(12T), so the p_s series is highly persistent
and a 10-year estimate over ~125 start months rests on about two independent windows.
Three intervals are reported, from least to most conservative:

  NW     Newey-West (Bartlett, lag 12T), as in v3. Known to be too narrow when the lag
         is close to the sample size.
  MBB    circular moving-block bootstrap of the p_s series, block length
         b = min(12T, floor(n/2)), 4,000 replications, percentile interval. Keeps the
         dependence within blocks; with b capped at n/2 it still understates uncertainty
         for T = 10 and is reported for comparison.
  EFFN   effective-sample interval: n_eff = (n + 12T - 1) / (12T) independent windows
         (number of non-overlapping T-year windows the start dates span);
         p +/- t_{0.975, max(n_eff - 1, 1)} * sd(p_s) / sqrt(n_eff).
         sd(p_s) is the dispersion of single-start-month estimates, each the ruin rate of one
         T-year window, so this treats the sample as n_eff draws of that rate.
The paper reports MBB as its interval and EFFN to show how little the long-horizon data
identify: with ~2 independent 10-year windows EFFN spans [0, 1] for most cells, so 5- and
10-year estimates are presented as descriptive, alongside the start-year cohort range.

Sensitivity of each cell to the crisis and sub-period:
  ex_gfc     start dates in 2007-2008 removed
  post2010   start dates from 2010-01 only
  loyo_min / loyo_max  leave-one-start-year-out range of the estimate
  cohort_min / cohort_max  lowest and highest start-year average of p_s (how much the answer
             depends on WHEN the investor started)
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from ..empirical import newey_west_se


def mbb_ci(x: np.ndarray, block: int, reps: int = 4000, seed: int = 0, level: float = 0.95):
    x = np.asarray(x, float)
    n = len(x)
    if n < 4:
        return np.nan, np.nan
    b = max(1, min(block, n // 2))
    k = int(np.ceil(n / b))
    rng = np.random.default_rng(seed)
    xx = np.concatenate([x, x[:b]])
    cs = np.concatenate([[0.0], np.cumsum(xx)])
    starts = rng.integers(0, n, (reps, k))
    sums = (cs[starts + b] - cs[starts]).sum(axis=1)
    means = sums / (k * b)
    a = (1 - level) / 2
    return float(np.quantile(means, a)), float(np.quantile(means, 1 - a))


def effn_ci(x: np.ndarray, T: int, level: float = 0.95):
    x = np.asarray(x, float)
    n = len(x)
    n_eff = (n + 12 * T - 1) / (12 * T)
    df = max(n_eff - 1, 1.0)
    h = stats.t.ppf(0.5 + level / 2, df) * x.std(ddof=1) / np.sqrt(n_eff)
    return float(x.mean() - h), float(x.mean() + h), float(n_eff)


def summarise_v4(shares: pd.DataFrame, value: str = "p", seed: int = 20261129) -> pd.DataFrame:
    out = []
    for (b, T, n), g in shares.groupby(["barrier_loss", "T", "n"]):
        g = g.sort_values("start_date")
        x = g[value].to_numpy(float)
        m = x.mean()
        se = newey_west_se(x, 12 * T)
        lo_b, hi_b = mbb_ci(x, 12 * T, seed=seed + int(100 * b) + T + n)
        lo_e, hi_e, neff = effn_ci(x, T)
        yr = g["start_date"].dt.year
        loyo = [x[yr.to_numpy() != y].mean() for y in sorted(yr.unique())]
        coh = pd.Series(x).groupby(yr.to_numpy()).mean()
        gfc = g["start_date"].between("2007-01-01", "2008-12-31").to_numpy()
        post = (g["start_date"] >= "2010-01-01").to_numpy()
        out.append({"barrier_loss": b, "T": T, "n": n, "p_ruin": m,
                    "nw_lo": m - 1.96 * se, "nw_hi": m + 1.96 * se,
                    "mbb_lo": lo_b, "mbb_hi": hi_b, "effn_lo": max(lo_e, 0.0), "effn_hi": min(hi_e, 1.0),
                    "n_eff": neff, "n_starts": len(x),
                    "ex_gfc": x[~gfc].mean() if (~gfc).any() else np.nan,
                    "post2010": x[post].mean() if post.any() else np.nan,
                    "loyo_min": min(loyo), "loyo_max": max(loyo),
                    "cohort_min": coh.min(), "cohort_max": coh.max(),
                    "first_start": g["start_date"].min().date(), "last_start": g["start_date"].max().date()})
    return pd.DataFrame(out).sort_values(["barrier_loss", "T", "n"]).reset_index(drop=True)
