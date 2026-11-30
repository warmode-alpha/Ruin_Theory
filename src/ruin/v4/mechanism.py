"""Why do i.i.d. models understate ruin? (referee Major 2, beta item, Major 6).

1. Variance ratios on investable series
   VR(q) = Var(q-day log return) / (q Var(1-day)), overlapping sums, with the Lo-MacKinlay
   (1988) heteroskedasticity-robust z statistic z*(q). Computed for:
     nifty50_tri      Nifty 50 Total Returns Index (NSE), large caps only
     vw_eligible      value-weighted index of the liquidity-eligible universe (prev-day mcap)
     vw_top100        value-weighted index of the 100 largest stocks by previous-day mcap
     ew_eligible      equal-weight, daily-rebalanced eligible universe (the v3 series)
     median_stock     median of single-stock VRs (eligible-ever stocks, >= 3 years of returns)
   and on WEEKLY returns (Wednesday to Wednesday, q in weeks), which dilutes the
   non-synchronous-trading bias of Lo and MacKinlay (1990): stale small-cap prices make an
   equal-weight index's daily returns positively autocorrelated even if true values are not.

2. Thin-trading-robust beta
   Dimson (1979) beta = sum of slopes on lagged, contemporaneous and leading market returns
   (k = -1, 0, +1), and a weekly-return beta; both against the Nifty 50 TRI, full history.
   Their Spearman correlation with per-stock P(ruin) is compared with the daily OLS beta.

3. Block-length experiment (the mechanism test)
   The stationary block bootstrap resamples a unit's own daily returns in blocks of mean
   length L. L = 1 is an i.i.d. bootstrap: the exact empirical return distribution (all fat
   tails, skew, jumps) but no dependence across days. Raising L restores serial dependence up
   to about L days and changes nothing else. If P(ruin) rises with L toward the empirical
   value, missing multi-day dependence - not the shape of the daily distribution - is what
   i.i.d. models get wrong.
"""
from __future__ import annotations

import logging
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from scipy import stats

from ..config import Config, load_config
from ..models import bootstrap
from ..models.simulate import mc_ruin
from ..rng import get_rng

log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# 1. variance ratios
# ---------------------------------------------------------------------------
def lo_mackinlay(r: np.ndarray, q: int) -> tuple[float, float]:
    """VR(q) and heteroskedasticity-robust z*(q) (Lo and MacKinlay 1988, eqs. 13-20)."""
    r = np.asarray(r, float)
    r = r[np.isfinite(r)]
    n = len(r)
    if n < 3 * q:
        return np.nan, np.nan
    mu = r.mean()
    e = r - mu
    s1 = (e @ e) / (n - 1)
    cs = np.concatenate([[0.0], np.cumsum(r)])
    rq = cs[q:] - cs[:-q] - q * mu
    m = q * (n - q + 1) * (1 - q / n)
    sq = (rq @ rq) / m
    vr = sq / s1
    denom = (e @ e) ** 2
    theta = 0.0
    for j in range(1, q):
        dj = n * np.sum(e[j:] ** 2 * e[:-j] ** 2) / denom
        theta += (2 * (q - j) / q) ** 2 * dj
    z = np.sqrt(n) * (vr - 1) / np.sqrt(theta) if theta > 0 else np.nan
    return float(vr), float(z)


def weekly(series_level: pd.Series) -> pd.Series:
    lv = series_level.dropna()
    w = lv.resample("W-WED").last().dropna()
    return np.log(w).diff().dropna()


def vr_table(levels: dict[str, pd.Series], stock_R: pd.DataFrame | None = None,
             qd=(5, 21, 63, 252), qw=(4, 13, 52)) -> pd.DataFrame:
    rows = []
    for name, lv in levels.items():
        rd = np.log(lv.dropna()).diff().dropna()
        rw = weekly(lv)
        for q in qd:
            vr, z = lo_mackinlay(rd.to_numpy(), q)
            rows.append({"series": name, "freq": "daily", "q": q, "VR": vr, "z_star": z, "n_obs": len(rd)})
        for q in qw:
            vr, z = lo_mackinlay(rw.to_numpy(), q)
            rows.append({"series": name, "freq": "weekly", "q": q, "VR": vr, "z_star": z, "n_obs": len(rw)})
    if stock_R is not None:
        good = stock_R.columns[stock_R.notna().sum() >= 756]
        for q in qd:
            v = [lo_mackinlay(stock_R[c].to_numpy(), q)[0] for c in good]
            rows.append({"series": "median_stock", "freq": "daily", "q": q, "VR": float(np.nanmedian(v)),
                         "z_star": np.nan, "n_obs": len(good)})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# 2. betas
# ---------------------------------------------------------------------------
def betas(R: pd.DataFrame, rm: pd.Series, prices_obs: pd.DataFrame, bench_level: pd.Series,
          min_obs: int = 250) -> pd.DataFrame:
    rm = rm.reindex(R.index)
    X = pd.concat([rm.shift(1), rm, rm.shift(-1)], axis=1).to_numpy()
    out = []
    bw = weekly(bench_level)
    for t in R.columns:
        y = R[t].to_numpy()
        m = np.isfinite(y) & np.isfinite(X).all(axis=1)
        row = {"ticker": t, "beta_ols": np.nan, "beta_dimson": np.nan, "beta_weekly": np.nan}
        if m.sum() >= min_obs:
            x0 = X[m, 1]
            row["beta_ols"] = np.cov(y[m], x0)[0, 1] / np.var(x0, ddof=1)
            A = np.column_stack([np.ones(m.sum()), X[m]])
            coef = np.linalg.lstsq(A, y[m], rcond=None)[0]
            row["beta_dimson"] = coef[1:].sum()
        rw = weekly(prices_obs[t])
        j = pd.concat([rw, bw], axis=1, keys=["i", "m"]).dropna()
        if len(j) >= 52:
            row["beta_weekly"] = j["i"].cov(j["m"]) / j["m"].var()
        out.append(row)
    return pd.DataFrame(out).set_index("ticker")


# ---------------------------------------------------------------------------
# 3. block-length experiment
# ---------------------------------------------------------------------------
def _boot_job(r, cfg_path, key, n_paths, L):
    cfg = load_config(cfg_path)
    levels = list(cfg.ruin.barrier_levels)
    H = [cfg.ruin.horizon_days(T) for T in cfg.ruin.horizons_years]
    draw = bootstrap.sampler(r[np.isfinite(r)], L)
    out = mc_ruin(draw, get_rng(cfg.seed, "mc_blocklen", L, key), levels, H, n_paths)
    return key, L, out


def block_length_experiment(cfg: Config, R: pd.DataFrame, params: pd.DataFrame, stock_keys,
                            Ls=(1, 5, 21, 63, 126, 252), n_paths_stock: int = 2000,
                            n_paths_port: int = 5000) -> pd.DataFrame:
    jobs = []
    for _, row in params.iterrows():
        if row["n"] == 1:
            if row["key"] not in stock_keys:
                continue
            r, npth = R[row["key"]].to_numpy(), n_paths_stock
        else:
            mem = row["members"].split(",")
            r = np.log1p(np.expm1(R[mem]).mean(axis=1, skipna=False)).dropna().to_numpy()
            npth = n_paths_port
        for L in Ls:
            jobs.append((r, str(cfg.source_path), row["key"], npth, L, int(row["n"])))
    rows = []
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=cfg.models["n_workers"]) as ex:
        futs = [(ex.submit(_boot_job, r, c, k, npth, L), n) for r, c, k, npth, L, n in jobs]
        for i, (f, n) in enumerate(futs):
            key, L, out = f.result()
            for a, bl in enumerate(cfg.ruin.barrier_losses):
                for b, T in enumerate(cfg.ruin.horizons_years):
                    rows.append({"n": n, "key": key, "L": L, "barrier_loss": bl, "T": T,
                                 "p": out["p"][a, b], "se": out["se"][a, b]})
            if i % 200 == 0:
                log.info("block-length job %d/%d (%.0fs)", i, len(jobs), time.time() - t0)
    return pd.DataFrame(rows)


def spearman_rows(meas: pd.DataFrame, ruin: pd.DataFrame, cols) -> pd.DataFrame:
    rows = []
    hit = [c for c in ruin.columns if c.startswith("hit_")]
    for T, g in ruin.groupby("T"):
        d = g.set_index("ticker").join(meas, how="inner")
        for h in hit:
            for c in cols:
                x = d[[c, h]].dropna()
                if len(x) > 30 and x[h].nunique() > 1:
                    rho, pv = stats.spearmanr(x[c], x[h])
                    rows.append({"T": T, "barrier_loss": float(h.split("_")[1]), "measure": c, "rho": rho,
                                 "p_value": pv, "n_stocks": len(x)})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# 4. model error by size class (does the i.i.d. failure depend on what is held?)
# ---------------------------------------------------------------------------
def _bucket_job(r, cfg_path, key, n_paths):
    from ..models import garch, gbm
    cfg = load_config(cfg_path)
    r = r[np.isfinite(r)]
    levels = list(cfg.ruin.barrier_levels)
    H = [cfg.ruin.horizon_days(T) for T in cfg.ruin.horizons_years]
    g = gbm.fit(r)
    out = {"gbm_cf_disc": np.array([[gbm.first_passage_prob(g["nu"], g["sigma"], b, h, True) for h in H]
                                    for b in levels])}
    gp = garch.fit(r, cfg.models["garch"]["innovations"])
    gp["mu"] = g["nu"]
    out["garch_mc"] = mc_ruin(garch.sampler(gp, cfg.models["garch"]["burn_in"]),
                              get_rng(cfg.seed, "bucket", "garch", key), levels, H, n_paths)["p"]
    for L in (1, 63):
        out[f"boot_L{L}"] = mc_ruin(bootstrap.sampler(r, L), get_rng(cfg.seed, "bucket", L, key),
                                    levels, H, n_paths)["p"]
    return key, out


def bucket_model_comparison(cfg: Config, R: pd.DataFrame, elig: pd.DataFrame, chars: pd.DataFrame,
                            sizes=(3, 5, 10), k: int = 60, n_paths: int = 2000, min_days: int = 756) -> pd.DataFrame:
    """Portfolios drawn inside each point-in-time size class (same pools as the empirical
    bucket variants), >= 3 years of common observed days; GBM (closed form), GARCH and
    stationary bootstrap with L = 1 (i.i.d.) and L = 63."""
    e = elig[elig["eligible"]].merge(chars[["start_date", "ticker", "bucket"]], on=["start_date", "ticker"])
    obs = R.notna()
    jobs = []
    for bk, gb in e.groupby("bucket"):
        if bk not in ("Large", "Mid", "Small", "Micro"):
            continue
        pools = {s: [t for t in g["ticker"] if t in R.columns] for s, g in gb.groupby("start_date")}
        starts = np.array(sorted(pools))
        for n in sizes:
            rng = get_rng(cfg.seed, "bucket_portfolios", bk, n)
            got, tries = 0, 0
            while got < k and tries < 50 * k:
                tries += 1
                s = starts[rng.integers(len(starts))]
                if len(pools[s]) < n:
                    continue
                mem = sorted(rng.choice(pools[s], n, replace=False).tolist())
                if obs[mem].all(axis=1).sum() < min_days:
                    continue
                rp = np.log1p(np.expm1(R[mem]).mean(axis=1, skipna=False)).dropna().to_numpy()
                jobs.append((rp, f"{bk}_P{n}_{got:03d}", bk, n))
                got += 1
    rows = []
    with ProcessPoolExecutor(max_workers=cfg.models["n_workers"]) as ex:
        futs = [(ex.submit(_bucket_job, r, str(cfg.source_path), key, n_paths), bk, n) for r, key, bk, n in jobs]
        for f, bk, n in futs:
            key, out = f.result()
            for model, p in out.items():
                for a, bl in enumerate(cfg.ruin.barrier_losses):
                    for b, T in enumerate(cfg.ruin.horizons_years):
                        rows.append({"bucket": bk, "n": n, "key": key, "model": model, "barrier_loss": bl,
                                     "T": T, "p": float(p[a, b])})
    return pd.DataFrame(rows)
