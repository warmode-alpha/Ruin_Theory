"""Out-of-sample AR-GARCH forecasts of ruin (v4.4, response to the v4.3 review).

Same design as ``forecast.py`` (trailing three years of daily returns only, zero drift, realised
first passage after s), on a lighter grid because each unit needs a maximum-likelihood fit:

  start dates   every third monthly start date from August 2008 (quarterly)
  units         ``n_single`` random eligible single stocks and ``n_ports`` random equal-weight
                buy-and-hold portfolios of 3 and of 10 stocks per start date
  horizons      1 and 3 years (one simulation of 3 years; the 1-year outcome is read off it)
  forecasters   GBM0 and GBM0_q21 (closed forms, as in forecast.py, recomputed on the same units
                so that comparisons are like for like) and AR(1)-GARCH(1,1) and AR(5)-GARCH(1,1)
                with Gaussian errors and zero unconditional mean (``zerodrift.fit_argarch``),
                simulated with ``n_paths`` paths from a stationary start
"""
from __future__ import annotations

import logging
import multiprocessing as mp
import warnings
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from ..empirical import _ffill_rows, portfolio_wealth
from ..rng import get_rng
from .forecast import gbm_fp, q_sigma
from .zerodrift import argarch_sampler, fit_argarch

log = logging.getLogger(__name__)
METHODS_AR = ["GBM0", "GBM0_q21", "AR1G", "AR5G"]
_G: dict = {}


def _ar_hits(r: np.ndarray, lags: int, levels, Hs, n_paths, rng) -> tuple[np.ndarray, float]:
    """P(min wealth <= b within H) for each b, H under a zero-mean AR(lags)-GARCH(1,1) fit to r."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        par = fit_argarch(r, lags)
    if not par["converged"] or par["alpha"] + par["beta"] >= 0.999 or np.sum(np.abs(par["phi"])) >= 0.95:
        return np.full((len(levels), len(Hs)), np.nan), float(np.sum(par["phi"]))
    paths = argarch_sampler(par)(rng, max(Hs), n_paths)
    m = np.minimum.accumulate(np.cumsum(paths, axis=0), axis=0)
    out = np.array([[np.mean(m[H - 1] <= np.log(b)) for H in Hs] for b in levels])
    return out, float(np.sum(par["phi"]))


def one_start(args):
    s, i0, Hs, js, levels, W, min_hist, n_single, n_ports, n_paths, seed = args
    P, last_obs = _G["P"], _G["last_obs"]
    Ph = P[i0 - W: i0 + 1, js]
    with np.errstate(divide="ignore", invalid="ignore"):
        lr = np.diff(np.log(Ph), axis=0)
    Hmax = max(Hs)
    ok = (np.isfinite(lr).sum(axis=0) >= min_hist) & (last_obs[js] >= i0 + Hs[0])
    if ok.sum() < 15:
        return []
    js, lr = js[ok], lr[:, ok]
    full = last_obs[js] >= i0 + Hmax                       # stocks that exist for the long horizon
    Hend = min(i0 + Hmax, P.shape[0] - 1)
    R = _ffill_rows(P[i0: Hend + 1, js] / P[i0, js])
    rng = get_rng(seed, "v4_forecast_ar", str(pd.Timestamp(s).date()))
    rows = []
    for n in (1, 3, 10):
        if n == 1:
            pick = rng.choice(len(js), size=min(n_single, len(js)), replace=False)[:, None]
        else:
            pick = np.argsort(rng.random((n_ports, len(js))), axis=1)[:, :n]
        k_units = pick.shape[0]
        wts = np.zeros((len(js), k_units))
        wts[pick, np.arange(k_units)[:, None]] = 1.0 / n
        Wf = portfolio_wealth(R, wts) if n > 1 else R[:, pick[:, 0]]
        simple = np.expm1(lr)
        for k in range(k_units):
            with np.errstate(invalid="ignore"), warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                mret = np.nanmean(simple[:, pick[k]], axis=1)
            h = np.log1p(mret[np.isfinite(mret)])
            sd, s21 = h.std(ddof=1), q_sigma(h, 21)
            fa1, phi1 = _ar_hits(h, 1, levels, Hs, n_paths, rng)
            fa5, phi5 = _ar_hits(h, 5, levels, Hs, n_paths, rng)
            for t, H in enumerate(Hs):
                if i0 + H > P.shape[0] - 1 or (n == 1 and H > Hs[0] and not full[pick[k, 0]]) or \
                        (n > 1 and H > Hs[0] and not full[pick[k]].all()):
                    continue
                mins = np.fmin.reduce(Wf[1: H + 1, k])
                row = {"start_date": s, "T": round(H / Hs[0]), "n": n, "unit": k, "phi1": phi1, "phi5": phi5}
                for i, b in enumerate(levels):
                    bl = f"{1 - b:.2f}"
                    row[f"hit_{bl}"] = bool(mins <= b)
                    row[f"GBM0_{bl}"] = gbm_fp(np.zeros(1), np.array([sd]), np.array([sd]), b, H)[0]
                    row[f"GBM0_q21_{bl}"] = gbm_fp(np.zeros(1), np.array([s21]), np.array([sd]), b, H)[0]
                    row[f"AR1G_{bl}"] = fa1[i, t]
                    row[f"AR5G_{bl}"] = fa5[i, t]
                rows.append(row)
    return rows


def run(cfg, prices: pd.DataFrame, elig: pd.DataFrame, n_single: int = 100, n_ports: int = 100,
        n_paths: int = 400, W: int = 756, min_hist: int = 504, every: int = 3, workers: int = 4) -> pd.DataFrame:
    levels = list(cfg.ruin.barrier_levels)
    Hs = [cfg.ruin.horizon_days(1), cfg.ruin.horizon_days(3)]
    cal = prices.index
    P = prices.to_numpy(float)
    fin = np.isfinite(P)
    last_obs = np.where(fin.any(axis=0), P.shape[0] - 1 - np.argmax(fin[::-1], axis=0), -1)
    col = {t: j for j, t in enumerate(prices.columns)}
    eg = elig[elig["eligible"]]
    tasks = []
    for s, g in sorted(eg.groupby("start_date")):
        i0 = cal.get_loc(s)
        if i0 - W < 0 or i0 + Hs[0] > len(cal) - 1:
            continue
        js = np.array([col[t] for t in g["ticker"] if t in col])
        tasks.append((s, i0, Hs, js, levels, W, min_hist, n_single, n_ports, n_paths, cfg.seed))
    tasks = tasks[::every]
    log.info("%d AR-GARCH forecast start dates", len(tasks))
    _G.update(P=P, last_obs=last_obs)
    rows = []
    with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("fork")) as ex:
        for k, r in enumerate(ex.map(one_start, tasks, chunksize=1)):
            rows += r
            log.info("AR-GARCH forecast start %d/%d", k + 1, len(tasks))
    return pd.DataFrame(rows)
