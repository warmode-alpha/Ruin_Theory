"""Zero-drift model comparison and an explicit serial-dependence model (review of v4.2).

The main model comparison (Phase 4) matches every model's drift to the unit's full-sample mean log
return, which is positive for most portfolios. With positive drift a first-passage probability is
low, so part of the measured shortfall could be a drift effect. Here every model is rerun with ZERO
drift on the same units (all 300 fitted portfolios, and the 400-stock subsample of the block-length
experiment), and an explicit dependence model is added:

  gbm0        closed-form GBM, zero drift, daily volatility (BGK daily-monitoring correction)
  gbm0_q21    the same with volatility from overlapping 21-day returns (sigma^2 * VR(21))
  garch0      GARCH(1,1), Gaussian, zero mean
  argarch0    AR(1)-GARCH(1,1): r_t = phi r_{t-1} + e_t, GARCH(1,1) errors, zero unconditional mean
  ar5garch0   AR(5)-GARCH(1,1): same with five lags (weekly persistence)
  boot1_0     i.i.d. bootstrap of demeaned returns
  boot63_0    stationary block bootstrap (mean block 63 days) of demeaned returns
Simulations start from a 500-day burn-in (stationary state), as in Phase 4.
"""
from __future__ import annotations

import logging
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from arch import arch_model

from ..config import load_config
from ..models import bootstrap
from ..models.simulate import mc_ruin
from ..rng import get_rng
from .forecast import gbm_fp, q_sigma

log = logging.getLogger(__name__)
MODELS = ["gbm0", "gbm0_q21", "garch0", "argarch0", "ar5garch0", "boot1_0", "boot63_0"]


def fit_argarch(r: np.ndarray, lags: int = 1) -> dict:
    am = arch_model(np.asarray(r, float) * 100, mean="AR", lags=lags, vol="GARCH", p=1, q=1, dist="normal",
                    rescale=False)
    res = am.fit(disp="off", show_warning=False)
    p = res.params
    phi = np.array([p[c] for c in p.index if c.endswith("]") and not c.startswith(("alpha", "beta"))], float)
    return {"phi": phi, "omega": p["omega"] / 1e4, "alpha": p["alpha[1]"], "beta": p["beta[1]"],
            "sample_var": float(np.var(r)), "converged": int(res.convergence_flag == 0)}


def argarch_sampler(par: dict, burn_in: int = 500):
    phi, om, al, be, v0 = par["phi"], par["omega"], par["alpha"], par["beta"], par["sample_var"]
    k = len(phi)

    def draw(rng: np.random.Generator, n_steps: int, n_paths: int) -> np.ndarray:
        var = np.full(n_paths, v0 * (1 - min(0.99, float(np.sum(phi ** 2)))))
        e = np.zeros(n_paths)
        hist = np.zeros((k, n_paths))                  # hist[0] = r_{t-1}, hist[1] = r_{t-2}, ...
        out = np.empty((n_steps, n_paths))
        for t in range(-burn_in, n_steps):
            var = om + al * e ** 2 + be * var
            e = np.sqrt(var) * rng.standard_normal(n_paths)
            r = phi @ hist + e
            hist = np.vstack([r[None, :], hist[:-1]]) if k > 1 else r[None, :]
            if t >= 0:
                out[t] = r
        return out
    return draw


def garch0_sampler(r: np.ndarray, burn_in: int = 500):
    from ..models import garch
    par = garch.fit(r)
    par["mu"] = 0.0
    return garch.sampler(par, burn_in), par


def _job(r, cfg_path, key, n, n_paths):
    cfg = load_config(cfg_path)
    levels = list(cfg.ruin.barrier_levels)
    Hs = [cfg.ruin.horizon_days(T) for T in cfg.ruin.horizons_years]
    r = r[np.isfinite(r)]
    sd = r.std(ddof=1)
    out, extra = {}, {}
    z = np.zeros(1)
    out["gbm0"] = np.array([[gbm_fp(z, np.array([sd]), np.array([sd]), b, H)[0] for H in Hs] for b in levels])
    s21 = q_sigma(r, 21)
    out["gbm0_q21"] = np.array([[gbm_fp(z, np.array([s21]), np.array([sd]), b, H)[0] for H in Hs] for b in levels])
    extra["vr21"] = (s21 / sd) ** 2
    draw, gp = garch0_sampler(r)
    out["garch0"] = mc_ruin(draw, get_rng(cfg.seed, "zd_garch0", key), levels, Hs, n_paths)["p"]
    for name, lags in (("argarch0", 1), ("ar5garch0", 5)):
        try:
            par = fit_argarch(r, lags)
            out[name] = mc_ruin(argarch_sampler(par), get_rng(cfg.seed, "zd_" + name, key), levels, Hs, n_paths)["p"]
            extra[f"{name}_phi_sum"] = float(np.sum(par["phi"]))
        except Exception as exc:                       # noqa: BLE001
            log.warning("%s failed for %s: %s", name, key, exc)
            out[name] = np.full((len(levels), len(Hs)), np.nan)
            extra[f"{name}_phi_sum"] = np.nan
    dm = r - r.mean()
    for name, L in (("boot1_0", 1), ("boot63_0", 63)):
        out[name] = mc_ruin(bootstrap.sampler(dm, L), get_rng(cfg.seed, "zd_" + name, key), levels, Hs, n_paths)["p"]
    return key, n, out, extra


def run(cfg, R: pd.DataFrame, params: pd.DataFrame, stock_keys, n_paths_stock=1000, n_paths_port=2000):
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
        jobs.append((r, str(cfg.source_path), row["key"], int(row["n"]), npth))
    rows, ex_rows = [], []
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=cfg.models["n_workers"]) as ex:
        futs = [ex.submit(_job, *j) for j in jobs]
        for i, f in enumerate(futs):
            key, n, out, extra = f.result()
            ex_rows.append({"key": key, "n": n, **extra})
            for m, p in out.items():
                for a, bl in enumerate(cfg.ruin.barrier_losses):
                    for b, T in enumerate(cfg.ruin.horizons_years):
                        rows.append({"n": n, "key": key, "model": m, "barrier_loss": bl, "T": T, "p": p[a, b]})
            if i % 50 == 0:
                log.info("zero-drift job %d/%d (%.0fs)", i, len(jobs), time.time() - t0)
    return pd.DataFrame(rows), pd.DataFrame(ex_rows)
