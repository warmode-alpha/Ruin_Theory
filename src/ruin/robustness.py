"""Phase 5 robustness models: 'rare-crash' Merton and a stationary block bootstrap.

Run: python -m ruin.robustness merton_thr_mc | bootstrap_mc


The MLE Merton fit (Phase 4) put ~100 small symmetric jumps per year into the
model, which made it behave like another fat-tailed distribution. Here jumps
are calibrated by thresholding (models.merton.fit_threshold): only returns
beyond 3 robust SDs count as jumps. Same units (all stocks + the same 300
portfolios), same drift matching, same simulation sizes and seeds scheme.
"""
from __future__ import annotations

import logging
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from .config import PROJECT_ROOT, Config, load_config
from .model_pipeline import log_returns
from .models import bootstrap, merton
from .models.simulate import mc_ruin
from .rng import get_rng

log = logging.getLogger(__name__)
NAME = "merton_thr_mc"
BOOT = "bootstrap_mc"


def _job(r, cfg_path, key, n_paths, name=NAME):
    cfg = load_config(cfg_path)
    r = r[np.isfinite(r)]
    levels = list(cfg.ruin.barrier_levels)
    H = [cfg.ruin.horizon_days(T) for T in cfg.ruin.horizons_years]
    if name == NAME:
        p = merton.fit_threshold(r, cfg.models["merton"]["jump_threshold_sd"])
        p["m_fitted"], p["m"] = p["m"], r.mean() - p["lam"] * p["mu_J"]       # drift matching
        draw = merton.sampler(p)
    else:
        L = cfg.models.get("bootstrap_mean_block", 63)
        p = {"mean_block": L, "n_obs": len(r)}
        draw = bootstrap.sampler(r, L)
    out = mc_ruin(draw, get_rng(cfg.seed, "mc", name, key), levels, H, n_paths)
    return key, p, out


def run(cfg: Config, name: str = NAME) -> pd.DataFrame:
    t0 = time.time()
    R = log_returns(cfg)
    params = pd.read_parquet(cfg.data.processed_dir / "model_params.parquet")
    jobs = []
    for _, row in params.iterrows():
        if row["n"] == 1:
            r = R[row["key"]].to_numpy()
            npth = cfg.models["n_sims_stock"]
        else:
            mem = row["members"].split(",")
            r = np.log1p(np.expm1(R[mem]).mean(axis=1, skipna=False)).dropna().to_numpy()
            npth = cfg.models["n_sims_portfolio"]
        jobs.append((r, str(cfg.source_path), row["key"], npth, int(row["n"])))
    rows, prm = [], []
    with ProcessPoolExecutor(max_workers=cfg.models["n_workers"]) as ex:
        futs = [(ex.submit(_job, r, c, k, npth, name), n) for r, c, k, npth, n in jobs]
        for i, (f, n) in enumerate(futs):
            key, p, out = f.result()
            prm.append({"key": key, "n": n, **{f"{name}.{k}": v for k, v in p.items()}})
            for a, bl in enumerate(cfg.ruin.barrier_losses):
                for b, T in enumerate(cfg.ruin.horizons_years):
                    rows.append({"n": n, "key": key, "model": name, "barrier_loss": bl, "T": T,
                                 "p": out["p"][a, b], "se": out["se"][a, b],
                                 "p_terminal": out["p_terminal"][a, b]})
            if i % 100 == 0:
                log.info("%s %d/%d (%.0fs)", name, i, len(jobs), time.time() - t0)
    df = pd.DataFrame(rows)
    df.to_parquet(cfg.data.processed_dir / f"model_pruin_units_{name}.parquet", index=False)
    pd.DataFrame(prm).to_parquet(cfg.data.processed_dir / f"model_params_{name}.parquet", index=False)
    return df


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    import sys
    from .config import load_config as _lc
    run(_lc(), sys.argv[1] if len(sys.argv) > 1 else NAME)
