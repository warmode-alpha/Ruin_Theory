"""Phase 4: model-based probability of ruin.

For every stock (size 1) and for random portfolios of size 3/5/10:
  1. build the daily log-return series (adjacent observed days only, so returns
     across forward-filled or missing days are excluded);
  2. fit GBM, Student-t, GARCH(1,1) and Merton jump-diffusion on the full history;
  3. pin every model's mean daily log return to the sample mean (drift matching,
     config models.drift), so model differences reflect distribution shape only;
  4. compute P(ruin) for every (barrier, horizon):
       gbm_cf       GBM closed form, continuous monitoring
       gbm_cf_disc  GBM closed form with the daily-monitoring (BGK) correction
       gbm_mc, student_t_mc, garch_mc, merton_mc   Monte Carlo, daily steps
Portfolio models are fitted to the portfolio's own daily return series, as a
practitioner would model portfolio P&L. Returns are equal-weighted and
rebalanced daily, an approximation to buy-and-hold over the fitting window.

Aggregation (comparable to the empirical estimator)
  size 1: for each start date s, average the model P(ruin) of the stocks in the
          empirical population E(s, T), then average over start dates. Weights
          are identical to the empirical estimate, so any difference comes from
          the model, not the mix of stocks.
  size n: average over the sampled portfolios. Each is drawn by picking an
          empirical start date at random, then n distinct stocks eligible on it.
"""
from __future__ import annotations

import json
import logging
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from .config import PROJECT_ROOT, Config, load_config
from .models import garch, gbm, merton, student_t
from .models.simulate import mc_ruin
from .rng import get_rng
from .run_log import ExperimentLog, snapshot_run

log = logging.getLogger(__name__)
MC_MODELS = ["gbm_mc", "student_t_mc", "garch_mc", "merton_mc"]
ALL_MODELS = ["gbm_cf", "gbm_cf_disc"] + MC_MODELS


def log_returns(cfg: Config) -> pd.DataFrame:
    """Calendar x ticker daily log returns; NaN unless both days are observed (not filled)."""
    p = pd.read_parquet(cfg.data.processed_dir / "prices_clean.parquet")
    p.loc[p["ffilled"], "adj_close"] = np.nan
    w = p.pivot(index="date", columns="ticker", values="adj_close")
    return np.log(w).diff()


def evaluate(r: np.ndarray, cfg_path: str, key: str, n_paths: int) -> dict:
    """Fit all models to one return series and compute P(ruin). Runs in a worker."""
    cfg = load_config(cfg_path)
    rcfg, m = cfg.ruin, cfg.models
    levels = list(rcfg.barrier_levels)
    H = [rcfg.horizon_days(T) for T in rcfg.horizons_years]
    r = r[np.isfinite(r)]
    params = {
        "gbm": gbm.fit(r),
        "student_t": student_t.fit(r),
        "garch": garch.fit(r, m["garch"]["innovations"]),
        "merton": merton.fit(r, m["merton"]["jump_threshold_sd"], m["merton"]["max_jumps_per_day"]),
    }
    # ---- drift matching ----------------------------------------------------
    # Each estimator implies a different mean log return. For example, GARCH QMLE
    # down-weights high-variance days, so its mu ignores much of a crash. Over
    # long horizons the drift dominates ruin, so we pin every model's expected
    # daily log return to the sample mean nu_hat. Model differences then reflect
    # tail / clustering / jump structure only. Fitted locations are kept as *_fitted.
    nu = params["gbm"]["nu"]
    if m.get("drift", "match_sample_mean") == "match_sample_mean":
        t_, g_, j_ = params["student_t"], params["garch"], params["merton"]
        t_["loc_fitted"], t_["loc"] = t_["loc"], nu          # t symmetric: mean = loc (df > 1)
        g_["mu_fitted"], g_["mu"] = g_["mu"], nu
        j_["m_fitted"], j_["m"] = j_["m"], nu - j_["lam"] * j_["mu_J"]
    res = {"key": key, "n_obs": len(r), "params": params, "p": {}, "se": {}, "p_terminal": {}}
    g = params["gbm"]
    for name, disc in [("gbm_cf", False), ("gbm_cf_disc", True)]:
        res["p"][name] = np.array([[gbm.first_passage_prob(g["nu"], g["sigma"], b, h, disc)
                                    for h in H] for b in levels])
        res["se"][name] = np.zeros((len(levels), len(H)))
    samplers = {
        "gbm_mc": gbm.sampler(g),
        "student_t_mc": student_t.sampler(params["student_t"]),
        "garch_mc": garch.sampler(params["garch"], m["garch"]["burn_in"]),
        "merton_mc": merton.sampler(params["merton"]),
    }
    for name, draw in samplers.items():
        out = mc_ruin(draw, get_rng(cfg.seed, "mc", name, key), levels, H, n_paths)
        res["p"][name], res["se"][name], res["p_terminal"][name] = out["p"], out["se"], out["p_terminal"]
    return res


def _flatten(res: dict, cfg: Config, extra: dict) -> list[dict]:
    rows = []
    for model, p in res["p"].items():
        for i, bl in enumerate(cfg.ruin.barrier_losses):
            for j, T in enumerate(cfg.ruin.horizons_years):
                rows.append({**extra, "key": res["key"], "model": model, "barrier_loss": bl, "T": T,
                             "p": float(p[i, j]), "se": float(res["se"][model][i, j]),
                             "p_terminal": float(res["p_terminal"].get(model, np.full_like(p, np.nan))[i, j])})
    return rows


def _flat_params(res: dict, extra: dict) -> dict:
    d = {**extra, "key": res["key"], "n_obs": res["n_obs"]}
    for model, prm in res["params"].items():
        for k, v in prm.items():
            d[f"{model}.{k}"] = v
    return d


def sample_portfolios(cfg: Config, R: pd.DataFrame, elig: pd.DataFrame, n: int, k: int):
    """k random portfolios of size n: random empirical start date, n eligible stocks."""
    # v4: portfolios are drawn from the empirical populations (stocks eligible at s, the same
    # pool the empirical estimator samples from) and must share at least
    # models.portfolio_min_common_days observed trading days (default 756 = 3 years). v3 allowed
    # any common history, so a few portfolios were fitted on short windows inside a collapse and
    # dominated the deep-barrier, long-horizon averages. Rejected draws are counted and logged.
    rng = get_rng(cfg.seed, "model_portfolios", n)
    min_days = int(cfg.models.get("portfolio_min_common_days", 0))
    eg = elig[elig["eligible"]]
    starts = np.array(sorted(eg["start_date"].unique()))
    by_start = {s: g["ticker"].to_numpy() for s, g in eg.groupby("start_date")}
    obs = R.notna()
    out, rejected = [], 0
    while len(out) < k:
        s = starts[rng.integers(len(starts))]
        pool = [t for t in by_start[s] if t in R.columns]
        if len(pool) < n:
            continue
        members = sorted(rng.choice(pool, n, replace=False).tolist())
        if obs[members].all(axis=1).sum() < min_days:
            rejected += 1
            continue
        simple = np.expm1(R[members])
        rp = np.log1p(simple.mean(axis=1, skipna=False)).dropna()   # days with all members
        out.append((f"P{n}_{len(out):03d}", members, str(pd.Timestamp(s).date()), rp.to_numpy()))
    log.info("portfolios n=%d: %d kept, %d rejected for < %d common days", n, len(out), rejected, min_days)
    return out


def aggregate(stock_p: pd.DataFrame, port_p: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    paths = pd.read_parquet(cfg.data.processed_dir / "empirical_stock_paths.parquet")[["start_date", "T", "ticker"]]
    rows = []
    m = paths.merge(stock_p.rename(columns={"key": "ticker"}), on=["T", "ticker"])
    g = m.groupby(["model", "barrier_loss", "T", "start_date"]).agg(p=("p", "mean"), v=("se", lambda x: (x**2).sum() / len(x)**2))
    g = g.groupby(["model", "barrier_loss", "T"]).agg(p=("p", "mean"), mc_var=("v", "mean"), n_starts=("p", "size"))
    for (model, b, T), x in g.iterrows():
        rows.append({"model": model, "barrier_loss": b, "T": T, "n": 1, "p_model": x.p,
                     "se_mc": np.sqrt(x.mc_var / x.n_starts), "se_between": np.nan, "n_units": int(x.n_starts)})
    for (model, b, T, n), x in port_p.groupby(["model", "barrier_loss", "T", "n"]):
        rows.append({"model": model, "barrier_loss": b, "T": T, "n": n, "p_model": x["p"].mean(),
                     "se_mc": np.sqrt((x["se"] ** 2).sum()) / len(x),
                     "se_between": x["p"].std(ddof=1) / np.sqrt(len(x)), "n_units": len(x)})
    return pd.DataFrame(rows).sort_values(["barrier_loss", "T", "n", "model"]).reset_index(drop=True)


def main(cfg: Config) -> pd.DataFrame:
    t0 = time.time()
    snap = snapshot_run(cfg, "models")
    m = cfg.models
    R = log_returns(cfg)
    elig = pd.read_parquet(cfg.data.processed_dir / "eligibility.parquet")
    cfg_path = str(cfg.source_path)

    # Size-1 fits are needed only for stocks that enter an empirical population (the
    # aggregation weights each fit by the start dates on which the stock is a path).
    # Stocks never eligible carry zero weight; skipping them changes no result.
    used = set(pd.read_parquet(cfg.data.processed_dir / "empirical_stock_paths.parquet",
                               columns=["ticker"])["ticker"])
    jobs = [(R[t].to_numpy(), cfg_path, t, m["n_sims_stock"], {"n": 1}) for t in R.columns if t in used]
    for n in [s for s in cfg.portfolios.sizes if s > 1]:
        for key, members, s, rp in sample_portfolios(cfg, R, elig, n, m["portfolio_fits_per_size"]):
            jobs.append((rp, cfg_path, key, m["n_sims_portfolio"],
                         {"n": n, "members": ",".join(members), "drawn_at": s}))
    log.info("%d model jobs", len(jobs))

    rows, prows = [], []
    with ProcessPoolExecutor(max_workers=m["n_workers"]) as ex:
        futs = [(ex.submit(evaluate, r, c, k, npth), extra) for r, c, k, npth, extra in jobs]
        for i, (f, extra) in enumerate(futs):
            res = f.result()
            rows += _flatten(res, cfg, extra)
            prows.append(_flat_params(res, extra))
            if i % 50 == 0:
                log.info("model job %d/%d (%.0fs)", i, len(jobs), time.time() - t0)

    allp = pd.DataFrame(rows)
    params = pd.DataFrame(prows)
    proc = cfg.data.processed_dir
    allp.to_parquet(proc / "model_pruin_units.parquet", index=False)
    params.to_parquet(proc / "model_params.parquet", index=False)
    stock_p, port_p = allp[allp["n"] == 1], allp[allp["n"] > 1]
    agg = aggregate(stock_p, port_p, cfg)

    tdir = PROJECT_ROOT / cfg.outputs["tables_dir"]
    agg.to_csv(tdir / "model_pruin.csv", index=False)
    stock_p.pivot_table(index=["key", "T", "barrier_loss"], columns="model", values="p").to_csv(
        tdir / "model_pruin_by_stock.csv")

    # ---- sanity check: GBM MC vs closed form (discrete-corrected) per stock ----
    s = stock_p.pivot_table(index=["key", "barrier_loss", "T"], columns="model", values=["p", "se"])
    z = (s[("p", "gbm_mc")] - s[("p", "gbm_cf_disc")]) / s[("se", "gbm_mc")].replace(0, np.nan)
    z = z.dropna()
    sanity = {"n_cells": int(len(z)), "mean_z": round(float(z.mean()), 3), "sd_z": round(float(z.std()), 3),
              "share_|z|>1.96": round(float((z.abs() > 1.96).mean()), 4),
              "share_|z|>3": round(float((z.abs() > 3).mean()), 4),
              "mean_abs_diff_cf_cont_vs_mc_pp": round(float((s[("p", "gbm_cf")] - s[("p", "gbm_mc")]).abs().mean() * 100), 3),
              "mean_abs_diff_cf_disc_vs_mc_pp": round(float((s[("p", "gbm_cf_disc")] - s[("p", "gbm_mc")]).abs().mean() * 100), 3)}
    pst = params[params["n"] == 1]
    psum = {
        "student_t_df_median": float(pst["student_t.df"].median()),
        "student_t_df_below_3": int((pst["student_t.df"] < 3).sum()),
        "student_t_df_below_2": int((pst["student_t.df"] <= 2).sum()),
        "garch_persistence_median": float(pst["garch.persistence"].median()),
        "garch_persistence_ge_1": int((pst["garch.persistence"] >= 1).sum()),
        "garch_not_converged": int((pst["garch.converged"] == 0).sum()),
        "merton_lambda_median_per_year": float(pst["merton.lam"].median() * 252),
        "merton_muJ_median": float(pst["merton.mu_J"].median()),
        "merton_jump_var_share_median": float(pst["merton.jump_var_share"].median()),
        "merton_not_converged": int((pst["merton.converged"] == 0).sum()),
        "gbm_sigma_annual_median": float(pst["gbm.sigma"].median() * np.sqrt(252)),
        "gbm_nu_annual_median": float(pst["gbm.nu"].median() * 252),
    }
    (snap / "model_sanity.json").write_text(json.dumps({"sanity": sanity, "params": psum,
                                                         "seconds": round(time.time() - t0)}, indent=2))
    pd.Series({**sanity, **psum}).to_csv(tdir / "model_diagnostics.csv", header=["value"])

    elog = ExperimentLog(cfg)
    grid = agg.pivot_table(index=["barrier_loss", "T", "n"], columns="model", values="p_model")[ALL_MODELS]
    elog.section("Model-based P(ruin) (size 1 aggregated with empirical weights; sizes 3/5/10 = mean over "
                 f"{m['portfolio_fits_per_size']} fitted portfolios)", table=grid)
    elog.section("Model diagnostics: GBM MC vs closed form, parameter summary",
                 text="\n".join(f"- {k}: {v}" for k, v in {**sanity, **psum}.items()))
    return agg
