"""Phase 5 pipeline: assemble comparisons, rankings and diagnostics into tables."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from .compare import (aggregate_portfolio_model, aggregate_stock_model, disagreements,
                      monthly_avg_correlation, ratio_table, risk_measures, ruin_by_stock,
                      spearman_table, variance_ratio_table)
from .config import PROJECT_ROOT, Config
from .model_pipeline import log_returns
from .run_log import ExperimentLog, snapshot_run

GFC = ("2007-01-01", "2008-12-31")
MODEL_ORDER = ["gbm_cf", "gbm_cf_disc", "gbm_mc", "student_t_mc", "garch_mc", "merton_mc",
               "merton_thr_mc", "bootstrap_mc"]


def main(cfg: Config) -> dict:
    snap = snapshot_run(cfg, "compare")
    proc, tdir = cfg.data.processed_dir, PROJECT_ROOT / cfg.outputs["tables_dir"]
    paths = pd.read_parquet(proc / "empirical_stock_paths.parquet")
    units = pd.concat([pd.read_parquet(proc / f) for f in
                       ["model_pruin_units.parquet", "model_pruin_units_merton_thr_mc.parquet",
                        "model_pruin_units_bootstrap_mc.parquet"] if (proc / f).exists()],
                      ignore_index=True)
    stock_m, port_m = units[units["n"] == 1], units[units["n"] > 1]

    # ---- 1. model vs empirical ----------------------------------------------
    model_all = pd.concat([aggregate_stock_model(stock_m, paths), aggregate_portfolio_model(port_m)])
    emp = pd.read_csv(tdir / "empirical_pruin.csv")
    ratios = ratio_table(emp, model_all)
    ratios["model"] = pd.Categorical(ratios["model"], MODEL_ORDER, ordered=True)
    ratios = ratios.sort_values(["barrier_loss", "T", "n", "model"])
    ratios.to_csv(tdir / "compare_model_vs_empirical.csv", index=False)

    model_ex = pd.concat([aggregate_stock_model(stock_m, paths, exclude=GFC), aggregate_portfolio_model(port_m)])
    emp_ex = pd.read_csv(tdir / "empirical_pruin_ex_gfc.csv")
    ratios_ex = ratio_table(emp_ex, model_ex)
    ratios_ex.to_csv(tdir / "compare_model_vs_empirical_ex_gfc.csv", index=False)

    def grid(df, val, models):
        return df[df["model"].isin(models)].pivot_table(index=["barrier_loss", "T", "n"], columns="model",
                                                         values=val, observed=True)[models]

    show = ["gbm_cf_disc", "student_t_mc", "garch_mc", "merton_mc", "merton_thr_mc", "bootstrap_mc"]
    show = [m for m in show if m in set(ratios["model"])]
    ratio_grid = grid(ratios, "ratio", show)
    ratio_grid.to_csv(tdir / "compare_ratio_grid.csv")
    diff_grid = grid(ratios, "diff_pp", show)
    diff_grid.to_csv(tdir / "compare_diff_pp_grid.csv")
    ratio_grid_ex = grid(ratios_ex, "ratio", show)
    ratio_grid_ex.to_csv(tdir / "compare_ratio_grid_ex_gfc.csv")
    # error by horizon and barrier (averaged over sizes), GBM and best parametric
    err = ratios[ratios["model"].isin(show)].groupby(["model", "barrier_loss", "T"], observed=True)[
        "diff_pp"].mean().unstack("T")
    err.to_csv(tdir / "compare_error_by_barrier_horizon.csv")

    # ---- 2. risk measures and rankings -----------------------------------------
    R = log_returns(cfg)
    # risk measures use observed market prices only (no post-exit delisting extension)
    obs_path = proc / "adj_close_wide_observed.parquet"
    prices = pd.read_parquet(obs_path if obs_path.exists() else proc / "adj_close_wide.parquet")
    b = pd.read_parquet(proc / "benchmark_clean.parquet")
    br = np.log(b["adj_close"].where(~b["ffilled"])).diff()
    meas = risk_measures(R, prices, br, cfg.ruin.trading_days_per_year)
    meas.to_csv(tdir / "risk_measures_by_stock.csv")
    ru = ruin_by_stock(paths, min_starts=12)
    ru.to_csv(tdir / "empirical_ruin_by_stock_min12.csv", index=False)
    gbm_stock = stock_m[stock_m["model"] == "gbm_cf_disc"]
    extra = {}
    for bl in cfg.ruin.barrier_losses:
        s = gbm_stock[gbm_stock["barrier_loss"] == bl].set_index(["key", "T"])["p"]
        s.index.names = ["ticker", "T"]
        extra[f"GBM_P_ruin_{bl:.2f}"] = s
    sp = spearman_table(meas, ru)
    # model-implied P(ruin) at the same barrier
    rows = []
    for T, g in ru.groupby("T"):
        d = g.set_index("ticker")
        for bl in cfg.ruin.barrier_losses:
            h = f"hit_{bl:.2f}"
            m = extra[f"GBM_P_ruin_{bl:.2f}"].xs(T, level="T")
            x = d[[h]].join(m.rename("GBM"), how="inner").dropna()
            if x[h].nunique() > 1:
                from scipy import stats
                rho, pv = stats.spearmanr(x["GBM"], x[h])
                rows.append({"T": T, "barrier_loss": bl, "measure": "GBM_P(ruin)", "rho": rho,
                             "p_value": pv, "n_stocks": len(x)})
    sp = pd.concat([sp, pd.DataFrame(rows)], ignore_index=True)
    sp.to_csv(tdir / "spearman_measures_vs_ruin.csv", index=False)
    sp_grid = sp.pivot_table(index=["barrier_loss", "T"], columns="measure", values="rho")
    sp_grid = sp_grid[["SD", "Beta", "VaR95", "CVaR95", "MaxDD", "GBM_P(ruin)"]]
    sp_grid.to_csv(tdir / "spearman_grid.csv")
    corr_measures = meas.drop(columns=["n_returns", "beta_obs"]).corr(method="spearman")
    corr_measures.to_csv(tdir / "spearman_among_measures.csv")
    dis = pd.concat([disagreements(meas, ru, T, f"{bl:.2f}").assign(T=T, barrier_loss=bl)
                     for T in cfg.ruin.horizons_years for bl in cfg.ruin.barrier_losses])
    dis.to_csv(tdir / "ranking_disagreements.csv", index=False)

    # ---- 3. diagnostics -----------------------------------------------------------
    vr = variance_ratio_table(R)
    vr.to_csv(tdir / "diag_variance_ratios.csv", index=False)
    ac = monthly_avg_correlation(R)
    ac.to_csv(tdir / "diag_monthly_avg_correlation.csv")
    crisis = {k: float(ac[ac.index.to_series().between(*v)].mean()) for k, v in
              {"GFC 2008-01..2009-03": ("2008-01-01", "2009-03-31"),
               "Covid 2020-02..2020-04": ("2020-02-01", "2020-04-30"),
               "all months": ("1900-01-01", "2100-01-01")}.items()}

    # ---- 4. P(ruin) vs portfolio size ---------------------------------------------
    size_parts = [emp]
    ext = tdir / "empirical_pruin_extended_sizes.csv"
    if ext.exists():
        size_parts.append(pd.read_csv(ext))
    size_curve = pd.concat(size_parts).pivot_table(index=["barrier_loss", "T"], columns="n", values="p_ruin")
    size_curve.to_csv(tdir / "pruin_vs_portfolio_size.csv")

    elog = ExperimentLog(cfg)
    elog.section("Comparison: model / empirical P(ruin) ratio (1 = unbiased, < 1 = model underestimates)",
                 table=ratio_grid, floatfmt=".3f")
    elog.section("Comparison: model - empirical, percentage points", table=diff_grid, floatfmt=".2f")
    elog.section("Comparison excluding 2007-2008 start dates: model / empirical ratio", table=ratio_grid_ex,
                 floatfmt=".3f")
    elog.section("Spearman rank correlation of risk measures with empirical P(ruin) (stocks with >= 12 starts)",
                 table=sp_grid, floatfmt=".3f")
    elog.section("Spearman correlation among risk measures", table=corr_measures, floatfmt=".3f")
    elog.section("High-P(ruin) stocks (top 20%) ranked low-risk (bottom 40%) by each measure",
                 table=dis.set_index(["barrier_loss", "T", "measure"])[["n_high_ruin", "n_ranked_low_risk",
                                                                         "examples"]])
    elog.section("Diagnostic: variance ratios VR(q) (1 = i.i.d. daily returns)", table=vr.set_index("q_days"),
                 floatfmt=".3f")
    elog.section("Diagnostic: average pairwise daily-return correlation",
                 text="\n".join(f"- {k}: {v:.3f}" for k, v in crisis.items()))
    elog.section("Empirical P(ruin) vs portfolio size", table=size_curve, floatfmt=".4f")
    (snap / "compare_summary.json").write_text(json.dumps({"crisis_corr": crisis}, indent=2))
    return {"ratio_grid": ratio_grid, "ratio_grid_ex": ratio_grid_ex, "diff": diff_grid, "spearman": sp_grid,
            "dis": dis, "vr": vr, "corr": crisis, "size": size_curve, "err": err,
            "corr_measures": corr_measures}
