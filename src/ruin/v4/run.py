"""v4 driver. Usage: python -m ruin.v4.run <step> [<step> ...]

Steps (in dependency order; each writes outputs/tables/v4/*.csv and a section of
paper/experimental_log_v4.md):
  panel      point-in-time characteristics and execution data -> data/processed/v4_*.parquet
  ci         start-date block bootstrap / effective-N intervals for the headline grid
  vw         value-weighted single-stock P(ruin)
  variants   population variants (size buckets, survivors, filters, demerger robustness)
  defs       real (CPI-deflated) and relative (vs Nifty 50 TRI) ruin
  exits      exit rules vs index-at-start with execution, cash, costs and tax
  vr         variance ratios on investable series (daily and weekly)
  beta       Dimson and weekly beta vs per-stock P(ruin)
  blocklen   stationary-bootstrap block-length experiment (needs Phase 4 model_params)
  predict    multivariate out-of-sample classifier (needs Phase 7 indicator panel)
  sector     P(ruin) by Prowess industry
  forecast   out-of-sample forecast test of ruin models with trailing data only
"""
from __future__ import annotations

import logging
import sys

import numpy as np
import pandas as pd

from ..config import PROJECT_ROOT, load_config
from ..run_log import ExperimentLog, snapshot_run

log = logging.getLogger(__name__)


class V4Log(ExperimentLog):
    def __init__(self, cfg):
        cfg.outputs["experimental_log"] = "paper/experimental_log_v4.md"
        super().__init__(cfg)


def _ctx():
    cfg = load_config()
    proc = cfg.data.processed_dir
    tdir = PROJECT_ROOT / cfg.outputs["tables_dir"] / "v4"
    tdir.mkdir(parents=True, exist_ok=True)
    return cfg, proc, tdir


def _bench(proc):
    b = pd.read_parquet(proc / "benchmark_clean.parquet")
    return b["adj_close"]


def step_panel():
    from . import panel
    cfg, proc, _ = _ctx()
    prices = pd.read_parquet(proc / "adj_close_wide.parquet")
    elig = pd.read_parquet(proc / "eligibility.parquet")
    starts = sorted(elig["start_date"].unique())
    chars = panel.start_characteristics(cfg, prices.index, starts)
    chars.to_parquet(proc / "v4_chars.parquet", index=False)
    of, lk = panel.execution_data(cfg, prices.index, prices.columns)
    of.to_parquet(proc / "v4_open_frac.parquet")
    lk.to_parquet(proc / "v4_locked.parquet")
    mc = panel.wide(cfg, "market_cap_rs_million", prices.index, prices.columns) * 1e6
    mc.to_parquet(proc / "v4_mcap.parquet")
    e = elig[elig["eligible"]].merge(chars, on=["start_date", "ticker"], how="left")
    tab = pd.DataFrame({
        "eligible_paths_share": e["bucket"].value_counts(normalize=True),
        "avg_per_start": e.groupby("bucket").size() / e["start_date"].nunique(),
    })
    tab.loc["penny (close<10)"] = [e["penny"].mean(), e["penny"].sum() / e["start_date"].nunique()]
    tab.loc["SME platform"] = [e["sme"].mean(), e["sme"].sum() / e["start_date"].nunique()]
    tab.loc["no market cap"] = [e["bucket"].isna().mean() + (e["bucket"] == "nan").mean(), np.nan]
    locked_days = int(lk.to_numpy().sum())
    V4Log(cfg).section("v4 panel: composition of the eligible population at start dates",
                       text=(f"Size classes: point-in-time rank by NSE market cap among all NSE companies "
                             f"(Large 1-100, Mid 101-250, Small 251-500, Micro 501+). SME = gcd of trailing 63 "
                             f"daily traded quantities >= 100. Lower-circuit locked stock-days in sample: {locked_days}."),
                       table=tab, floatfmt=".3f")
    print(tab)


def step_ci():
    from .inference import summarise_v4
    cfg, proc, tdir = _ctx()
    sh = pd.read_parquet(proc / "empirical_per_start.parquet")
    s = summarise_v4(sh)
    s.to_csv(tdir / "empirical_pruin_ci.csv", index=False)
    V4Log(cfg).section("v4 headline P(ruin) with three intervals and crisis sensitivity",
                       text="NW = Newey-West lag 12T; MBB = circular block bootstrap (block min(12T, n/2)); "
                            "EFFN = effective-N t interval (n_eff = non-overlapping windows). ex_gfc drops 2007-08 "
                            "starts; post2010 uses starts from 2010; loyo = leave-one-start-year-out range.",
                       table=s.set_index(["barrier_loss", "T", "n"]).drop(columns=["first_start", "last_start"]))
    print(s.round(4).to_string())


def step_vw():
    from .variants import value_weighted_single
    cfg, proc, tdir = _ctx()
    paths = pd.read_parquet(proc / "empirical_stock_paths.parquet")
    chars = pd.read_parquet(proc / "v4_chars.parquet")
    s = value_weighted_single(paths, chars, cfg.ruin.barrier_losses)
    s.to_csv(tdir / "vw_single_stock.csv", index=False)
    V4Log(cfg).section("v4 value-weighted single stock P(ruin) (stock drawn with probability proportional to mcap)",
                       table=s.set_index(["barrier_loss", "T", "n"])[["p_ruin", "effn_lo", "effn_hi", "ex_gfc", "post2010"]])
    print(s[["barrier_loss", "T", "p_ruin", "effn_lo", "effn_hi"]].round(4).to_string())


def step_variants(which=None):
    from .variants import population_variants
    cfg, proc, tdir = _ctx()
    prices = pd.read_parquet(proc / "adj_close_wide.parquet")
    elig = pd.read_parquet(proc / "eligibility.parquet")
    chars = pd.read_parquet(proc / "v4_chars.parquet")
    exits = pd.read_csv(cfg.data.reference_dir / "prowess_exits.csv")
    uni = pd.read_csv(cfg.data.reference_dir / "prowess_universe.csv")
    n5 = pd.read_csv(cfg.data.reference_dir / "nifty500_20261129.csv")
    sym2t = dict(zip(uni["nse_symbol"], uni["ticker"]))
    n500 = {sym2t[s] for s in n5["Symbol"] if s in sym2t}
    fx = pd.read_csv(cfg.data.reference_dir / "prowess_return_fixes.csv")
    unadj = set(fx.loc[fx["rule"] == "flagged_unadjusted_set_ex_day_return_0", "ticker"])
    res = population_variants(cfg, prices, elig, chars, exits, n500, unadj, which=which)
    name = "population_variants.csv" if not which else f"population_variants_{'_'.join(which)}.csv"
    res.to_csv(tdir / name, index=False)
    grid = res.pivot_table(index=["barrier_loss", "T", "n"], columns="variant", values="p_ruin")
    V4Log(cfg).section("v4 P(ruin) by population variant (1,000 portfolio draws per start date)",
                       text=f"Nifty 500 (Nov-2026 list) members matched in Prowess: {len(n500)}; stocks with an "
                            f"unadjusted corporate action: {len(unadj)}. avg_pop = mean eligible stocks per start date: "
                            + ", ".join(f"{v}={a:.0f}" for v, a in res.groupby('variant')['avg_pop'].first().items()),
                       table=grid)
    print((grid * 100).round(2).to_string())


def step_defs():
    from .variants import daily_cpi, definition_variants
    cfg, proc, tdir = _ctx()
    prices = pd.read_parquet(proc / "adj_close_wide.parquet")
    elig = pd.read_parquet(proc / "eligibility.parquet")
    cpi = daily_cpi(cfg.data.reference_dir / "cpi_india_worldbank.csv", prices.index)
    res = definition_variants(cfg, prices, elig, cpi, _bench(proc))
    res.to_csv(tdir / "definition_variants.csv", index=False)
    grid = res.pivot_table(index=["barrier_loss", "T", "n"], columns="variant", values="p_ruin")
    V4Log(cfg).section("v4 real (CPI-deflated) and relative (vs Nifty 50 TRI) P(ruin)", table=grid)
    print((grid * 100).round(2).to_string())


def step_exits():
    from .exits import daily_cash_index, exit_study
    cfg, proc, tdir = _ctx()
    prices = pd.read_parquet(proc / "adj_close_wide.parquet")
    paths = pd.read_parquet(proc / "empirical_stock_paths.parquet")
    nifty = _bench(proc)
    cash = daily_cash_index(prices.index, cfg.data.reference_dir / "india_3m_interbank_fred.csv")
    of = pd.read_parquet(proc / "v4_open_frac.parquet")
    lk = pd.read_parquet(proc / "v4_locked.parquet")
    specs = {
        "v3_close_fill_nifty_nocost": dict(open_frac=None, locked=None, reinvest="nifty", cost=0.0, next_open=False),
        "nextopen_locks_nifty_cost": dict(open_frac=of, locked=lk, reinvest="nifty", cost=0.002),
        "nextopen_locks_cash_cost": dict(open_frac=of, locked=lk, reinvest="cash", cost=0.002),
        "nextopen_locks_nifty_cost_tax": dict(open_frac=of, locked=lk, reinvest="nifty", cost=0.002, tax=True),
    }
    out = []
    for name, kw in specs.items():
        agg, ps = exit_study(cfg, prices, paths, nifty, cash, **kw)
        out.append(agg.assign(variant=name))
        ps.to_parquet(proc / f"v4_exits_per_start_{name}.parquet", index=False)
        log.info("exit variant %s done", name)
    res = pd.concat(out, ignore_index=True)
    res.to_csv(tdir / "exit_rules_v4.csv", index=False)
    cols = ["variant", "T", "strategy", "trigger_rate", "mean", "median", "p10", "p90", "ce2", "ce5",
            "p_term_lt_half", "ruin90", "d_mean_vs_index", "d_mean_vs_index_se", "d_median_vs_index",
            "d_median_vs_index_se", "d_ce2_vs_hold", "share_delayed", "median_fill_vs_trigger"]
    V4Log(cfg).section("v4 exit rules vs buy-and-hold and buy-index-at-start (single stocks)",
                       text="Each start month weighted equally. d_* vs index: strategy minus Nifty 50 TRI bought at s, "
                            "Newey-West SE lag 12T. CE2/CE5 = CRRA certainty equivalents (W floored at 0.01).",
                       table=res[cols].set_index(["variant", "T", "strategy"]), floatfmt=".4f")
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print(res[cols].round(3).to_string(index=False))


def step_vr():
    from . import panel
    from .mechanism import vr_table
    from ..model_pipeline import log_returns
    cfg, proc, tdir = _ctx()
    prices = pd.read_parquet(proc / "adj_close_wide_observed.parquet")
    elig = pd.read_parquet(proc / "eligibility.parquet")
    mc = pd.read_parquet(proc / "v4_mcap.parquet")
    R = log_returns(cfg)
    e = elig[elig["eligible"]].assign(v=1.0).pivot_table(index="start_date", columns="ticker", values="v")
    e = e.reindex(columns=prices.columns).reindex(prices.index, method="ffill").fillna(0) > 0
    sr = prices.pct_change(fill_method=None).where(e)
    ew = (1 + sr.mean(axis=1).fillna(0)).cumprod()
    lv = {"nifty50_tri": _bench(proc).dropna(),
          "vw_eligible": panel.value_weighted_index(cfg, prices, elig, mc, "eligible"),
          "vw_top100": panel.value_weighted_index(cfg, prices, elig, mc, "top100"),
          "ew_eligible": ew}
    ever = R.columns[R.columns.isin(elig.loc[elig["eligible"], "ticker"].unique())]
    t = vr_table(lv, R[ever])
    t.to_csv(tdir / "variance_ratios_v4.csv", index=False)
    pd.DataFrame(lv).to_parquet(proc / "v4_indices.parquet")
    grid = t.pivot_table(index=["freq", "q"], columns="series", values="VR")
    zg = t.pivot_table(index=["freq", "q"], columns="series", values="z_star")
    V4Log(cfg).section("v4 variance ratios VR(q) on investable and non-investable series",
                       text="Lo-MacKinlay robust z* in the second table. Weekly = Wednesday-to-Wednesday log returns, q in weeks.",
                       table=grid, floatfmt=".3f")
    V4Log(cfg).section("v4 variance ratios: robust z*(q)", table=zg, floatfmt=".2f")
    print(grid.round(3).to_string()); print(zg.round(2).to_string())


def step_beta():
    from .mechanism import betas, spearman_rows
    from ..model_pipeline import log_returns
    cfg, proc, tdir = _ctx()
    R = log_returns(cfg)
    prices = pd.read_parquet(proc / "adj_close_wide_observed.parquet")
    bl = _bench(proc)
    b = pd.read_parquet(proc / "benchmark_clean.parquet")
    rm = np.log(b["adj_close"].where(~b["ffilled"])).diff()
    ru = pd.read_csv(PROJECT_ROOT / cfg.outputs["tables_dir"] / "empirical_ruin_by_stock_min12.csv")
    used = ru["ticker"].unique()
    bt = betas(R[used], rm, prices[used], bl)
    bt.to_csv(tdir / "betas_by_stock.csv")
    meas = pd.read_csv(PROJECT_ROOT / cfg.outputs["tables_dir"] / "risk_measures_by_stock.csv").set_index("ticker")
    meas = meas.join(bt, how="left")
    sp = spearman_rows(meas, ru, ["SD", "beta_ols", "beta_dimson", "beta_weekly", "VaR95", "CVaR95"])
    sp.to_csv(tdir / "spearman_beta_v4.csv", index=False)
    grid = sp.pivot_table(index=["barrier_loss", "T"], columns="measure", values="rho")
    desc = bt.describe().T[["count", "mean", "50%"]]
    V4Log(cfg).section("v4 thin-trading-robust beta: Spearman correlation with per-stock P(ruin)",
                       text="beta_ols = daily OLS (v3); beta_dimson = Dimson (lags -1,0,+1); beta_weekly = Wed-Wed weekly.\n\n"
                            + desc.to_markdown(floatfmt=".3f"), table=grid, floatfmt=".3f")
    print(desc); print(grid.round(3).to_string())


def step_blocklen():
    from .mechanism import block_length_experiment
    from ..model_pipeline import log_returns
    cfg, proc, tdir = _ctx()
    R = log_returns(cfg)
    params = pd.read_parquet(proc / "model_params.parquet")
    keys = params.loc[params["n"] == 1, "key"].to_numpy()
    rng = np.random.default_rng(cfg.seed)
    sub = set(rng.choice(keys, size=min(400, len(keys)), replace=False))
    res = block_length_experiment(cfg, R, params, sub)
    res.to_parquet(proc / "v4_blocklen_units.parquet", index=False)
    # aggregate: stocks with empirical start-date weights restricted to the subsample; empirical on the same subsample
    paths = pd.read_parquet(proc / "empirical_stock_paths.parquet")
    p = paths[paths["ticker"].isin(sub)]
    rows = []
    for (L, bl, T), g in res[res["n"] == 1].groupby(["L", "barrier_loss", "T"]):
        m = p[p["T"] == T][["start_date", "ticker", f"hit_{bl:.2f}"]].merge(
            g.rename(columns={"key": "ticker"})[["ticker", "p"]], on="ticker")
        per = m.groupby("start_date").agg(pm=("p", "mean"), pe=(f"hit_{bl:.2f}", "mean"))
        rows.append({"n": 1, "L": L, "barrier_loss": bl, "T": T, "p_model": per["pm"].mean(), "p_emp": per["pe"].mean()})
    emp = pd.read_csv(PROJECT_ROOT / cfg.outputs["tables_dir"] / "empirical_pruin.csv").set_index(["barrier_loss", "T", "n"])
    for (L, bl, T, n), g in res[res["n"] > 1].groupby(["L", "barrier_loss", "T", "n"]):
        rows.append({"n": n, "L": L, "barrier_loss": bl, "T": T, "p_model": g["p"].mean(),
                     "p_emp": emp.loc[(bl, T, n), "p_ruin"]})
    agg = pd.DataFrame(rows)
    agg["ratio"] = agg["p_model"] / agg["p_emp"].replace(0, np.nan)
    agg.to_csv(tdir / "block_length_experiment.csv", index=False)
    grid = agg.pivot_table(index=["barrier_loss", "T", "n"], columns="L", values="ratio")
    V4Log(cfg).section("v4 block-length experiment: bootstrap / empirical P(ruin) by mean block length L (days)",
                       text="L = 1 is an i.i.d. bootstrap of the unit's own daily returns (exact marginal distribution, "
                            "no serial dependence). Size 1: random 400 stocks, 2,000 paths each, empirical on the same "
                            "stocks and start dates. Sizes 3-10: the Phase 4 fitted portfolios, 5,000 paths each.",
                       table=grid, floatfmt=".3f")
    print(grid.round(3).to_string())


def _predict_panel(cfg, proc):
    panel = pd.read_parquet(proc / "oos_indicator_panel.parquet")
    chars = pd.read_parquet(proc / "v4_chars.parquet")
    elig = pd.read_parquet(proc / "eligibility.parquet")[["start_date", "ticker", "median_traded_value"]]
    d = panel.merge(chars[["start_date", "ticker", "mcap", "penny", "sme", "bucket"]], on=["start_date", "ticker"], how="left")
    d = d.merge(elig, on=["start_date", "ticker"], how="left")
    d["log_mcap"] = np.log(d["mcap"])
    d["log_tv"] = np.log(d["median_traded_value"].clip(lower=1))
    d["penny"] = d["penny"].astype(float)
    d["sme"] = d["sme"].fillna(False).astype(float)
    return d


def step_surv():
    """NSE surveillance (ASM/GSM/trade-for-trade) status at purchase: ruin by status, and whether the flags
    add to the real-time logit. Starts from 2014-01 (flags are collected from Jan 2013 circulars, so a
    spell begun before 2013 is missed in 2013)."""
    from . import predict as PR
    from ..data import external as X
    from ..empirical import newey_west_se
    cfg, proc, tdir = _ctx()
    d = _predict_panel(cfg, proc)
    d = d[d["start_date"] >= "2014-01-01"].copy()
    sv, _ = X.load("surveillance")
    sv = X.attach_ticker(sv)
    iv = X.surveillance_intervals(sv[sv["ticker"].notna()].assign(id=lambda x: x["ticker"]))
    fl = X.surveillance_at(iv, sorted(d["start_date"].unique())).rename(columns={"id": "ticker"})
    d = d.merge(fl, on=["start_date", "ticker"], how="left")
    for c in ("asm", "gsm", "t2t", "any_now", "any_12m"):
        d[c] = d[c].fillna(False).astype(bool)
    rows = []
    for T in (1, 3, 5):
        g = d[d["T"] == T]
        for flag in ("any_now", "any_12m", "asm", "gsm", "t2t"):
            for b in cfg.ruin.barrier_losses:
                h = f"hit_{b:.2f}"
                per = g.groupby(["start_date", flag])[h].mean().unstack()
                if True not in per.columns:
                    continue
                diff = (per[True] - per[False]).dropna()
                rows.append({"T": T, "flag": flag, "barrier_loss": b, "p_flagged": per[True].mean(),
                             "p_unflagged": per[False].mean(), "diff": diff.mean(), "diff_se": newey_west_se(diff.to_numpy(), 12 * T),
                             "share_flagged": g.groupby("start_date")[flag].mean().mean(),
                             "p_flagged_large_mid": g[g["bucket"].isin(["Large", "Mid"]) & g[flag]].groupby("start_date")[h].mean().mean()})
    desc = pd.DataFrame(rows)
    desc.to_csv(tdir / "surveillance_ruin.csv", index=False)
    # is the flag informative beyond volatility? flagged minus unflagged within trailing-SD quintiles at s
    d["sdq"] = d.groupby(["start_date", "T"])["SD"].transform(lambda x: pd.qcut(x.rank(method="first"), 5, labels=False))
    wq = []
    for T in (1, 3, 5):
        g = d[d["T"] == T]
        for b in cfg.ruin.barrier_losses:
            h = f"hit_{b:.2f}"
            per = g.groupby(["start_date", "sdq", "any_now"])[h].mean().unstack()
            if True not in per.columns:
                continue
            dd = (per[True] - per[False]).dropna().groupby("start_date").mean()
            wq.append({"T": T, "barrier_loss": b, "diff_within_sd_quintile": dd.mean(),
                       "se": newey_west_se(dd.to_numpy(), 12 * T),
                       "flagged_in_top_sd_quintile": g[g["any_now"]]["sdq"].eq(4).mean()})
    wq = pd.DataFrame(wq)
    wq.to_csv(tdir / "surveillance_within_sd.csv", index=False)
    for c in ("asm", "gsm", "t2t", "any_12m"):
        d[c] = d[c].astype(float)
    base = list(PR.FEATURES)
    out = []
    for name, feats in (("base", base), ("base+surveillance", base + ["asm", "gsm", "t2t", "any_12m"])):
        PR.FEATURES = feats
        r, _ = PR.oos_logit(d, cfg.ruin.barrier_losses, horizons=(1, 3), min_train_starts=24)
        out.append(r.assign(model=name))
    PR.FEATURES = base
    lg = pd.concat(out, ignore_index=True)
    lg.to_csv(tdir / "surveillance_logit.csv", index=False)
    piv = lg.pivot_table(index=["T", "barrier_loss"], columns="model", values="AUC_logit")
    piv["AUC_SD"] = lg[lg["model"] == "base"].set_index(["T", "barrier_loss"])["AUC_SD"]
    V4Log(cfg).section("v4 NSE surveillance status at purchase (starts from 2014)",
                       text="Single stocks; flags from browser-collected NSE circulars (ASM long/short term, GSM, "
                            "trade-for-trade). any_12m = under any measure within the 12 months before purchase. "
                            "P(ruin) averaged over start dates:\n\n"
                            + desc.set_index(["T", "flag", "barrier_loss"]).to_markdown(floatfmt=".3f")
                            + "\n\nFlagged minus unflagged within trailing-SD quintiles (any measure in force):\n\n"
                            + wq.to_markdown(index=False, floatfmt=".3f")
                            + "\n\nReal-time logit AUC with and without surveillance flags (24 training starts minimum):",
                       table=piv, floatfmt=".3f")
    print(desc.round(3).to_string()); print(wq.round(3).to_string()); print(piv.round(3).to_string())


def step_predict():
    from .predict import oos_logit
    cfg, proc, tdir = _ctx()
    panel = pd.read_parquet(proc / "oos_indicator_panel.parquet")
    chars = pd.read_parquet(proc / "v4_chars.parquet")
    elig = pd.read_parquet(proc / "eligibility.parquet")[["start_date", "ticker", "median_traded_value"]]
    d = panel.merge(chars[["start_date", "ticker", "mcap", "penny", "sme"]], on=["start_date", "ticker"], how="left")
    d = d.merge(elig, on=["start_date", "ticker"], how="left")
    d["log_mcap"] = np.log(d["mcap"])
    d["log_tv"] = np.log(d["median_traded_value"].clip(lower=1))
    d["penny"] = d["penny"].astype(float)
    d["sme"] = d["sme"].fillna(False).astype(float)
    # optional point-in-time features from the browser-collected data (ruin.data.external)
    from ..data import external as X
    from . import predict as PR
    starts = sorted(d["start_date"].unique())
    pl, _ = X.load("pledge")
    if len(pl):
        pa = X.pledge_at(X.attach_ticker(pl), starts).rename(columns={"id": "ticker"})
        d = d.merge(pa[["start_date", "ticker", "pledged_of_total"]], on=["start_date", "ticker"], how="left")
        d["pledged"] = d["pledged_of_total"].fillna(0.0)
        PR.FEATURES = PR.FEATURES + ["pledged"]
    res, coefs = PR.oos_logit(d, cfg.ruin.barrier_losses)
    res.to_csv(tdir / "oos_logit.csv", index=False)
    coefs.to_csv(tdir / "oos_logit_coefs_last.csv")
    V4Log(cfg).section("v4 out-of-sample multivariate logit vs volatility alone (AUC)",
                       text="Model at test date s fitted only on starts whose outcome window closed by s. "
                            "Standardised coefficients of the last fitted model:\n\n" + coefs.to_markdown(floatfmt=".3f"),
                       table=res.set_index(["T", "barrier_loss"]), floatfmt=".3f")
    print(res.round(3).to_string()); print(coefs.round(3))


def step_sector():
    cfg, proc, tdir = _ctx()
    paths = pd.read_parquet(proc / "empirical_stock_paths.parquet")
    uni = pd.read_csv(cfg.data.reference_dir / "prowess_universe.csv")[["ticker", "industry"]]
    d = paths[paths["T"].isin([5])].merge(uni, on="ticker", how="left")
    g = d.groupby("industry").agg(paths=("ticker", "size"), stocks=("ticker", "nunique"),
                                  p50=("hit_0.50", "mean"), p70=("hit_0.70", "mean"), p90=("hit_0.90", "mean"))
    g = g[g["stocks"] >= 15].sort_values("p70", ascending=False)
    g.to_csv(tdir / "pruin_by_industry_T5.csv")
    V4Log(cfg).section("v4 single-stock P(ruin) by Prowess industry, T = 5 years (industries with >= 15 stocks; pooled paths)",
                       table=pd.concat([g.head(10), g.tail(5)]), floatfmt=".3f")
    print(pd.concat([g.head(10), g.tail(5)]).round(3).to_string())


def step_buckets():
    """Model / empirical ratio by size class. Size 1: Phase 4 per-stock fits, aggregated over the
    bucket's paths with empirical weights. Sizes 3-10: bucket portfolios (mechanism.bucket_model_comparison)
    against the empirical bucket variants."""
    from .mechanism import bucket_model_comparison
    from ..model_pipeline import log_returns
    cfg, proc, tdir = _ctx()
    R = log_returns(cfg)
    elig = pd.read_parquet(proc / "eligibility.parquet")
    chars = pd.read_parquet(proc / "v4_chars.parquet")
    uf = proc / "v4_bucket_model_units.parquet"
    if uf.exists():
        units = pd.read_parquet(uf)
    else:
        units = bucket_model_comparison(cfg, R, elig, chars)
        units.to_parquet(uf, index=False)
    if not (proc / "model_pruin_units.parquet").exists():
        print("bucket units saved; model_pruin_units missing, rerun after the models step")
        return
    port = units.groupby(["bucket", "model", "barrier_loss", "T", "n"])["p"].mean().reset_index()
    # size 1 from Phase 4 fits
    paths = pd.read_parquet(proc / "empirical_stock_paths.parquet")
    paths = paths.merge(chars[["start_date", "ticker", "bucket"]], on=["start_date", "ticker"])
    mu = pd.read_parquet(proc / "model_pruin_units.parquet")
    mu = mu[(mu["n"] == 1) & mu["model"].isin(["gbm_cf_disc", "garch_mc"])]
    extra = [pd.read_parquet(proc / f) for f in ["model_pruin_units_bootstrap_mc.parquet"] if (proc / f).exists()]
    if extra:
        b = extra[0]
        mu = pd.concat([mu, b[b["n"] == 1].assign(model="boot_L63")])
    rows = []
    for bl in cfg.ruin.barrier_losses:
        h = f"hit_{bl:.2f}"
        for (bk, T), g in paths.groupby(["bucket", "T"]):
            m = g[["start_date", "ticker", h]].merge(
                mu[(mu["barrier_loss"] == bl) & (mu["T"] == T)][["key", "model", "p"]].rename(columns={"key": "ticker"}),
                on="ticker")
            for model, gm in m.groupby("model"):
                per = gm.groupby("start_date").agg(pm=("p", "mean"), pe=(h, "mean"))
                rows.append({"bucket": bk, "model": model, "barrier_loss": bl, "T": T, "n": 1,
                             "p_model": per["pm"].mean(), "p_emp": per["pe"].mean()})
    one = pd.DataFrame(rows)
    pv = pd.read_csv(tdir / "population_variants.csv")
    pv = pv[pv["variant"].str.startswith("bucket_")].assign(bucket=lambda d: d["variant"].str[7:])
    port = port.merge(pv[["bucket", "barrier_loss", "T", "n", "p_ruin"]].rename(columns={"p_ruin": "p_emp"}),
                      on=["bucket", "barrier_loss", "T", "n"]).rename(columns={"p": "p_model"})
    allr = pd.concat([one, port], ignore_index=True)
    allr["ratio"] = allr["p_model"] / allr["p_emp"].where(allr["p_emp"] >= 0.005)
    allr.to_csv(tdir / "model_vs_empirical_by_bucket.csv", index=False)
    grid = allr[allr["barrier_loss"] == 0.5].pivot_table(index=["T", "n", "bucket"], columns="model", values="ratio")
    emp = allr[allr["barrier_loss"] == 0.5].pivot_table(index=["T", "n"], columns="bucket", values="p_emp")
    V4Log(cfg).section("v4 model / empirical P(ruin) by point-in-time size class, 50% barrier",
                       text="Size 1: Phase 4 per-stock fits aggregated over the class's paths. Sizes 3-10: 60 portfolios "
                            "per class and size drawn from the class's eligible pool, >= 3 years common history; 2,000 "
                            "paths per model. boot_L1 = i.i.d. bootstrap; boot_L63 = stationary block bootstrap. "
                            "Empirical (%) by class:\n\n" + (emp * 100).to_markdown(floatfmt=".2f"),
                       table=grid, floatfmt=".3f")
    print((emp * 100).round(2).to_string()); print(grid.round(3).to_string())


def step_forecast():
    """Out-of-sample forecast test: trailing-3-year forecasters vs realised ruin (forecast.py)."""
    from . import forecast as F
    cfg, proc, tdir = _ctx()
    uf = proc / "v4_forecast_units.parquet"
    if uf.exists():
        u = pd.read_parquet(uf)
    else:
        prices = pd.read_parquet(proc / "adj_close_wide.parquet")
        elig = pd.read_parquet(proc / "eligibility.parquet")
        u = F.run(cfg, prices, elig, horizons=(1, 3), sizes=(1, 3, 10), n_ports=200, n_paths=500)
        u.to_parquet(uf, index=False)
    bls = cfg.ruin.barrier_losses
    chars = pd.read_parquet(proc / "v4_chars.parquet")[["start_date", "ticker", "bucket"]]
    one = u[u["n"] == 1].merge(chars.rename(columns={"ticker": "unit"}), on=["start_date", "unit"], how="left")
    res = F.evaluate(u, bls)
    res_ex = F.evaluate(u[u["start_date"].dt.year != 2008], bls).assign(sample="ex2008")
    res_b = F.evaluate(one.dropna(subset=["bucket"]), bls, group_cols=("bucket", "T"))
    res.assign(sample="all").pipe(lambda d: pd.concat([d, res_ex])).to_csv(tdir / "oos_forecast_calibration.csv", index=False)
    res_b.to_csv(tdir / "oos_forecast_calibration_by_bucket.csv", index=False)
    curves = []
    for (n, T), g in u.groupby(["n", "T"]):
        for b in bls:
            for m in F.METHODS:
                curves.append(F.calibration_curve(g, b, m).assign(n=n, T=T, barrier_loss=b, method=m))
    pd.concat(curves).to_csv(tdir / "oos_forecast_curves.csv", index=False)
    ps = u.groupby(["n", "T", "start_date"])[[c for c in u.columns if c.startswith(("hit_",) + tuple(m + "_" for m in F.METHODS))]].mean()
    ps.reset_index().to_csv(tdir / "oos_forecast_per_start.csv", index=False)
    grid = res.pivot_table(index=["n", "T", "barrier_loss"], columns="method", values="ratio")[F.METHODS]
    bss = res.pivot_table(index=["n", "T", "barrier_loss"], columns="method", values="bss_vs_gbm0")[F.METHODS]
    gb = res_b[res_b["barrier_loss"] == 0.5].pivot_table(index=["T", "bucket"], columns="method", values="ratio")[F.METHODS]
    V4Log(cfg).section("v4 out-of-sample forecasts: mean forecast / realised P(ruin), trailing 3-year inputs only",
                       text="Monthly starts with 3 years of history (first 2008-08). Units: eligible single stocks with "
                            ">= 504 trailing returns; 200 random portfolios of 3 and 10 such stocks per start. "
                            "Bootstraps demeaned (zero drift), 500 paths per unit. Brier skill vs zero-drift GBM:\n\n"
                            + bss.to_markdown(floatfmt=".3f") + "\n\nSingle stocks by size class, 50% barrier:\n\n"
                            + gb.to_markdown(floatfmt=".3f"),
                       table=grid, floatfmt=".3f")
    print(grid.round(3).to_string()); print(bss.round(3).to_string()); print(gb.round(3).to_string())


def step_forecast_ar():
    """Out-of-sample AR(1)/AR(5)-GARCH forecasts from trailing three years (forecast_ar.py)."""
    from . import forecast as F
    from . import forecast_ar as FA
    cfg, proc, tdir = _ctx()
    uf = proc / "v4_forecast_ar_units.parquet"
    if uf.exists():
        u = pd.read_parquet(uf)
    else:
        prices = pd.read_parquet(proc / "adj_close_wide.parquet")
        elig = pd.read_parquet(proc / "eligibility.parquet")
        u = FA.run(cfg, prices, elig, n_single=100, n_ports=100, n_paths=400, every=2)
        u.to_parquet(uf, index=False)
    bls = cfg.ruin.barrier_losses
    ar_cols = [c for c in u.columns if c.startswith(("AR1G_", "AR5G_"))]
    n_fail = u[ar_cols].isna().any(axis=1).groupby(u["n"]).mean()
    v = u.dropna(subset=ar_cols)
    res = F.evaluate(v, bls, methods=FA.METHODS_AR)
    res.to_csv(tdir / "oos_forecast_ar.csv", index=False)
    per = v.groupby(["n", "T", "start_date"])[[c for c in v.columns if c.startswith(("hit_", "GBM0_", "AR1G_", "AR5G_"))]].mean()
    per.reset_index().to_csv(tdir / "oos_forecast_ar_per_start.csv", index=False)
    phi = v.groupby("n")[["phi1", "phi5"]].median()
    grid = res.pivot_table(index=["n", "T", "barrier_loss"], columns="method", values="ratio")[FA.METHODS_AR]
    tim = res.pivot_table(index=["n", "T", "barrier_loss"], columns="method", values="timing_corr")[FA.METHODS_AR]
    aucs = res.pivot_table(index=["n", "T", "barrier_loss"], columns="method", values="auc_within")[FA.METHODS_AR]
    V4Log(cfg).section("v4 out-of-sample AR-GARCH forecasts: mean forecast / realised P(ruin)",
                       text=f"Every second monthly start from 2008-08; 100 single stocks and 100 portfolios of 3 and 10 "
                            f"per start; trailing 3 years; zero mean; 400 paths. Units dropped because a fit failed or was "
                            f"non-stationary, by n: {n_fail.round(3).to_dict()}. Median AR coefficient sums:\n\n"
                            + phi.to_markdown(floatfmt=".3f") + "\n\nTiming correlation:\n\n" + tim.to_markdown(floatfmt=".2f")
                            + "\n\nWithin-date AUC:\n\n" + aucs.to_markdown(floatfmt=".3f"),
                       table=grid, floatfmt=".3f")
    print(grid.round(3).to_string()); print(tim.round(2).to_string()); print(n_fail)


def step_indexpit():
    """Population variants on rebuilt point-in-time Nifty 50 / Nifty 500 membership (browser-collected
    index changes); results are merged into population_variants.csv."""
    from .variants import population_variants
    from ..data.external import pit_membership
    cfg, proc, tdir = _ctx()
    prices = pd.read_parquet(proc / "adj_close_wide.parquet")
    elig = pd.read_parquet(proc / "eligibility.parquet")
    chars = pd.read_parquet(proc / "v4_chars.parquet")
    pit, diag, match = pit_membership(elig["start_date"].unique(), chars)
    pit.to_parquet(proc / "v4_index_pit.parquet", index=False)
    diag.to_csv(tdir / "index_pit_diagnostics.csv", index=False)
    exits = pd.read_csv(cfg.data.reference_dir / "prowess_exits.csv")
    uni = pd.read_csv(cfg.data.reference_dir / "prowess_universe.csv")
    n50 = pd.read_csv(cfg.data.processed_dir.parent / "external" / "index_constituents_nifty50_20261201.csv")
    sym2t = dict(zip(uni["nse_symbol"], uni["ticker"]))
    n50_today = {sym2t[s] for s in n50["symbol"] if s in sym2t}
    e2 = elig.merge(pit, on=["start_date", "ticker"], how="left")
    pit = pit.assign(nifty50_today=False)
    extra = pd.DataFrame({"start_date": elig["start_date"], "ticker": elig["ticker"],
                          "nifty50_today": elig["ticker"].isin(n50_today)})
    pit = pit.drop(columns="nifty50_today").merge(extra, on=["start_date", "ticker"], how="outer")
    names = ["nifty500_pit", "nifty500_pit_trim", "nifty50_pit", "nifty50_pit_trim", "nifty50_today"]
    res = population_variants(cfg, prices, elig, chars, exits, set(), set(), which=names, pit=pit)
    f = tdir / "population_variants.csv"
    pv = pd.read_csv(f)
    pv = pd.concat([pv[~pv["variant"].isin(names)], res], ignore_index=True)
    pv.to_csv(f, index=False)
    # overlap of rebuilt membership with the market-cap proxy, eligible stocks only
    m = e2[e2["eligible"]].merge(chars[["start_date", "ticker", "top500", "mcap_rank"]], on=["start_date", "ticker"], how="left")
    m["nifty500_pit"] = m["nifty500_pit"].fillna(False)
    ov = m.groupby("start_date").apply(lambda g: pd.Series({
        "pit": g["nifty500_pit"].sum(), "proxy": g["top500"].fillna(False).sum(),
        "both": (g["nifty500_pit"] & g["top500"].fillna(False)).sum()}))
    ov["jaccard"] = ov["both"] / (ov["pit"] + ov["proxy"] - ov["both"])
    ov.to_csv(tdir / "index_pit_overlap.csv")
    grid = pv[pv["variant"].isin(["base", "top500_pit", "nifty500_today"] + names)].pivot_table(
        index=["barrier_loss", "T", "n"], columns="variant", values="p_ruin")
    dsum = diag.groupby("index")[["rebuilt", "matched_tickers", "trimmed"]].describe().T
    V4Log(cfg).section("v4 point-in-time index membership (rebuilt from published Nifty changes)",
                       text="Share of published changes matched to a Prowess ticker, by year:\n\n"
                            + match.to_frame("matched").T.to_markdown(floatfmt=".2f")
                            + "\n\nRebuilt set sizes over start dates:\n\n" + dsum.to_markdown(floatfmt=".0f")
                            + f"\n\nEligible stocks: mean Jaccard overlap of rebuilt Nifty 500 with the market-cap top-500 proxy "
                            f"{ov['jaccard'].mean():.2f} (min {ov['jaccard'].min():.2f}); mean members {ov['pit'].mean():.0f} vs proxy {ov['proxy'].mean():.0f}.",
                       table=grid, floatfmt=".3f")
    print(match.round(2).to_dict()); print(ov.describe().round(2)); print((grid * 100).round(2).to_string())


def step_exits_cash():
    """Rerun only the cash-reinvestment exit variant (after the T-bill series replaced the pre-2011 proxy)."""
    from .exits import daily_cash_index, exit_study
    cfg, proc, tdir = _ctx()
    prices = pd.read_parquet(proc / "adj_close_wide.parquet")
    paths = pd.read_parquet(proc / "empirical_stock_paths.parquet")
    cash = daily_cash_index(prices.index, cfg.data.reference_dir / "india_3m_interbank_fred.csv")
    of = pd.read_parquet(proc / "v4_open_frac.parquet")
    lk = pd.read_parquet(proc / "v4_locked.parquet")
    name = "nextopen_locks_cash_cost"
    agg, ps = exit_study(cfg, prices, paths, _bench(proc), cash, open_frac=of, locked=lk, reinvest="cash", cost=0.002)
    ps.to_parquet(proc / f"v4_exits_per_start_{name}.parquet", index=False)
    f = tdir / "exit_rules_v4.csv"
    old = pd.read_csv(f)
    prev = old[old["variant"] == name].set_index(["T", "strategy"])["median"]
    res = pd.concat([old[old["variant"] != name], agg.assign(variant=name)], ignore_index=True)
    res.to_csv(f, index=False)
    new = agg.set_index(["T", "strategy"])["median"]
    cmp = pd.DataFrame({"median_constant_proxy": prev, "median_tbill": new})
    V4Log(cfg).section("v4 exit rules, cash reinvestment rerun with RBI 91-day T-bill yields before Nov 2011",
                       text="Pre-Nov-2011 cash rate now the monthly mean 91-day T-bill cut-off yield (RBI auction "
                            "releases, browser-collected) instead of a constant 2011-26 mean.", table=cmp, floatfmt=".4f")
    print(cmp.round(4).to_string())


def step_zerodrift():
    """Zero-drift model comparison incl. AR(1)/AR(5)-GARCH (zerodrift.py), same units as the block-length step."""
    from . import zerodrift as ZD
    from ..model_pipeline import log_returns
    cfg, proc, tdir = _ctx()
    uf = proc / "v4_zerodrift_units.parquet"
    params = pd.read_parquet(proc / "model_params.parquet")
    keys = params.loc[params["n"] == 1, "key"].to_numpy()
    rng = np.random.default_rng(cfg.seed)
    sub = set(rng.choice(keys, size=min(400, len(keys)), replace=False))
    if uf.exists():
        res = pd.read_parquet(uf)
        extra = pd.read_parquet(proc / "v4_zerodrift_extra.parquet")
    else:
        R = log_returns(cfg)
        res, extra = ZD.run(cfg, R, params, sub)
        res.to_parquet(uf, index=False)
        extra.to_parquet(proc / "v4_zerodrift_extra.parquet", index=False)
    # drift-matched references on the same units
    mu = pd.read_parquet(proc / "model_pruin_units.parquet")
    mu = mu[mu["model"].isin(["gbm_cf_disc", "garch_mc"])][["n", "key", "model", "barrier_loss", "T", "p"]]
    mu = mu[(mu["n"] > 1) | mu["key"].isin(sub)]
    bl = pd.read_parquet(proc / "v4_blocklen_units.parquet")
    bl = bl[bl["L"].isin([1, 63])].assign(model=lambda d: "boot" + d["L"].astype(str) + "_drift")[mu.columns]
    allm = pd.concat([res, mu.replace({"gbm_cf_disc": "gbm_drift", "garch_mc": "garch_drift"}), bl], ignore_index=True)
    paths = pd.read_parquet(proc / "empirical_stock_paths.parquet")
    p = paths[paths["ticker"].isin(sub)]
    emp = pd.read_csv(PROJECT_ROOT / cfg.outputs["tables_dir"] / "empirical_pruin.csv").set_index(["barrier_loss", "T", "n"])
    rows = []
    for (m, b, T), g in allm[allm["n"] == 1].groupby(["model", "barrier_loss", "T"]):
        x = p[p["T"] == T][["start_date", "ticker", f"hit_{b:.2f}"]].merge(g.rename(columns={"key": "ticker"})[["ticker", "p"]], on="ticker")
        per = x.groupby("start_date").agg(pm=("p", "mean"), pe=(f"hit_{b:.2f}", "mean"))
        rows.append({"n": 1, "model": m, "barrier_loss": b, "T": T, "p_model": per["pm"].mean(), "p_emp": per["pe"].mean()})
    for (m, b, T, n), g in allm[allm["n"] > 1].groupby(["model", "barrier_loss", "T", "n"]):
        rows.append({"n": n, "model": m, "barrier_loss": b, "T": T, "p_model": g["p"].mean(), "p_emp": emp.loc[(b, T, n), "p_ruin"]})
    agg = pd.DataFrame(rows)
    agg["ratio"] = agg["p_model"] / agg["p_emp"].where(agg["p_emp"] >= 0.005)
    agg.to_csv(tdir / "zero_drift_comparison.csv", index=False)
    phi = extra.groupby("n")[["argarch0_phi_sum", "ar5garch0_phi_sum", "vr21"]].median()
    phi.to_csv(tdir / "zero_drift_ar_coefs.csv")
    order = ["gbm_drift", "gbm0", "garch_drift", "garch0", "argarch0", "ar5garch0", "boot1_drift", "boot1_0",
             "boot63_drift", "boot63_0", "gbm0_q21"]
    grid = agg[agg["barrier_loss"] == 0.5].pivot_table(index=["T", "n"], columns="model", values="ratio")[order]
    V4Log(cfg).section("v4 zero-drift model comparison and AR-GARCH: model / empirical P(ruin), 50% barrier",
                       text="Same units as the block-length step (400 stocks; the 300 fitted portfolios). _drift = drift "
                            "matched to the unit's sample mean (Phase 4 / block-length runs); 0 = zero drift. Medians of the "
                            "AR coefficient sum and VR(21) by n:\n\n" + phi.to_markdown(floatfmt=".3f"),
                       table=grid, floatfmt=".3f")
    print(phi.round(3).to_string()); print(grid.round(3).to_string())


STEPS = {"panel": step_panel, "ci": step_ci, "vw": step_vw, "variants": step_variants, "defs": step_defs,
         "exits": step_exits, "vr": step_vr, "beta": step_beta, "blocklen": step_blocklen,
         "predict": step_predict, "sector": step_sector,
         "buckets": step_buckets, "forecast": step_forecast, "indexpit": step_indexpit, "surv": step_surv, "exits_cash": step_exits_cash, "zerodrift": step_zerodrift, "forecast_ar": step_forecast_ar}

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    cfg = load_config()
    snapshot_run(cfg, "v4_" + "_".join(sys.argv[1:]))
    for s in sys.argv[1:]:
        STEPS[s]()
