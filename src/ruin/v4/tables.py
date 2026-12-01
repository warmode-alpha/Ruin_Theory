"""v4 publication tables (CSV + LaTeX) from outputs/tables/v4/*.csv. Nothing typed by hand.

Run: python -m ruin.v4.tables
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..config import PROJECT_ROOT, load_config
from ..tables import write

P = lambda x, d=1: "--" if pd.isna(x) else f"{x * 100:.{d}f}"          # noqa: E731
R = lambda x, d=2: "--" if pd.isna(x) or not np.isfinite(x) else f"{x:.{d}f}"   # noqa: E731
LOSS = {0.5: "50%", 0.7: "70%", 0.9: "90%"}


def _t(cfg):
    return PROJECT_ROOT / cfg.outputs["tables_dir"] / "v4"


def tab_headline(cfg):
    d = pd.read_csv(_t(cfg) / "empirical_pruin_ci.csv")
    rows = {}
    for _, r in d[d["n"].isin([1, 10])].iterrows():
        rows[(LOSS[r.barrier_loss], f"{int(r['T'])}y", int(r['n']))] = {
            "P(ruin)": P(r.p_ruin), "95% CI (block bootstrap)": f"{P(r.mbb_lo)}--{P(r.mbb_hi)}",
            "Indep. windows": f"{r.n_eff:.1f}", "Start-year range": f"{P(r.cohort_min)}--{P(r.cohort_max)}",
            "Ex 2007--08": P(r.ex_gfc), "Starts 2010+": P(r.post2010)}
    df = pd.DataFrame(rows).T
    df.index.names = ["Loss", "Horizon", "n"]
    return write(df, cfg, "v4_tab_headline", "Empirical first-passage probability of ruin (\\%) with uncertainty and "
                 "sub-period sensitivity.", "tab:headline",
                 "Mean over monthly start dates of the share of paths touching the barrier. n = stocks per equal-weight "
                 "buy-and-hold portfolio. CI: circular moving-block bootstrap of the start-date series (block = min(12T, "
                 "half the sample)). Indep. windows: number of non-overlapping T-year windows the start dates span. "
                 "Start-year range: lowest and highest average over the start dates of one calendar year. Ex 2007--08: "
                 "start dates in 2007--2008 removed. Starts 2010+: start dates from January 2010.")


def tab_size(cfg):
    pv = pd.read_csv(_t(cfg) / "population_variants.csv")
    vw = pd.read_csv(_t(cfg) / "vw_single_stock.csv").assign(variant="value_weighted", n=1)
    allv = pd.concat([pv, vw], ignore_index=True)
    cols = [("base", "All eligible"), ("value_weighted", "Value-wtd"), ("bucket_Large", "Large"),
            ("bucket_Mid", "Mid"), ("bucket_Small", "Small"), ("bucket_Micro", "Micro")]
    rows = {}
    for (b, T, n), g in allv.groupby(["barrier_loss", "T", "n"]):
        if n not in (1, 10) or T not in (1, 3, 10):
            continue
        g = g.set_index("variant")["p_ruin"]
        rows[(LOSS[b], f"{T}y", n)] = {lab: P(g.get(v)) for v, lab in cols if not (v == "value_weighted" and n != 1)}
    df = pd.DataFrame(rows).T.fillna("")
    df.index.names = ["Loss", "Horizon", "n"]
    pop = pv.groupby("variant")["avg_pop"].first()
    note = ("Point-in-time size classes by NSE market-cap rank among all NSE companies at the start date: Large 1--100, "
            "Mid 101--250, Small 251--500, Micro 501+. Portfolios are drawn within the class. Value-wtd: one stock "
            "drawn with probability proportional to its market cap. Average eligible stocks per start date: "
            + ", ".join(f"{lab} {pop.get(v, np.nan):.0f}" for v, lab in cols if v in pop.index) + "."
            + " Portfolio (n = 10) columns use 1,000 draws per start date with common seeds, so the first column can differ by 0.1 point from Table~\\ref{tab:headline} (2,000 draws).")
    return write(df, cfg, "v4_tab_size", "Probability of ruin (\\%) by point-in-time size class.", "tab:size", note)


def tab_survivor(cfg):
    pv = pd.read_csv(_t(cfg) / "population_variants.csv")
    cols = [("base", "PIT universe"), ("survivors", "Survivors"), ("top500_pit", "PIT top 500"),
            ("nifty500_pit", "PIT Nifty 500"), ("nifty500_today", "2026 Nifty 500"), ("nifty50_pit", "PIT Nifty 50"),
            ("nifty50_today", "2026 Nifty 50")]
    rows = {}
    for (b, T, n), g in pv.groupby(["barrier_loss", "T", "n"]):
        if n not in (1, 10) or T not in (1, 5, 10):
            continue
        g = g.set_index("variant")["p_ruin"]
        rows[(LOSS[b], f"{T}y", n)] = {lab: P(g.get(v)) for v, lab in cols}
    df = pd.DataFrame(rows).T
    df.index.names = ["Loss", "Horizon", "n"]
    pop = pv.groupby("variant")["avg_pop"].first()
    return write(df, cfg, "v4_tab_survivor", "Decomposing survivorship bias within the Prowess sample: P(ruin) (\\%).",
                 "tab:survivor",
                 "Same prices, estimator and seeds in every column; only the population of eligible stocks differs. "
                 "Survivors: stocks that later exit are removed. PIT top 500: top 500 by market cap at the start date. "
                 "PIT Nifty 500 / Nifty 50: members of the index at the start date, rebuilt backwards from the December "
                 "2026 lists by undoing every change published in NSE Indices press releases since 2005. 2026 Nifty "
                 "500 / Nifty 50: members of today's lists, the hindsight sample a study built from current constituents "
                 "would use. Average eligible stocks per start date: "
                 + ", ".join(f"{lab} {pop.get(v, np.nan):.0f}" for v, lab in cols if v in pop.index)
                 + ". Portfolio (n = 10) rows use 1,000 draws per start date with common seeds, so the first column can "
                 "differ by 0.1 point from Table~\\ref{tab:headline} (2,000 draws).")


def tab_surveillance(cfg):
    d = pd.read_csv(_t(cfg) / "surveillance_ruin.csv")
    w = pd.read_csv(_t(cfg) / "surveillance_within_sd.csv").set_index(["T", "barrier_loss"])
    lg = pd.read_csv(_t(cfg) / "surveillance_logit.csv").pivot_table(index=["T", "barrier_loss"], columns="model",
                                                                     values="AUC_logit")
    rows = {}
    for (T, b), g in d.groupby(["T", "barrier_loss"]):
        g = g.set_index("flag")
        a, m = g.loc["any_now"], g.loc["any_12m"]
        r = {"Flagged": P(a.p_flagged), "Not": P(a.p_unflagged),
             "Diff (SE)": f"{P(a['diff'])} ({P(a.diff_se)})",
             "Within-SD diff (SE)": f"{P(w.loc[(T, b), 'diff_within_sd_quintile'])} ({P(w.loc[(T, b), 'se'])})",
             "Flagged 12m": P(m.p_flagged), "Not 12m": P(m.p_unflagged)}
        if (T, b) in lg.index:
            r["AUC"] = R(lg.loc[(T, b), "base"])
            r["AUC+flags"] = R(lg.loc[(T, b), "base+surveillance"])
        rows[(f"{int(T)}y", LOSS[b])] = r
    df = pd.DataFrame(rows).T.fillna("")
    df.index.names = ["Horizon", "Loss"]
    sh = d[(d["flag"] == "any_now")].groupby("T")["share_flagged"].first()
    sh12 = d[(d["flag"] == "any_12m")].groupby("T")["share_flagged"].first()
    note = ("Single stocks bought at monthly start dates from January 2014. Flags from NSE surveillance circulars "
            "(long- and short-term Additional Surveillance Measure, Graded Surveillance Measure, trade-for-trade "
            "segment), rebuilt from 48,000 entry and exit records. Flagged: under any measure on the purchase date "
            f"({sh.iloc[0] * 100:.1f}\\% of eligible stocks); 12m: under any measure at some time in the year "
            f"before purchase ({sh12.iloc[0] * 100:.1f}\\%). Probabilities in \\% averaged over start dates; SE: "
            "Newey--West, lag 12T. Within-SD diff: flagged minus unflagged within quintiles of trailing volatility "
            "at the same start date. AUC: real-time penalised logit of Table~\\ref{tab:predict} re-estimated on starts "
            "from 2014, without and with the four flags.")
    return write(df, cfg, "v4_tab_surveillance", "Exchange surveillance status at purchase and subsequent ruin.",
                 "tab:surveillance", note)


def tab_bucket_models(cfg):
    d = pd.read_csv(_t(cfg) / "model_vs_empirical_by_bucket.csv")
    d = d[(d["barrier_loss"] == 0.5) & d["T"].isin([1, 3, 10]) & d["n"].isin([1, 10])]
    names = {"gbm_cf_disc": "GBM", "garch_mc": "GARCH", "boot_L1": "i.i.d. boot.", "boot_L63": "Block boot."}
    rows = {}
    for (T, n, bk), g in d.groupby(["T", "n", "bucket"]):
        g = g.set_index("model")
        r = {"Empirical (%)": P(g["p_emp"].iloc[0])}
        for m, lab in names.items():
            r[lab] = R(g["ratio"].get(m, np.nan))
        rows[(f"{T}y", n, bk)] = r
    df = pd.DataFrame(rows).T
    order = {"Large": 0, "Mid": 1, "Small": 2, "Micro": 3}
    df = df.loc[sorted(df.index, key=lambda k: (int(k[0][:-1]), k[1], order.get(k[2], 9)))]
    df.index.names = ["Horizon", "n", "Size class"]
    return write(df, cfg, "v4_tab_bucket_models", "Model-implied divided by empirical probability of a 50\\% loss, by "
                 "size class.", "tab:bucketmodels",
                 "1 = unbiased; $<$1 = model understates. n = 1: per-stock fits aggregated over the class's paths "
                 "with empirical weights (block bootstrap: mean block 63 days). n = 10: 60 portfolios per class drawn from "
                 "the class's eligible pool with at least three years of common history, 2,000 simulated paths per model. "
                 "i.i.d. boot.: bootstrap of the unit's own daily returns with block length 1 (exact daily distribution, "
                 "no serial dependence). All models share the sample mean log return.")


def tab_blocklen(cfg):
    d = pd.read_csv(_t(cfg) / "block_length_experiment.csv")
    d = d[(d["barrier_loss"].isin([0.5, 0.7])) & d["T"].isin([1, 3, 10])]
    g = d.pivot_table(index=["barrier_loss", "T", "n"], columns="L", values="ratio")
    g = g[[c for c in g.columns]]
    keep = [(b, T, n) for b, T, n in g.index if not (b == 0.7 and n == 10)]
    g = g.loc[keep]
    df = g.map(R)
    df.columns = [f"L={c}" for c in df.columns]
    df.index = pd.MultiIndex.from_tuples([(LOSS[b], f"{T}y", n) for b, T, n in df.index], names=["Loss", "Horizon", "n"])
    return write(df, cfg, "v4_tab_blocklen", "Bootstrap-implied divided by empirical P(ruin) as serial dependence is "
                 "restored: stationary bootstrap with mean block length L days.", "tab:blocklen",
                 "L = 1 resamples single days: the exact empirical distribution of daily returns (tails, skew, jumps) with "
                 "no dependence across days. Larger L keeps the observed sequence of returns within blocks. n = 1: 400 "
                 "randomly chosen stocks (2,000 paths each), empirical probability computed on the same stocks and start "
                 "dates. n = 3--10: the fitted portfolios of Table~\\ref{tab:ratios} (5,000 paths each). Cells with empirical P $<$ 0.5\\% omitted.")


def tab_vr(cfg):
    d = pd.read_csv(_t(cfg) / "variance_ratios_v4.csv")
    lab = {"nifty50_tri": "Nifty 50 TRI", "vw_top100": "VW top 100", "vw_eligible": "VW eligible",
           "ew_eligible": "EW eligible", "median_stock": "Median stock"}
    rows = {}
    for (f, q), g in d.groupby(["freq", "q"]):
        g = g.set_index("series")
        name = f"{q} {'days' if f == 'daily' else 'weeks'}"
        rows[(f, name)] = {lab[s]: (R(g.loc[s, "VR"]) + ("" if pd.isna(g.loc[s, "z_star"]) else f" ({g.loc[s, 'z_star']:.1f})"))
                           if s in g.index else "" for s in lab}
    df = pd.DataFrame(rows).T
    df = df.loc[sorted(df.index, key=lambda k: (k[0] != "daily", int(k[1].split()[0])))]
    df.index.names = ["Returns", "q"]
    return write(df, cfg, "v4_tab_vr", "Variance ratios VR(q) of investable and non-investable series "
                 "(Lo--MacKinlay robust $z^*$ in parentheses).", "tab:vr",
                 "VR(q) = Var(q-period log return)/(q Var(one-period)); 1 under serially independent returns. "
                 "VW: value-weighted by previous-day market cap; EW: equal-weight, rebalanced daily; eligible = "
                 "liquidity-eligible universe at the latest start date. Weekly returns are Wednesday to Wednesday and are "
                 "less affected by non-synchronous trading. $|z^*| > 1.96$: reject VR = 1 at 5\\%.")


def tab_rank(cfg):
    sp = pd.read_csv(_t(cfg) / "spearman_beta_v4.csv")
    g = sp.pivot_table(index=["barrier_loss", "T"], columns="measure", values="rho")
    g = g[["SD", "VaR95", "CVaR95", "beta_ols", "beta_dimson", "beta_weekly"]]
    g.columns = ["SD", "VaR95", "CVaR95", "Beta (daily)", "Beta (Dimson)", "Beta (weekly)"]
    df = g.map(lambda x: R(x))
    df.index = pd.MultiIndex.from_tuples([(LOSS[b], f"{T}y") for b, T in df.index], names=["Loss", "Horizon"])
    return write(df, cfg, "v4_tab_rank", "Spearman rank correlation of risk measures with empirical P(ruin) across "
                 "stocks, with thin-trading-robust betas.", "tab:rank",
                 "Stocks with at least 12 start dates. Measures from observed daily prices over each stock's full history. "
                 "Dimson beta sums slopes on the lagged, contemporaneous and leading Nifty 50 TRI return; weekly beta uses "
                 "Wednesday-to-Wednesday returns.")


def tab_predict(cfg):
    a = pd.read_csv(PROJECT_ROOT / cfg.outputs["tables_dir"] / "oos_indicator_auc.csv")
    a = a.pivot_table(index=["barrier_loss", "T"], columns="indicator", values="AUC")
    lg = pd.read_csv(_t(cfg) / "oos_logit.csv").set_index(["barrier_loss", "T"])
    cols = ["SD", "VaR95", "Beta", "BetaDimson", "MaxDD", "NegMom"]
    rows = {}
    for (b, T), r in a.iterrows():
        row = {c.replace("BetaDimson", "Beta (Dimson)").replace("NegMom", "-Mom."): R(r.get(c)) for c in cols}
        if (b, T) in lg.index:
            l = lg.loc[(b, T)]
            row["Logit"] = R(l["AUC_logit"])
            row["Logit - SD"] = f"{l['diff']:+.3f} ({l['diff_se']:.3f})"
        else:
            row["Logit"] = row["Logit - SD"] = ""
        rows[(LOSS[b], f"{T}y")] = row
    df = pd.DataFrame(rows).T
    df.index.names = ["Loss", "Horizon"]
    return write(df, cfg, "v4_tab_predict", "Out-of-sample discrimination of ruin at purchase (AUC).", "tab:predict",
                 "Indicators from the 252 trading days before each start date; outcome = ruin after it. AUC within start "
                 "date, averaged over start dates; 0.5 = no skill. Logit: penalised logistic regression on all indicators "
                 "plus log market cap, log turnover, penny and SME flags, refitted at each test date on start dates whose "
                 "outcome window had closed (real time); evaluated on the test dates available to it. Logit $-$ SD: "
                 "difference on the same test dates (Newey--West SE).")


def tab_exits(cfg):
    d = pd.read_csv(_t(cfg) / "exit_rules_v4.csv")
    d = d[(d["variant"] == "nextopen_locks_nifty_cost") & d["T"].isin([5, 10])]
    lab = {"hold": "Hold stock", "index_start": "Buy Nifty 50 TRI at start", "fixed_30": "Stop -30%",
           "fixed_50": "Stop -50%", "trailing_30": "Trail -30%", "trailing_50": "Trail -50%"}
    rows = {}
    for _, r in d.iterrows():
        rows[(f"{int(r['T'])}y", lab[r.strategy])] = {
            "Trig. (%)": P(r.get("trigger_rate"), 0) if pd.notna(r.get("trigger_rate")) else "--",
            "Mean": R(r["mean"]), "Median": R(r["median"]), "P10": R(r["p10"]), "P90": R(r["p90"]),
            "CE ($\\gamma$=2)": R(r["ce2"]), "CE ($\\gamma$=5)": R(r["ce5"]),
            "End<0.5 (%)": P(r["p_term_lt_half"]),
            "Median vs index": "--" if r["strategy"] == "index_start" else f"{r['d_median_vs_index']:+.2f} ({r['d_median_vs_index_se']:.2f})"}
    df = pd.DataFrame(rows).T
    order = list(lab.values())
    df = df.loc[sorted(df.index, key=lambda k: (int(k[0][:-1]), order.index(k[1])))]
    df.index.names = ["Horizon", "Strategy"]
    return write(df, cfg, "v4_tab_exits", "Exit rules against holding the stock and against buying the index at the "
                 "start (single stocks; terminal wealth, initial = 1).", "tab:exits",
                 "Stops are observed at the close and executed at the next day's open; a day locked at the lower circuit "
                 "cannot be used to sell. 0.2\\% cost on each sale and index purchase; proceeds reinvested in the Nifty 50 "
                 "TRI. Statistics computed within each start month and averaged over start months. CE: CRRA certainty "
                 "equivalent with wealth floored at 0.01. Median vs index: strategy minus buying the index at the start "
                 "(Newey--West SE). Variants with cash at the money-market rate, capital-gains tax and the v3 close-fill "
                 "rule are in the online tables.")


def tab_robust(cfg):
    pv = pd.read_csv(_t(cfg) / "population_variants.csv")
    dv = pd.read_csv(_t(cfg) / "definition_variants.csv")
    allv = pd.concat([pv, dv], ignore_index=True)
    cols = [("base", "Base"), ("ex_penny", "Price $\\geq$ Rs 10"), ("ex_sme", "Ex SME"),
            ("ex_penny_sme", "Both"), ("clean_actions", "Ex unadj. actions"), ("real", "Real (CPI)"),
            ("relative", "Relative to Nifty 50")]
    rows = {}
    for (b, T, n), g in allv.groupby(["barrier_loss", "T", "n"]):
        if n not in (1, 10) or T not in (1, 5, 10):
            continue
        g = g.set_index("variant")["p_ruin"]
        rows[(LOSS[b], f"{T}y", n)] = {lab: P(g.get(v)) for v, lab in cols}
    df = pd.DataFrame(rows).T
    df.index.names = ["Loss", "Horizon", "n"]
    return write(df, cfg, "v4_tab_robust", "Robustness of P(ruin) (\\%) to data filters and to the definition of wealth.",
                 "tab:robust",
                 "Price $\\geq$ Rs 10: start-date unadjusted price of at least Rs 10. Ex SME: stocks on the NSE SME "
                 "platform at the start date removed (identified from fixed trading lots). Ex unadj. actions: stocks with "
                 "an unadjusted demerger or capital reduction anywhere in the sample removed. Real: barrier applied to "
                 "CPI-deflated wealth. Relative: barrier applied to wealth divided by the Nifty 50 TRI growth since the "
                 "start, i.e.\\ underperforming the index by 50/70/90\\%. Portfolio (n = 10) columns use 1,000 draws per start date with common seeds, so the first column can differ by 0.1 point from Table~\\ref{tab:headline} (2,000 draws).")


def tab_sector(cfg):
    f = _t(cfg) / "pruin_by_industry_T5.csv"
    if not f.exists():
        return None
    g = pd.read_csv(f).sort_values("p70", ascending=False)
    g = pd.concat([g.head(8), g.tail(5)])
    df = pd.DataFrame({"Industry (Prowess)": g["industry"], "Stocks": g["stocks"].astype(str),
                       "Paths": g["paths"].map("{:,}".format), "Halve (%)": g["p50"].map(P),
                       "Lose 70% (%)": g["p70"].map(P), "Lose 90% (%)": g["p90"].map(P)}).set_index("Industry (Prowess)")
    note = ("Single stocks, five-year horizon, paths pooled within industry (industries with at least 15 stocks). "
            "The eight highest and five lowest industries by the probability of a 70\\% loss.")
    return write(df, cfg, "v4_tab_sector", "Five-year probability of ruin by industry.", "tab:sector", note)


def tab_forecast(cfg):
    d = pd.read_csv(_t(cfg) / "oos_forecast_calibration.csv")
    d = d[d["sample"] == "all"]
    ratio_cols = [("GBM0", "GBM"), ("BOOT1", "Boot L=1"), ("GBM0_q21", "GBM-m"), ("BOOT63", "Boot L=63"),
                  ("GBM0_q21_X", "GBM-m all")]
    rows = {}
    for (n, T, b), g in d.groupby(["n", "T", "barrier_loss"]):
        g = g.set_index("method")
        if g["p_realised"].iloc[0] < 0.003:
            continue
        r = {"Realised (%)": P(g["p_realised"].iloc[0])}
        for m, lab in ratio_cols:
            r[f"{lab}"] = R(g.loc[m, "ratio"])
        r["AUC GBM"] = R(g.loc["GBM0", "auc_within"])
        r["AUC GBM-m"] = R(g.loc["GBM0_q21", "auc_within"])
        r["Timing corr."] = R(g.loc["GBM0_q21", "timing_corr"])
        rows[(LOSS[b], f"{int(T)}y", int(n))] = r
    df = pd.DataFrame(rows).T
    df.index.names = ["Loss", "Horizon", "n"]
    note = ("Out-of-sample: at each monthly start date from August 2008 every forecast uses only the unit's trailing three "
            "years of daily returns (GBM-m all: all history up to the start date). Units: eligible stocks "
            "with at least 504 trailing returns (n = 1) and 200 random equal-weight buy-and-hold portfolios per start "
            "date (n = 3, 10). All forecasters have zero drift. GBM: closed form with daily volatility. GBM-m: the same "
            "closed form with volatility measured from overlapping 21-day returns. Boot: stationary bootstrap of the "
            "demeaned trailing returns with mean block L days, 500 paths per unit. Ratio columns: mean forecast divided by "
            "realised probability (start dates weighted equally; 1 = calibrated in the large). AUC: discrimination between "
            "units at the same start date, averaged over start dates. Timing corr.: correlation over start dates between "
            "the average GBM-m forecast and the realised rate. Cells with realised probability below 0.3\\% are omitted.")
    return write(df, cfg, "v4_tab_forecast", "Out-of-sample forecasts of ruin from trailing data: calibration, "
                 "discrimination and timing.", "tab:forecast", note)


def tab_forecast_ar(cfg):
    f = _t(cfg) / "oos_forecast_ar.csv"
    if not f.exists():
        return None
    d = pd.read_csv(f)
    cols = [("GBM0", "GBM"), ("GBM0_q21", "GBM-m"), ("AR1G", "AR1-GARCH"), ("AR5G", "AR5-GARCH")]
    rows = {}
    for (n, T, b), g in d.groupby(["n", "T", "barrier_loss"]):
        g = g.set_index("method")
        if b == 0.9 or g["p_realised"].iloc[0] < 0.003:
            continue
        r = {"Realised (%)": P(g["p_realised"].iloc[0])}
        for m, lab in cols:
            r[lab] = R(g.loc[m, "ratio"])
        r["AUC GBM"] = R(g.loc["GBM0", "auc_within"])
        r["AUC AR5"] = R(g.loc["AR5G", "auc_within"])
        r["Timing GBM"] = R(g.loc["GBM0", "timing_corr"])
        r["Timing AR5"] = R(g.loc["AR5G", "timing_corr"])
        rows[(LOSS[b], f"{int(T)}y", int(n))] = r
    df = pd.DataFrame(rows).T
    df.index.names = ["Loss", "Horizon", "n"]
    note = ("Out-of-sample, as in Table~\\ref{tab:forecast}, on a lighter grid because every unit needs a maximum-likelihood fit: "
            "every second monthly start date from August 2008; 100 random eligible stocks and 100 random equal-weight "
            "buy-and-hold portfolios of 3 and of 10 stocks per start date; trailing three years of daily returns only. "
            "ARp-GARCH: AR(p) mean with GARCH(1,1) Gaussian errors, zero unconditional mean, 400 simulated paths from a "
            "stationary start; units whose fit failed or was non-stationary are dropped for all columns. GBM, GBM-m: "
            "zero-drift closed forms on the same units. Ratio columns: mean forecast / realised probability. AUC: within "
            "start date. Timing: correlation over start dates between the average forecast and the realised rate.")
    return write(df, cfg, "v4_tab_forecast_ar", "Out-of-sample forecasts with explicit serial dependence (AR-GARCH).",
                 "tab:forecastar", note)


def tab_multipliers(cfg):
    b = pd.read_csv(_t(cfg) / "oos_forecast_calibration_by_bucket.csv")
    a = pd.read_csv(_t(cfg) / "oos_forecast_calibration.csv")
    a = a[a["sample"] == "all"]
    rows = {}
    for T in (1, 3):
        for bl in (0.5, 0.7, 0.9):
            for m, lab in (("GBM0", "daily vol."), ("GBM0_q21", "monthly-return vol.")):
                r = {}
                for k in ("Large", "Mid", "Small", "Micro"):
                    x = b[(b["T"] == T) & (b["barrier_loss"] == bl) & (b["bucket"] == k) & (b["method"] == m)]
                    r[k] = R(1 / x["ratio"].iloc[0], 1) if len(x) and x["p_realised"].iloc[0] >= 0.003 else "--"
                for n, lab_n in ((1, "All stocks"), (3, "3 stocks"), (10, "10 stocks")):
                    x = a[(a["T"] == T) & (a["barrier_loss"] == bl) & (a["n"] == n) & (a["method"] == m)]
                    r[lab_n] = R(1 / x["ratio"].iloc[0], 1) if len(x) and x["p_realised"].iloc[0] >= 0.003 else "--"
                rows[(f"{T}y", LOSS[bl], lab)] = r
    df = pd.DataFrame(rows).T
    df.index.names = ["Horizon", "Loss", "Zero-drift GBM with"]
    note = ("Out-of-sample multiplier = realised probability of ruin divided by the mean forecast, so a forecast "
            "multiplied by it is calibrated in the large. Forecasts use only the trailing three years of daily returns at "
            "each monthly start date from August 2008 (Table~\\ref{tab:forecast}). Single stocks by point-in-time size "
            "class; portfolios are random equal-weight buy-and-hold portfolios of all eligible stocks. -- : realised "
            "probability below 0.3\\%. Portfolio multipliers average over very different regimes and should not be "
            "applied without stress scenarios (Section~\\ref{sec:oos}).")
    return write(df, cfg, "v4_tab_multipliers", "Out-of-sample calibration multipliers for horizon-scaled first-passage "
                 "probabilities.", "tab:multipliers", note)


def tab_zerodrift(cfg):
    d = pd.read_csv(_t(cfg) / "zero_drift_comparison.csv")
    phi = pd.read_csv(_t(cfg) / "zero_drift_ar_coefs.csv").set_index("n")
    d = d[d["barrier_loss"] == 0.5]
    cols = [("gbm_drift", "GBM drift"), ("gbm0", "GBM"), ("garch0", "GARCH"), ("argarch0", "AR1-GARCH"),
            ("ar5garch0", "AR5-GARCH"), ("boot1_0", "Boot 1"), ("boot63_0", "Boot 63"), ("gbm0_q21", "GBM-m")]
    rows = {}
    for (T, n), g in d.groupby(["T", "n"]):
        if T not in (1, 3, 5) or n not in (1, 3, 10):
            continue
        g = g.set_index("model")
        r = {"Empirical (%)": P(g["p_emp"].iloc[0])}
        r.update({lab: R(g.loc[m, "ratio"]) for m, lab in cols})
        rows[(f"{int(T)}y", int(n))] = r
    df = pd.DataFrame(rows).T
    df.index.names = ["Horizon", "n"]
    note = ("Model-implied divided by empirical probability of a 50\\% loss (1 = unbiased). Every model except GBM drift (drift matched to the sample) has "
            "zero drift. Same units as Table~\\ref{tab:blocklen}: 400 randomly chosen stocks and the 100 fitted portfolios of "
            "each size, full-history parameters. Empirical rates are those of these units, so single-stock rates differ slightly from Table~\\ref{tab:headline}, which uses every eligible stock. ARp-GARCH: AR(p) mean with GARCH(1,1) Gaussian errors; median AR(1) coefficient "
            f"{phi.loc[1, 'argarch0_phi_sum']:.2f} for stocks, {phi.loc[3, 'argarch0_phi_sum']:.2f} for "
            f"three-stock and {phi.loc[10, 'argarch0_phi_sum']:.2f} for ten-stock portfolios. Boot L: stationary bootstrap of "
            "demeaned returns with mean block L days. GBM-m: closed form with volatility from overlapping 21-day returns.")
    return write(df, cfg, "v4_tab_zerodrift", "Zero-drift models and explicit serial dependence: model / empirical P(ruin).",
                 "tab:zerodrift", note)


def make_all():
    cfg = load_config()
    out = []
    for f in [tab_sector, tab_headline, tab_size, tab_survivor, tab_bucket_models, tab_blocklen, tab_vr, tab_rank, tab_predict,
              tab_exits, tab_robust, tab_forecast, tab_surveillance, tab_multipliers, tab_zerodrift, tab_forecast_ar]:
        try:
            out.append(f(cfg))
        except FileNotFoundError as e:
            print("skip", f.__name__, e)
    return out


if __name__ == "__main__":
    for n in make_all():
        print(n)
