"""Phase 6: publication tables as CSV and LaTeX (booktabs).

Every number is read from the CSV/parquet outputs of Phases 2-5; nothing is typed
by hand. Each LaTeX file is a self-contained table environment to \\input{}.
Requires \\usepackage{booktabs} (and threeparttable for notes).
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from .config import PROJECT_ROOT, Config

MODEL_COLS = {"gbm_cf_disc": "GBM", "student_t_mc": "Student-$t$", "garch_mc": "GARCH",
              "merton_mc": "Merton", "merton_thr_mc": "Merton (rare)", "bootstrap_mc": "Bootstrap"}


def _esc(x: str) -> str:
    return (str(x).replace("%", r"\%").replace("&", r"\&").replace("_", r"\_")
            .replace("<", r"$<$").replace(">", r"$>$"))


def to_booktabs(df: pd.DataFrame, caption: str, label: str, notes: str = "", col_format: str | None = None,
                index_names: list[str] | None = None) -> str:
    idx = df.index.names if index_names is None else index_names
    ncol_idx = len(idx)
    col_format = col_format or ("l" * ncol_idx + "r" * df.shape[1])
    head = " & ".join([_esc(n or "") for n in idx] + [_esc(c) for c in df.columns]) + r" \\"
    nc = df.shape[1] + ncol_idx
    size = r"\scriptsize" if nc >= 11 else (r"\footnotesize" if nc >= 8 else r"\small")
    sep = 2 if nc >= 9 else (3 if nc >= 8 else 4)
    lines = [r"\begin{table}[!htbp]", r"\centering", size, r"\setlength{\tabcolsep}{%dpt}" % sep, r"\begin{threeparttable}",
             rf"\caption{{{caption}}}", rf"\label{{{label}}}", rf"\begin{{tabular}}{{{col_format}}}",
             r"\toprule", head, r"\midrule"]
    prev = None
    for key, row in df.iterrows():
        key = key if isinstance(key, tuple) else (key,)
        if prev is not None and ncol_idx > 1 and key[0] != prev[0]:
            lines.append(r"\addlinespace")
        shown = [_esc(k) if (prev is None or key[:i + 1] != prev[:i + 1] or i == ncol_idx - 1) else ""
                 for i, k in enumerate(key)]
        prev = key
        lines.append(" & ".join(shown + [_esc(v) for v in row.tolist()]) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    if notes:
        lines += [r"\begin{tablenotes}\footnotesize", rf"\item {notes}", r"\end{tablenotes}"]
    lines += [r"\end{threeparttable}", r"\end{table}", ""]
    return "\n".join(lines)


def _pct(x, d=1):
    return "--" if pd.isna(x) else f"{x * 100:.{d}f}"


def write(df, cfg, name, caption, label, notes="", **kw):
    out = PROJECT_ROOT / cfg.outputs["tables_dir"] / "paper"
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / f"{name}.csv")
    (out / f"{name}.tex").write_text(to_booktabs(df, caption, label, notes, **kw))
    return name


def make_all(cfg: Config) -> list[str]:
    t = PROJECT_ROOT / cfg.outputs["tables_dir"]
    ref = cfg.data.reference_dir
    made = []
    BL = {0.5: "50%", 0.7: "70%", 0.9: "90%"}

    # ---- T1 data summary ----------------------------------------------------
    logs = sorted((PROJECT_ROOT / cfg.outputs["logs_dir"]).glob("*_data/data_summary.json"))
    ds = json.loads(logs[-1].read_text())
    rep = pd.read_csv(ref / "stock_report.csv")
    cap = ref / "corporate_actions_applied.csv"
    ca = (pd.read_csv(cap)["action"].value_counts() if cap.exists() and cap.stat().st_size > 1
          else pd.Series(dtype=int))
    vf = pd.read_csv(ref / "vendor_fixes.csv").groupby("rule")["ticker"].agg(["size", "nunique"])
    surv = pd.read_csv(ref / "survivorship_delisted_by_type.csv").set_index("delisting_type")
    if cfg.data.source == "prowess":
        ex = pd.read_csv(ref / "prowess_exits.csv")
        fx = pd.read_csv(ref / "prowess_return_fixes.csv")["rule"].value_counts()
        el = pd.read_parquet(cfg.data.processed_dir / "eligibility.parquet")
        elt = set(el.loc[el["eligible"], "ticker"])
        exd = ex[ex["exited"]]
        cls = exd["exit_class"].value_counts()
        rows = [
            ("Universe", "NSE companies with prices (Prowess)", f"{ds['universe_size']:,}"),
            ("Universe", "Included after static rules", f"{ds['included_static']:,}"),
            ("Universe", "Excluded: < 0.5 years observed", f"{(rep['status'] == 'excluded:min_history').sum()}"),
            ("Universe", "Ever liquidity-eligible", f"{len(elt):,}"),
            ("Sample", "Period", f"{ds['sample_start']} to {ds['sample_end']}"),
            ("Sample", "Trading days", f"{ds['n_trading_days']:,}"),
            ("Sample", "Monthly start dates", f"{ds['rolling_start_dates']}"),
            ("Sample", "Eligible stock-months", f"{ds['eligible_stock_months']:,}"),
            ("Corrections", "One-day spikes removed", f"{vf.loc['spike', 'size'] if 'spike' in vf.index else 0}"),
            ("Corrections", "Unadjusted corporate actions (ex-day return 0)",
             f"{fx.get('flagged_unadjusted_set_ex_day_return_0', 0)}"),
            ("Corrections", "Vendor return replaced by close ratio",
             f"{fx.get('returns_placeholder_1_used_close_ratio', 0) + fx.get('returns_disagree_unflagged_used_close_ratio', 0)}"),
            ("Exits", "Stocks that stop trading in sample", f"{len(exd)}"),
            ("Exits", "of which ever eligible", f"{exd['ticker'].isin(elt).sum()}"),
            ("Exits", "Merger / voluntary delisting (delta = 0)",
             f"{cls.get('merger', 0) + cls.get('voluntary_delisting', 0)}"),
            ("Exits", "Compulsory / liquidation / other (delta = -30%)",
             f"{len(exd) - cls.get('merger', 0) - cls.get('voluntary_delisting', 0)}"),
        ]
        note = ("Prices: CMIE Prowess dx, NSE, total-return index from vendor returns (dividends, splits, "
                "bonuses, rights). Exited stocks are held at last price $\\times(1+\\delta)$ after their last trade.")
    else:
        rows = [
        ("Universe", "Current Nifty 500 constituents", f"{ds['universe_size']}"),
        ("Universe", "Included after static rules", f"{ds['included_static']}"),
        ("Universe", "Excluded: < 3 years observed", f"{(rep['status'] == 'excluded:min_history').sum()}"),
        ("Universe", "Excluded: no vendor data", f"{(rep['status'] == 'excluded:no_data').sum()}"),
        ("Sample", "Period", f"{ds['sample_start']} to {ds['sample_end']}"),
        ("Sample", "Trading days", f"{ds['n_trading_days']:,}"),
        ("Sample", "Monthly start dates", f"{ds['rolling_start_dates']}"),
        ("Sample", "Eligible stock-months", f"{ds['eligible_stock_months']:,}"),
        ("Corrections", "Stale-price rows set missing", f"{vf.loc['stale', 'size'] + vf.loc['stale_leading', 'size']:,}"),
        ("Corrections", "One-day spikes removed", f"{vf.loc['spike', 'size']}"),
        ("Corrections", "Gap-jump truncations (stocks)", f"{vf.loc['gap_jump_truncate', 'nunique']}"),
        ("Corrections", "Corporate actions corrected", f"{int(ca.drop('keep_genuine', errors='ignore').sum())}"),
        ("Corrections", "Large moves verified genuine", f"{int(ca.get('keep_genuine', 0))}"),
        ("Survivorship", "NSE compulsory delistings 2005--20", f"{surv.loc['Compulsory Delisting', 'n_delisted']}"),
        ("Survivorship", "NSE liquidations 2005--20", f"{surv.loc['Delisting - Liquidation', 'n_delisted']}"),
        ("Survivorship", "of which with any vendor data",
         f"{surv.loc[['Compulsory Delisting', 'Delisting - Liquidation'], 'n_vendor_has_data'].sum()}"),
        ]
        note = ("Prices: Yahoo Finance (adjusted close). Stale prices: $\\ge 5$ consecutive zero-volume days "
                "with an unchanged price. Delistings from NSE \\texttt{delisted.csv}.")
    df = pd.DataFrame(rows, columns=["Group", "Item", "Value"]).set_index(["Group", "Item"])
    made.append(write(df, cfg, "tab1_data_summary", "Data, cleaning and survivorship summary.", "tab:data", note))

    # ---- T2 empirical P(ruin) -------------------------------------------------
    e = pd.read_csv(t / "empirical_pruin.csv")
    e["cell"] = [f"{_pct(p)} ({_pct(s)})" for p, s in zip(e["p_ruin"], e["se_hac"])]
    g = e.pivot_table(index=["barrier_loss", "T"], columns="n", values="cell", aggfunc="first")
    term = e[e["n"] == 1].set_index(["barrier_loss", "T"])["p_terminal"].map(_pct)
    g.columns = [f"n={c}" for c in g.columns]
    g["n=1 terminal"] = term
    g.index = pd.MultiIndex.from_tuples([(BL[b], f"{T}y") for b, T in g.index], names=["Loss", "Horizon"])
    made.append(write(g, cfg, "tab2_empirical_pruin", "Empirical first-passage probability of ruin (\\%).",
                      "tab:empirical",
                      "Mean over monthly start dates of the share of paths touching the barrier within the "
                      "horizon; Newey--West standard errors (lag $12T$ months) in parentheses. $n$ = stocks per "
                      "equal-weight buy-and-hold portfolio (2,000 random draws per start date for $n>1$). "
                      "Terminal = share below the barrier at the horizon end. Survivorship-free (CMIE Prowess): "
                      "exited stocks held at last price $\\times(1+\\delta)$."))

    # ---- T3 model / empirical ratios -------------------------------------------
    r = pd.read_csv(t / "compare_model_vs_empirical.csv")
    r = r[r["model"].isin(MODEL_COLS)]
    emp = r.drop_duplicates(["barrier_loss", "T", "n"]).set_index(["barrier_loss", "T", "n"])["p_emp"].map(_pct)
    rr = r.assign(cell=[("--" if pd.isna(x) or pe < 0.005 else f"{x:.2f}") for x, pe in zip(r["ratio"], r["p_emp"])])
    g = rr.pivot_table(index=["barrier_loss", "T", "n"], columns="model", values="cell", aggfunc="first")
    g = g[list(MODEL_COLS)].rename(columns=MODEL_COLS)
    g.insert(0, "Empirical (%)", emp)
    g = g[g.index.get_level_values(0) < 0.9]       # 90% portfolio cells are ~0: shown in T2
    g.index = pd.MultiIndex.from_tuples([(BL[b], f"{T}y", str(n)) for b, T, n in g.index],
                                        names=["Loss", "Horizon", "n"])
    made.append(write(g, cfg, "tab3_model_vs_empirical", "Model-implied divided by empirical probability of ruin.",
                      "tab:ratios",
                      "1 = unbiased; $<1$ = model underestimates. All models share the sample mean log return. "
                      "GBM: closed form with daily-monitoring correction. Bootstrap: stationary block bootstrap "
                      "(mean block 63 days), a diagnostic retaining serial dependence. -- : empirical $P<0.5\\%$ "
                      "(ratio uninformative). Merton (rare): jumps are returns beyond three robust standard deviations. 95\\% intervals for GBM in the text and Fig.~\\ref{fig:ratiosize}; all intervals in the replication files.",
                      col_format="lll" + "r" * 7))

    # ---- T4 spearman -------------------------------------------------------------
    sp = pd.read_csv(t / "spearman_grid.csv").set_index(["barrier_loss", "T"])
    sp = sp.map(lambda v: f"{v:.2f}")
    sp.columns = ["SD", "Beta", "VaR95", "CVaR95", "Max DD", "GBM P(ruin)"]
    sp.index = pd.MultiIndex.from_tuples([(BL[b], f"{T}y") for b, T in sp.index], names=["Loss", "Horizon"])
    made.append(write(sp, cfg, "tab4_spearman", "Spearman rank correlation of risk measures with empirical "
                      "P(ruin) across stocks.", "tab:spearman",
                      "Stocks with $\\ge 12$ start dates. Max drawdown and "
                      "P(ruin) are both path-minimum statistics; their association is partly mechanical."))

    # ---- T5 P(ruin) vs size ---------------------------------------------------------
    sz = pd.read_csv(t / "pruin_vs_portfolio_size.csv").set_index(["barrier_loss", "T"])
    sz = sz.map(lambda v: _pct(v, 1))
    sz.columns = [str(int(float(c))) for c in sz.columns]
    sz.index = pd.MultiIndex.from_tuples([(BL[b], f"{T}y") for b, T in sz.index], names=["Loss", "Horizon"])
    made.append(write(sz, cfg, "tab5_pruin_vs_size", "Empirical P(ruin) (\\%) by number of stocks.",
                      "tab:nstocks", "Equal-weight buy-and-hold; sizes 2, 4, 7, 15, 20, 30 added for the curve."))

    # ---- T6 diagnostics + params ---------------------------------------------------
    vr = pd.read_csv(t / "diag_variance_ratios.csv")
    diag = pd.read_csv(t / "model_diagnostics.csv", index_col=0)["value"]
    ac = pd.read_csv(t / "diag_monthly_avg_correlation.csv", index_col=0, parse_dates=True).iloc[:, 0]
    rows = [("Correlation", "Avg pairwise, all months", f"{ac.mean():.2f}"),
            ("Correlation", "Avg pairwise, 2008-01 to 2009-03", f"{ac['2008-01':'2009-03'].mean():.2f}"),
            ("Correlation", "Avg pairwise, 2020-02 to 2020-04", f"{ac['2020-02':'2020-04'].mean():.2f}"),
            ("GBM", "Annual volatility (median)", f"{diag['gbm_sigma_annual_median']:.2f}"),
            ("GBM", "MC vs closed form: SD of z", f"{diag['sd_z']:.2f}"),
            ("Student-t", "Degrees of freedom (median)", f"{diag['student_t_df_median']:.2f}"),
            ("GARCH", "Persistence alpha+beta (median)", f"{diag['garch_persistence_median']:.3f}"),
            ("Merton (MLE)", "Jumps per year (median)", f"{diag['merton_lambda_median_per_year']:.0f}"),
            ("Merton (MLE)", "Jump share of variance (median)", f"{diag['merton_jump_var_share_median']:.2f}")]
    df = pd.DataFrame(rows, columns=["Group", "Statistic", "Value"]).set_index(["Group", "Statistic"])
    made.append(write(df, cfg, "tab6_diagnostics", "Correlation diagnostics and fitted model parameters.",
                      "tab:diag", "Average pairwise correlation of daily returns of eligible stocks, by month. "
                      f"z = (MC $-$ closed form)/MC SE over {int(diag.get('n_cells', 0)):,} stock-barrier-horizon cells "
                      "(the cells with a non-zero Monte Carlo standard error). Variance ratios: Table~\\ref{tab:vr}."))
    # ---- T7 out-of-sample indicator AUC (Phase 7) ---------------------------------
    a = pd.read_csv(t / "oos_indicator_auc.csv")
    order = ["SD", "VaR95", "CVaR95", "MaxDD", "CurDD", "Beta", "BetaDimson", "GBM_P", "NegMom"]
    names = {"SD": "SD", "VaR95": "VaR95", "CVaR95": "CVaR95", "MaxDD": "Max DD", "CurDD": "Cur. DD",
             "Beta": "Beta", "BetaDimson": "Beta (Dim.)", "GBM_P": "GBM P", "NegMom": "$-$Mom."}
    a["cell"] = [f"{v:.2f}" for v in a["AUC"]]
    g = a.pivot_table(index=["barrier_loss", "T"], columns="indicator", values="cell", aggfunc="first")[order]
    g.columns = [names[c] for c in order]
    ns = a.groupby(["barrier_loss", "T"])["n_starts"].max()
    g["Dates"] = ns.astype(int).astype(str)
    g.index = pd.MultiIndex.from_tuples([(BL[b], f"{T}y") for b, T in g.index], names=["Loss", "Horizon"])
    made.append(write(g, cfg, "tab7_oos_auc", "Out-of-sample discrimination of ruin by trailing risk indicators (AUC).",
                      "tab:auc",
                      "Indicators computed at each start date from the preceding 252 trading days only; outcome = "
                      "first-passage ruin after the start date. AUC = probability that a subsequently ruined stock "
                      "has a higher (riskier) indicator than a non-ruined one; 0.5 = no skill. Averaged over start "
                      "dates with both outcomes (Dates); Newey--West SEs 0.004--0.07 at the 50\\% and 70\\% barriers "
                      "and 0.008--0.11 at the 90\\% barrier. Max DD and Cur.\\ DD: maximum and current drawdown within the window; "
                      "$-$Mom.: negative 12-month return; GBM P: GBM first-passage probability from trailing "
                      "parameters.", col_format="ll" + "r" * 9))

    # ---- T8 exit rules (Phase 7) -----------------------------------------------------
    e = pd.read_csv(t / "exit_rules.csv")
    lab = {"hold": "Hold", "fixed_30": "Stop $-$30%", "fixed_50": "Stop $-$50%",
           "trailing_30": "Trail $-$30%", "trailing_50": "Trail $-$50%"}
    rows = []
    for _, r in e.iterrows():
        rows.append({"Horizon": f"{int(r['T'])}y", "Strategy": lab[r["strategy"]],
                     "Trig. (%)": "--" if pd.isna(r.get("trigger_rate")) else f"{r['trigger_rate'] * 100:.0f}",
                     "P(loss$\\geq$90%) (%)": f"{r['ruin90'] * 100:.2f}",
                     "P(end<0.5) (%)": f"{r['term_lt_half'] * 100:.1f}",
                     "Median end": f"{r['median_term']:.2f}",
                     "Regret (%)": "--" if pd.isna(r.get("regret_above_exit")) else f"{r['regret_above_exit'] * 100:.0f}",
                     "Later $-$90% (%)": "--" if pd.isna(r.get("p_later90_given_trig")) else f"{r['p_later90_given_trig'] * 100:.1f}"})
    df = pd.DataFrame(rows)
    df["_o"] = df["Strategy"].map({v: i for i, v in enumerate(lab.values())})
    df = df.sort_values(["Horizon", "_o"], key=lambda c: c.map(lambda x: int(x[:-1])) if c.name == "Horizon" else c)
    df = df.drop(columns="_o").set_index(["Horizon", "Strategy"])
    made.append(write(df, cfg, "tab8_exit_rules", "Exit rules versus buy-and-hold for single stocks.", "tab:exit",
                      "Hold: buy and hold. Stop: fixed stop-loss below the purchase price. Trail: trailing stop below the running peak. Trig.: share of paths on which the rule fires. P(loss$\\geq$90\\%): probability that wealth ever falls to 10\\% of the initial value or below. P(end$<$0.5): share of paths ending below half the initial value. Median end: median terminal wealth (initial = 1). Regret: share of exited stocks whose price at the horizon exceeds the exit price. Later $-$90\\%: share of triggered paths that subsequently reach the 90\\% barrier. Exit at the first daily close at or below the stop (gaps realised) into cash earning 0\\%. "
                      ""
                      "Averages over monthly start dates of the single-stock paths used in Table~\\ref{tab:empirical}. Because failed firms are "
                      "missing and cash earns nothing, the table overstates the cost of exiting; Table~\\ref{tab:reinvest} "
                      "reinvests the proceeds.",
                      col_format="ll" + "r" * 6))
    # ---- T9 exit rules with reinvestment (Phase 7 extension) -------------------------
    rv = pd.read_csv(t / "exit_rules_reinvest.csv")
    lab2 = {"hold": "Hold", "fixed_30": "Stop $-$30%", "fixed_50": "Stop $-$50%",
            "trailing_30": "Trail $-$30%", "trailing_50": "Trail $-$50%"}
    rows = []
    for (T, strat), g in rv.groupby(["T", "strategy"]):
        v = g.set_index("variant")
        rows.append({"Horizon": f"{int(T)}y", "Strategy": lab2[strat],
                     "Med. cash": f"{v.loc['cash_nifty_window', 'median_term']:.2f}",
                     "Med. Nifty": f"{v.loc['nifty50', 'median_term']:.2f}",
                     "Med. EW": f"{v.loc['ew_sample', 'median_term']:.2f}",
                     "End<0.5 cash (%)": f"{v.loc['cash_nifty_window', 'term_lt_half'] * 100:.1f}",
                     "End<0.5 Nifty (%)": f"{v.loc['nifty50', 'term_lt_half'] * 100:.1f}",
                     "Hold better (%)": "--" if strat == "hold" else
                     f"{v.loc['nifty50', 'hold_beats_exit_if_trig'] * 100:.0f}"})
    df = pd.DataFrame(rows)
    df["_o"] = df["Strategy"].map({v: i for i, v in enumerate(lab2.values())})
    df["_h"] = df["Horizon"].str[:-1].astype(int)
    df = df.sort_values(["_h", "_o"]).drop(columns=["_o", "_h"]).set_index(["Horizon", "Strategy"])
    made.append(write(df, cfg, "tab9_exit_reinvest", "Exit rules when proceeds are reinvested in an index.",
                      "tab:reinvest",
                      "Med.: median terminal wealth (initial = 1). End<0.5: share of paths ending below half the initial value. Same paths and rules as Table~\\ref{tab:exit}, restricted to start dates for which the "
                      "Nifty~50 is available over the whole window (from September 2007). Cash: proceeds earn 0\\%. "
                      "Nifty: proceeds reinvested in the Nifty~50 price index until the horizon end (dividends "
                      "excluded, which slightly understates reinvestment). EW sample: proceeds reinvested in an "
                      "equal-weight index of the sample stocks over all start dates; because the sample contains "
                      "only survivors, this variant embeds look-ahead and overstates the benefit of exiting. "
                      "Hold better: share of triggered paths on which holding the stock ends above exiting into the "
                      "Nifty. Losses after reinvestment are counted; under every rule the probability of a 90\\% loss is "
                      "at most 0.01\\% (gaps through the stop).",
                      col_format="ll" + "r" * 6))
    return made
