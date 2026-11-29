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
    size = r"\footnotesize" if df.shape[1] + ncol_idx > 8 else r"\small"
    lines = [r"\begin{table}[t]", r"\centering", size, r"\setlength{\tabcolsep}{4pt}", r"\begin{threeparttable}",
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
    ca = pd.read_csv(ref / "corporate_actions_applied.csv")["action"].value_counts()
    vf = pd.read_csv(ref / "vendor_fixes.csv").groupby("rule")["ticker"].agg(["size", "nunique"])
    surv = pd.read_csv(ref / "survivorship_delisted_by_type.csv").set_index("delisting_type")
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
    df = pd.DataFrame(rows, columns=["Group", "Item", "Value"]).set_index(["Group", "Item"])
    made.append(write(df, cfg, "tab1_data_summary", "Data, cleaning and survivorship summary.", "tab:data",
                      "Prices: Yahoo Finance (adjusted close). Stale prices: $\\ge 5$ consecutive zero-volume days "
                      "with an unchanged price. Delistings from NSE \\texttt{delisted.csv}."))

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
                      "Terminal = share below the barrier at the horizon end. Survivors only: lower bounds."))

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
                      "(ratio uninformative). 95\\% CIs in \\texttt{compare\\_model\\_vs\\_empirical.csv}.",
                      col_format="lll" + "r" * 7))

    # ---- T4 spearman -------------------------------------------------------------
    sp = pd.read_csv(t / "spearman_grid.csv").set_index(["barrier_loss", "T"])
    sp = sp.map(lambda v: f"{v:.2f}")
    sp.columns = ["SD", "Beta", "VaR95", "CVaR95", "Max DD", "GBM P(ruin)"]
    sp.index = pd.MultiIndex.from_tuples([(BL[b], f"{T}y") for b, T in sp.index], names=["Loss", "Horizon"])
    made.append(write(sp, cfg, "tab4_spearman", "Spearman rank correlation of risk measures with empirical "
                      "P(ruin) across stocks.", "tab:spearman",
                      "Stocks with $\\ge 12$ start dates (283--436 stocks depending on horizon). Max drawdown and "
                      "P(ruin) are both path-minimum statistics; their association is partly mechanical."))

    # ---- T5 P(ruin) vs size ---------------------------------------------------------
    sz = pd.read_csv(t / "pruin_vs_portfolio_size.csv").set_index(["barrier_loss", "T"])
    sz = sz.map(lambda v: _pct(v, 1))
    sz.columns = [str(int(float(c))) for c in sz.columns]
    sz.index = pd.MultiIndex.from_tuples([(BL[b], f"{T}y") for b, T in sz.index], names=["Loss", "Horizon"])
    made.append(write(sz, cfg, "tab5_pruin_vs_size", "Empirical P(ruin) (\\%) by number of stocks.",
                      "tab:size", "Equal-weight buy-and-hold; sizes 2, 4, 7, 15, 20, 30 added for the curve."))

    # ---- T6 diagnostics + params ---------------------------------------------------
    vr = pd.read_csv(t / "diag_variance_ratios.csv")
    diag = pd.read_csv(t / "model_diagnostics.csv", index_col=0)["value"]
    ac = pd.read_csv(t / "diag_monthly_avg_correlation.csv", index_col=0, parse_dates=True).iloc[:, 0]
    rows = [("Variance ratio", f"VR(1y), equal-weight market", f"{vr.loc[vr.q_days == 252, 'VR_equal_weight_market'].iloc[0]:.2f}"),
            ("Variance ratio", "VR(1y), median stock", f"{vr.loc[vr.q_days == 252, 'VR_stock_median'].iloc[0]:.2f}"),
            ("Correlation", "Avg pairwise, all months", f"{ac.mean():.2f}"),
            ("Correlation", "Avg pairwise, 2008-01 to 2009-03", f"{ac['2008-01':'2009-03'].mean():.2f}"),
            ("Correlation", "Avg pairwise, 2020-02 to 2020-04", f"{ac['2020-02':'2020-04'].mean():.2f}"),
            ("GBM", "Annual volatility (median)", f"{diag['gbm_sigma_annual_median']:.2f}"),
            ("GBM", "MC vs closed form: SD of z", f"{diag['sd_z']:.2f}"),
            ("Student-t", "Degrees of freedom (median)", f"{diag['student_t_df_median']:.2f}"),
            ("GARCH", "Persistence alpha+beta (median)", f"{diag['garch_persistence_median']:.3f}"),
            ("Merton (MLE)", "Jumps per year (median)", f"{diag['merton_lambda_median_per_year']:.0f}"),
            ("Merton (MLE)", "Jump share of variance (median)", f"{diag['merton_jump_var_share_median']:.2f}")]
    df = pd.DataFrame(rows, columns=["Group", "Statistic", "Value"]).set_index(["Group", "Statistic"])
    made.append(write(df, cfg, "tab6_diagnostics", "Dependence diagnostics and fitted model parameters.",
                      "tab:diag", "VR(q) = Var(q-day log return)/(q Var(daily)); 1 under i.i.d. returns. "
                      "z = (MC $-$ closed form)/MC SE over 4,150 stock-barrier-horizon cells."))
    return made
