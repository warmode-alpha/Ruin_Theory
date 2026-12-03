"""v5 hedging tables (LaTeX + CSV) and figure, from outputs/tables/v5/*.csv. Nothing typed by hand.

Run: python -m ruin.v5.tables
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..config import PROJECT_ROOT, load_config
from ..plots import CAT, DOUBLE, GRID, INK, INK2, plt, save, style
from ..tables import write

P = lambda x, d=1: "--" if pd.isna(x) else f"{x * 100:.{d}f}"          # noqa: E731

PANEL_A = ["base", "stop_tr30", "stop_tr30_close", "stop_tr20", "stop_fx30", "brake20", "voltgt20", "qkelly",
           "bucket20", "bucket30", "nifty_put", "nifty_put_x1.5", "nifty_collar", "ss_put", "del_exit",
           "C7_stop+bucket20", "C8_brake+nifty_put", "index_nifty50"]
PANEL_B = ["base", "surv_screen", "surv_exit", "screens", "C1_screens+stop", "C2_screens+stop+bucket20",
           "C3_screens+brake+collar", "C4_screens+voltgt20", "C5_screens+stop+collar+bucket20",
           "C6_screens+ss_put+nifty_put"]
SHORT = {
    "base": "Unhedged buy-and-hold",
    "stop_tr30": "Trailing stop 30% (next open)",
    "stop_tr30_close": "~~same, filled at trigger close",
    "stop_tr20": "Trailing stop 20%",
    "stop_fx30": "Stop 30% below cost",
    "brake20": "Brake: halve exposure at -20% from peak",
    "voltgt20": "Volatility target 20%",
    "qkelly": "Quarter Kelly",
    "bucket20": "T-bill bucket 20%",
    "bucket30": "T-bill bucket 30%",
    "nifty_put": "Nifty puts, 10% OTM, quarterly",
    "nifty_put_x1.5": "~~same, premiums x1.5",
    "nifty_collar": "Nifty collar (put 10%, call 10% OTM)",
    "ss_put": "Single-stock puts 15% OTM (F&O names)",
    "del_exit": "Exit on Nifty 500 deletion",
    "C7_stop+bucket20": "Trailing stop 30% + bucket 20%",
    "C8_brake+nifty_put": "Brake + Nifty puts",
    "index_nifty50": "Reference: Nifty 50 TRI at start",
    "surv_screen": "Surveillance screen at purchase",
    "surv_exit": "~~+ exit on surveillance entry",
    "screens": "~~+ exit on Nifty 500 deletion",
    "C1_screens+stop": "Screens + trailing stop 30%",
    "C2_screens+stop+bucket20": "Screens + stop + bucket 20%",
    "C3_screens+brake+collar": "Screens + brake + Nifty collar",
    "C4_screens+voltgt20": "Screens + volatility target",
    "C5_screens+stop+collar+bucket20": "Screens + stop + collar + bucket 20%",
    "C6_screens+ss_put+nifty_put": "Screens + single-stock puts + Nifty puts",
}


def _t(cfg):
    return PROJECT_ROOT / cfg.outputs["tables_dir"] / "v5"


def _dg(r):
    if r["strategy"] == "base":
        return f"{r['g'] * 100:.1f}"
    return f"{r['d_g'] * 100:+.1f} ({r['d_g_se'] * 100:.1f})"


def _panel(res, sample, strategies, T, panel):
    rows = {}
    for s in strategies:
        cells = {}
        for n in (1, 10):
            g = res[(res["sample"] == sample) & (res["T"] == T) & (res["n"] == n) & (res["strategy"] == s)]
            if g.empty:
                cells.update({(f"n = {n}", c): "--" for c in ("P50", "P70", "dG")})
                continue
            r = g.iloc[0]
            cells[(f"n = {n}", "P50")] = P(r["p50"])
            cells[(f"n = {n}", "P70")] = P(r["p70"])
            cells[(f"n = {n}", "dG")] = _dg(r)
        rows[(panel, SHORT[s])] = cells
    return rows


def tab_hedges(cfg, T, name, label, main=True):
    from ..tables import _esc
    res = pd.read_csv(_t(cfg) / "hedge_results.csv")
    ns = res[(res["T"] == T) & (res["n"] == 1)].groupby("sample")["n_starts"].max()
    blocks = [(f"A. All start dates ({int(ns['full'])} start months)", _panel(res, "full", PANEL_A, T, "A")),
              (f"B. Start dates from 2014 ({int(ns['post2014'])} start months)", _panel(res, "post2014", PANEL_B, T, "B"))]
    cap = (f"Hedging levers against first-passage ruin within {T} year{'s' if T > 1 else ''}: probability (\\%) and "
           "cost in expected geometric return (percentage points a year).")
    notes = ("Single stock: every eligible stock at each start month; ten stocks: 300 random equal-weight buy-and-hold "
             "portfolios per start month. P(halve), P($-70\\%$): share of paths whose total wealth (stocks, cash, "
             "options) touches 50\\% / 30\\% of the initial value on a daily close, averaged over start months. "
             "$\\Delta$CAGR: change in $\\exp(E\\log W_T/T)-1$ against the unhedged portfolio on the same start months, "
             "Newey--West SE (lag 12T) in parentheses; the unhedged row shows the level. Stops and exits are executed at "
             "the next open on which the stock trades and is not locked at the lower circuit, 0.2\\% cost, proceeds in "
             "T-bills. Options are priced by Black--Scholes on trailing realised volatility with a volatility premium "
             "and skew (" + ("Section~\\ref{sec:hedge-design}" if main else "main text, Section~\\ref{M-sec:hedge-design}") + "); no option price data are used. Panel B needs NSE surveillance "
             "circulars, available from 2013; its unhedged row is recomputed on the same start months.")
    L = [r"\begin{table}[!htbp]", r"\centering", r"\footnotesize", r"\setlength{\tabcolsep}{3pt}",
         r"\begin{threeparttable}", rf"\caption{{{cap}}}", rf"\label{{{label}}}", r"\begin{tabular}{lrrrrrr}",
         r"\toprule",
         r" & \multicolumn{3}{c}{Single stock} & \multicolumn{3}{c}{Ten stocks} \\",
         r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}",
         r"Lever & P(halve) & P($-70\%$) & $\Delta$CAGR (SE) & P(halve) & P($-70\%$) & $\Delta$CAGR (SE) \\",
         r"\midrule"]
    for k, (title, rows) in enumerate(blocks):
        if k:
            L.append(r"\addlinespace")
        L.append(rf"\multicolumn{{7}}{{l}}{{\emph{{{title}}}}} \\")
        for (_, lever), c in rows.items():
            vals = [c[(f"n = {n}", x)] for n in (1, 10) for x in ("P50", "P70", "dG")]
            L.append(" & ".join([_esc(lever).replace("~~", r"\quad ")] + vals) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}", r"\begin{tablenotes}\footnotesize", rf"\item {notes}",
          r"\end{tablenotes}", r"\end{threeparttable}", r"\end{table}", ""]
    out = PROJECT_ROOT / cfg.outputs["tables_dir"] / "paper"
    (out / f"{name}.tex").write_text("\n".join(L))
    flat = {(b, lev): c for b, (_, rows) in zip("AB", blocks) for (_, lev), c in rows.items()}
    pd.DataFrame(flat).T.to_csv(out / f"{name}.csv")
    return name


def tab_gaps(cfg):
    g = pd.read_csv(_t(cfg) / "stop_gap_diagnostics.csv", index_col=0)
    g = g.loc[[b for b in ["Large", "Mid", "Small", "Micro", "All"] if b in g.index]]
    df = pd.DataFrame({
        "Stops filled": g["stops_filled"].map(lambda x: f"{x:,.0f}"),
        "Median fill / stop": g["median_fill_vs_stop"].map(lambda x: f"{x:.3f}"),
        "5th pct.": g["p05_fill_vs_stop"].map(lambda x: f"{x:.3f}"),
        "1st pct.": g["p01_fill_vs_stop"].map(lambda x: f"{x:.3f}"),
        "Gap over 10% (%)": g["share_gap_gt10pct"].map(P),
        "Gap over 20% (%)": g["share_gap_gt20pct"].map(P),
        "Circuit-delayed (%)": g["share_delayed_by_circuit"].map(P),
        "Days delayed": g["mean_delay_if_delayed"].map(lambda x: "--" if pd.isna(x) else f"{x:.1f}"),
    })
    df.index.name = "Size class"
    return write(df, cfg, "v5_tab_gaps", "Execution of a 30\\% trailing stop: fill price relative to the stop level.",
                 "tab:gaps",
                 "Single stocks, one-year windows from every monthly start date. The stop is observed at a close; the sale "
                 "is at the open of the next day on which the stock trades and is not locked at its lower circuit. Fill / "
                 "stop below one is gap loss. Circuit-delayed: share of fills not on the next trading day; days delayed: "
                 "mean delay in trading days for those. Size class by point-in-time NSE market-cap rank.")


CLUSTER10 = {"stop_tr30", "C7_stop+bucket20", "C8_brake+nifty_put", "qkelly"}
OFFS = {1: {"stop_tr30": (-4, 4, "right"), "C7_stop+bucket20": (2, 8, "left"), "qkelly": (6, -8, "left"),
             "nifty_put": (-4, 3, "right"), "ss_put": (3, 4, "left"), "nifty_collar": (3, -8, "left"),
             "brake20": (4, 5, "left"), "C8_brake+nifty_put": (-4, 3, "right")},
        10: {"stop_tr30": (-3, 6, "center"), "C7_stop+bucket20": (-4, -9, "right"), "qkelly": (4, 6, "left"),
             "C8_brake+nifty_put": (-4, 8, "right"), "brake20": (-4, 5, "right"), "voltgt20": (-4, 3, "right"),
             "nifty_collar": (4, -6, "left"), "ss_put": (-4, 4, "right"), "del_exit": (4, -8, "left"),
             "bucket30": (4, 3, "left")}}


def fig_frontier(cfg):
    res = pd.read_csv(_t(cfg) / "hedge_results.csv")
    fig, axes = plt.subplots(1, 2, figsize=(DOUBLE, 3.3))
    show = {"stop_tr30": "Stop 30%", "brake20": "Brake", "voltgt20": "Vol target", "qkelly": "¼ Kelly",
            "bucket20": "Bucket 20%", "bucket30": "Bucket 30%", "nifty_put": "Nifty put", "nifty_collar": "Collar",
            "nifty_put_x1.5": "Put ×1.5", "ss_put": "Stock puts", "del_exit": "Deletion exit",
            "C7_stop+bucket20": "Stop+bucket", "C8_brake+nifty_put": "Brake+put"}
    grp = {"stop_tr30": 0, "brake20": 0, "voltgt20": 1, "qkelly": 1, "bucket20": 1, "bucket30": 1, "nifty_put": 2,
           "nifty_collar": 2, "nifty_put_x1.5": 2, "ss_put": 2, "del_exit": 3, "C7_stop+bucket20": 0,
           "C8_brake+nifty_put": 0}
    for ax, n, ttl in zip(axes, (1, 10), ("Single stock", "Ten-stock portfolio")):
        g = res[(res["sample"] == "full") & (res["T"] == 5) & (res["n"] == n)].set_index("strategy")
        b = g.loc["base"]
        ax.axhline(b["p50"] * 100, color=INK2, lw=0.8, ls="--")
        ax.axvline(0, color=GRID, lw=0.8)
        ax.text(6.3 if n == 1 else -5.8, b["p50"] * 100 + 0.6, "unhedged", color=INK2, fontsize=7,
                ha="right" if n == 1 else "left")
        for s, lab in show.items():
            r = g.loc[s]
            ax.scatter(r["d_g"] * 100, r["p50"] * 100, s=22, color=CAT[grp[s]], zorder=3)
            ax.scatter(r["d_g"] * 100, r["p50"] * 100, s=22, color=CAT[grp[s]], zorder=3)
            if n == 10 and s in CLUSTER10:
                continue
            dx, dy, ha = OFFS[n].get(s, (4, 2, "left"))
            ax.annotate(lab, (r["d_g"] * 100, r["p50"] * 100), xytext=(dx, dy), textcoords="offset points",
                        fontsize=6.5, color=INK, ha=ha)
        if n == 10:
            ax.annotate("Stops 30%, stop+bucket,\nbrake+put, ¼ Kelly", (-4.6, 0), xytext=(-3.9, 3.0), fontsize=6.5,
                        color=INK, ha="center", arrowprops=dict(arrowstyle="-", color=INK2, lw=0.6))
        ax.set_xlim(-6, 6.5)
        ax.set_ylim(-2, b["p50"] * 100 + 6)
        ax.set_title(ttl, fontsize=9, color=INK)
        ax.set_xlabel("Change in expected geometric return (pp a year)")
    axes[0].set_ylabel("P(wealth halves within 5 years), %")
    for i, lab in enumerate(["Exit rules", "Sizing / cash", "Options", "Index signal"]):
        axes[1].scatter([], [], color=CAT[i], s=22, label=lab)
    axes[1].legend(frameon=False, fontsize=7, loc="center right")
    fig.tight_layout()
    return save(fig, cfg, "fig_v5_frontier")


def make_all():
    cfg = load_config()
    style()
    out = [tab_hedges(cfg, 5, "v5_tab_hedges_5y", "tab:hedges"),
           tab_hedges(cfg, 1, "v5_tab_hedges_1y", "tab:hedges1y", main=False),
           tab_hedges(cfg, 10, "v5_tab_hedges_10y", "tab:hedges10y", main=False),
           tab_gaps(cfg)]
    from .latex import fit
    fit("v5_tab_gaps")
    out += fig_frontier(cfg)
    print("\n".join(out))


if __name__ == "__main__":
    make_all()
