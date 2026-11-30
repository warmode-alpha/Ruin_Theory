"""Phase 6: publication figures (PNG 300 dpi + PDF), one consistent style.

Style rules (from the dataviz method, applied to static print figures):
* categorical hues assigned in a FIXED order per entity (a model or a size keeps
  its colour in every figure). Validated palette: adjacent CVD dE >= 11.8 and
  normal-vision dE >= 20.5. Four slots sit below 3:1 contrast on white, so every
  series also carries a distinct marker and is direct-labelled where it fits
  (relief rule), and all values are in the CSV/LaTeX tables.
* ordered magnitudes (horizons 1/3/5/10y) use ONE hue light->dark (sequential blue).
* thin marks (2 px lines, >= 8 px markers), recessive grid/axes, one y-axis per panel,
  no dual axes; text in neutral inks, never the series colour.
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from .config import PROJECT_ROOT, Config  # noqa: E402

# ---- palette (reference instance, light surface) ---------------------------
CAT = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
SEQ = {1: "#84b9f3", 3: "#338ced", 5: "#1b64be", 10: "#0e3d7e"}       # ordinal horizon ramp
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
NEUTRAL = "#8a8a8a"
MODEL_STYLE = {          # entity -> fixed slot + marker
    "Empirical":         (INK, "o"),
    "GBM (closed form)": (CAT[0], "s"),
    "Student-t":         (CAT[1], "^"),
    "GARCH(1,1)":        (CAT[2], "D"),
    "Merton (MLE)":      (CAT[3], "v"),
    "Merton (rare-crash)": (CAT[4], "P"),
    "Block bootstrap":   (CAT[5], "X"),
}
MODEL_NAMES = {"gbm_cf_disc": "GBM (closed form)", "student_t_mc": "Student-t", "garch_mc": "GARCH(1,1)",
               "merton_mc": "Merton (MLE)", "merton_thr_mc": "Merton (rare-crash)",
               "bootstrap_mc": "Block bootstrap"}
BARRIER_LABEL = {0.5: "50% loss", 0.7: "70% loss", 0.9: "90% loss"}
SINGLE, DOUBLE = 3.5, 7.2          # inches: one-column / two-column widths
SHOW_TITLES = False                # headline titles inside images; off for the paper (captions carry them)


def _headline(obj, text, **kw):
    """Figure/axes headline, drawn only when config outputs.figure_titles is true."""
    if not SHOW_TITLES:
        return
    (obj.suptitle if hasattr(obj, "suptitle") else obj.set_title)(text, **kw)


def style():
    import logging
    logging.getLogger("fontTools").setLevel(logging.WARNING)
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8,
        "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7, "legend.frameon": False,
        "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
        "text.color": INK, "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
        "lines.linewidth": 1.5, "lines.markersize": 4.5, "savefig.bbox": "tight",
        "savefig.pad_inches": 0.03, "figure.dpi": 100, "pdf.fonttype": 42,
    })


def save(fig, cfg: Config, name: str):
    out = PROJECT_ROOT / cfg.outputs["figures_dir"]
    out.mkdir(parents=True, exist_ok=True)
    for ext in cfg.outputs["figure_formats"]:
        fig.savefig(out / f"{name}.{ext}", dpi=cfg.outputs["figure_dpi"])
    plt.close(fig)
    return [str(out / f"{name}.{e}") for e in cfg.outputs["figure_formats"]]


def pct(ax, axis="y", decimals=None):
    """Percent axis; decimals=None lets matplotlib choose enough decimals for the tick step,
    so a 2.5% step is never shown as a rounded '2%'."""
    from matplotlib.ticker import PercentFormatter
    (ax.yaxis if axis == "y" else ax.xaxis).set_major_formatter(PercentFormatter(xmax=1, decimals=decimals))


# ---------------------------------------------------------------------------
def fig_pruin_vs_size(cfg, tdir):
    """P(ruin) vs number of stocks; one panel per barrier, one line per horizon."""
    s = pd.read_csv(tdir / "pruin_vs_portfolio_size.csv").set_index(["barrier_loss", "T"])
    sizes = [int(float(c)) for c in s.columns]
    fig, axes = plt.subplots(1, 3, figsize=(DOUBLE, 2.4), sharex=True)
    for ax, b in zip(axes, [0.5, 0.7, 0.9]):
        for T in [1, 3, 5, 10]:
            y = s.loc[(b, T)].to_numpy()
            ax.plot(sizes, y, color=SEQ[T], marker="o", markersize=3.5, label=f"{T}y")
        ax.set_xscale("log")
        ax.set_xticks([1, 2, 3, 5, 10, 20, 30])
        ax.set_xticklabels(["1", "2", "3", "5", "10", "20", "30"])
        ax.set_title(BARRIER_LABEL[b], loc="left")
        ax.set_xlabel("Stocks in portfolio (equal weight)")
        pct(ax)
        ax.set_ylim(bottom=0)
    axes[0].set_ylabel("P(ruin) within horizon")
    axes[2].legend(title="Horizon", loc="upper right", title_fontsize=7)
    _headline(fig, "Empirical probability of ruin falls steeply with the first few stocks",
                 x=0.01, ha="left", fontsize=9, fontweight="bold")
    fig.tight_layout()
    return save(fig, cfg, "fig1_pruin_vs_portfolio_size")


def fig_first_passage_vs_terminal(cfg, tdir):
    e = pd.read_csv(tdir / "empirical_pruin.csv")
    fig, axes = plt.subplots(1, 2, figsize=(DOUBLE, 2.4), sharey=False)
    for ax, n in zip(axes, [1, 10]):
        d = e[(e["barrier_loss"] == 0.5) & (e["n"] == n)].sort_values("T")
        x = np.arange(len(d))
        w = 0.36
        ci = 1.96 * d["se_hac"].to_numpy()
        lo = np.minimum(ci, d["p_ruin"].to_numpy())             # interval truncated at 0
        b1 = ax.bar(x - w / 2 - 0.01, d["p_ruin"], w, color=CAT[0], label="Touched barrier (first passage)",
                    yerr=[lo, ci], error_kw={"elinewidth": 0.8, "ecolor": INK2, "capsize": 2})
        b2 = ax.bar(x + w / 2 + 0.01, d["p_terminal"], w, color=CAT[1], label="Below barrier at horizon end")
        top = (d["p_ruin"] + ci).max()
        ax.set_ylim(0, top * 1.08)
        for r_, v in zip(b2, d["p_terminal"]):
            ax.text(r_.get_x() + r_.get_width() / 2, v + 0.01 * top, f"{v * 100:.1f}", ha="center",
                    va="bottom", fontsize=6, color=INK2)
        ax.set_xticks(x, [f"{t}y" for t in d["T"]])
        ax.set_xlabel("Horizon")
        ax.set_title(f"{'Single stock' if n == 1 else '10-stock portfolio'}, 50% loss barrier", loc="left")
        pct(ax)
    axes[0].set_ylabel("Probability")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.04))
    _headline(fig, "Ending-value measures miss most ruin events (whiskers: 95% Newey-West CI; labels: end-of-horizon %)",
                 x=0.01, ha="left", fontsize=9, fontweight="bold")
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    return save(fig, cfg, "fig2_first_passage_vs_terminal")


def fig_model_vs_empirical(cfg, tdir):
    """Absolute P(ruin): empirical (with CI) vs models, by horizon; panels = size x barrier."""
    r = pd.read_csv(tdir / "compare_model_vs_empirical.csv")
    models = ["gbm_cf_disc", "student_t_mc", "garch_mc", "merton_mc", "merton_thr_mc", "bootstrap_mc"]
    panels = [(0.5, 1), (0.5, 10), (0.7, 1), (0.7, 3)]
    fig, axes = plt.subplots(1, 4, figsize=(DOUBLE, 2.5))
    Ts = [1, 3, 5, 10]
    for ax, (b, n) in zip(axes, panels):
        d = r[(r["barrier_loss"] == b) & (r["n"] == n)]
        emp = d.drop_duplicates("T").set_index("T").loc[Ts]
        x = np.arange(len(Ts))
        ax.fill_between(x, np.maximum(emp["p_emp"] - 1.96 * emp["se_emp"], 0), emp["p_emp"] + 1.96 * emp["se_emp"],
                        color=GRID, lw=0, label="Empirical 95% CI")
        c, mk = MODEL_STYLE["Empirical"]
        ax.plot(x, emp["p_emp"], color=c, marker=mk, lw=2, label="Empirical", zorder=5)
        for m in models:
            mm = d[d["model"] == m].set_index("T").loc[Ts]
            c, mk = MODEL_STYLE[MODEL_NAMES[m]]
            ax.plot(x, mm["p_model"], color=c, marker=mk, lw=1.2, label=MODEL_NAMES[m])
        ax.set_xticks(x, [f"{t}y" for t in Ts])
        ax.set_title(f"{'1 stock' if n == 1 else f'{n} stocks'}, {BARRIER_LABEL[b]}", loc="left")
        ax.set_xlabel("Horizon")
        pct(ax)
        ax.set_ylim(bottom=0)
    axes[0].set_ylabel("P(ruin)")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=8, bbox_to_anchor=(0.5, -0.06), fontsize=6.5)
    _headline(fig, "Parametric models understate ruin; the gap is largest for diversified portfolios",
                 x=0.01, ha="left", fontsize=9, fontweight="bold")
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    return save(fig, cfg, "fig3_model_vs_empirical")


def fig_ratio_by_size(cfg, tdir):
    """Model / empirical ratio vs portfolio size (50% barrier), log scale, per horizon."""
    r = pd.read_csv(tdir / "compare_model_vs_empirical.csv")
    models = ["gbm_cf_disc", "student_t_mc", "garch_mc", "merton_thr_mc", "bootstrap_mc"]
    fig, axes = plt.subplots(1, 4, figsize=(DOUBLE, 2.4), sharey=True)
    sizes = [1, 3, 5, 10]
    for ax, T in zip(axes, [1, 3, 5, 10]):
        d = r[(r["barrier_loss"] == 0.5) & (r["T"] == T)]
        for m in models:
            mm = d[d["model"] == m].set_index("n").loc[sizes]
            c, mk = MODEL_STYLE[MODEL_NAMES[m]]
            ax.plot(sizes, mm["ratio"], color=c, marker=mk, label=MODEL_NAMES[m])
            if m in ("gbm_cf_disc", "bootstrap_mc"):
                ax.fill_between(sizes, mm["ratio_lo"], mm["ratio_hi"], color=c, alpha=0.12, lw=0)
        ax.axhline(1, color=INK2, lw=0.8, ls="--")
        ax.set_yscale("log")
        ax.set_ylim(0.004, 3)
        ax.set_yticks([0.01, 0.03, 0.1, 0.3, 1, 3], ["0.01", "0.03", "0.1", "0.3", "1", "3"])
        ax.minorticks_off()
        ax.set_xticks(sizes)
        ax.set_title(f"{T}-year horizon", loc="left")
        ax.set_xlabel("Stocks in portfolio")
    axes[0].set_ylabel("Model / empirical P(ruin)\n(log scale; 1 = unbiased)")
    axes[0].annotate("unbiased", (10, 1), xytext=(-2, 2), textcoords="offset points", ha="right",
                     fontsize=6.5, color=INK2)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=5, bbox_to_anchor=(0.5, -0.06), fontsize=6.5)
    _headline(fig, "Model underestimation grows with diversification (50% barrier; shaded: 95% CI)",
                 x=0.01, ha="left", fontsize=9, fontweight="bold")
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    return save(fig, cfg, "fig4_ratio_by_portfolio_size")


def fig_spearman(cfg, tdir):
    """Heatmap: Spearman rho of risk measures with empirical P(ruin)."""
    g = pd.read_csv(tdir / "spearman_grid.csv").set_index(["barrier_loss", "T"])
    cols = ["SD", "Beta", "VaR95", "CVaR95", "MaxDD", "GBM_P(ruin)"]
    lab = ["SD", "Beta", "VaR 95%", "CVaR 95%", "Max drawdown", "GBM P(ruin)"]
    M = g[cols].to_numpy()
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list("seqblue", ["#f4f8fe", "#9dc8f7", "#338ced", "#1757ac", "#0e3d7e"])
    fig, ax = plt.subplots(figsize=(SINGLE + 0.6, 3.4))
    im = ax.imshow(M, cmap=cmap, vmin=0, vmax=1, aspect="auto")
    ax.grid(False)
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", fontsize=6.5,
                    color="white" if M[i, j] > 0.55 else INK)
    ax.set_xticks(range(len(cols)), lab, rotation=35, ha="right")
    ax.set_yticks(range(len(g)), [f"{BARRIER_LABEL[b]}, {T}y" for b, T in g.index])
    for y in (3.5, 7.5):
        ax.axhline(y, color="white", lw=2)
    ax.axvline(4.5, color="white", lw=2)
    cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
    cb.set_label("Spearman rho with empirical P(ruin)", fontsize=7)
    cb.outline.set_visible(False)
    _headline(ax, "Traditional risk measures rank catastrophic-loss\nstocks poorly; beta is weakest", loc="left",
                 fontweight="bold")
    return save(fig, cfg, "fig5_spearman_risk_measures")


def fig_diagnostics(cfg, tdir):
    vr = pd.read_csv(tdir / "diag_variance_ratios.csv")
    ac = pd.read_csv(tdir / "diag_monthly_avg_correlation.csv", index_col=0, parse_dates=True).iloc[:, 0]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(DOUBLE, 2.4), gridspec_kw={"width_ratios": [1, 1.7]})
    for col, lab, (c, mk) in [("VR_equal_weight_market", "Equal-weight market portfolio", (CAT[0], "s")),
                              ("VR_stock_median", "Median single stock", (CAT[1], "^"))]:
        a1.plot(vr["q_days"], vr[col], color=c, marker=mk, label=lab)
        a1.annotate(f"{vr[col].iloc[-1]:.2f}", (vr["q_days"].iloc[-1], vr[col].iloc[-1]), xytext=(4, 0),
                    textcoords="offset points", va="center", fontsize=6.5, color=INK2)
    a1.axhline(1, color=INK2, lw=0.8, ls="--")
    a1.set_xscale("log")
    a1.set_xticks([5, 21, 63, 252], ["1w", "1m", "3m", "1y"])
    a1.set_xlabel("Return horizon q")
    a1.set_ylabel("Variance ratio VR(q)\n(1 = i.i.d. daily returns)")
    a1.set_title("(a) Variance ratio by return horizon", loc="left")
    a1.legend(loc="lower right", bbox_to_anchor=(1, 0.1))
    a2.plot(ac.index, ac.values, color=CAT[0], lw=1.2)
    for (s, e, lab) in [("2008-01-01", "2009-03-31", "GFC"), ("2020-02-01", "2020-04-30", "Covid")]:
        a2.axvspan(pd.Timestamp(s), pd.Timestamp(e), color=GRID, lw=0, zorder=0)
        a2.annotate(lab, (pd.Timestamp(s), 0.58), fontsize=6.5, color=INK2)
    a2.axhline(ac.mean(), color=INK2, lw=0.8, ls="--")
    a2.text(pd.Timestamp("2012-06-01"), 0.565, f"dashed: mean {ac.mean():.2f}", fontsize=6.5, color=INK2)
    a2.set_ylim(0, 0.62)
    a2.set_ylabel("Average pairwise correlation\n(daily returns, by month)")
    a2.set_title("(b) Average pairwise correlation by month", loc="left")
    _headline(fig, "Why diversified ruin is underestimated by i.i.d. daily models", x=0.01, ha="left",
                 fontsize=9, fontweight="bold")
    fig.tight_layout()
    return save(fig, cfg, "fig6_diagnostics_dependence")


def fig_by_start_year(cfg):
    s = pd.read_parquet(cfg.data.processed_dir / "empirical_per_start.parquet")
    s = s[(s["barrier_loss"] == 0.5) & (s["T"] == 1)]
    s["year"] = s["start_date"].dt.year
    g = s.groupby(["year", "n"])["p"].mean().unstack("n")
    fig, ax = plt.subplots(figsize=(DOUBLE, 2.2))
    for n, (c, mk) in zip([1, 3, 10], [(CAT[0], "s"), (CAT[1], "^"), (CAT[2], "D")]):
        ax.plot(g.index, g[n], color=c, marker=mk, label=f"{n} stock{'s' if n > 1 else ''}")
    ax.annotate("2008 starts", (2008, g.loc[2008, 1]), xytext=(6, 0), textcoords="offset points",
                fontsize=6.5, color=INK2, va="center")
    ax.set_xticks(g.index[::2])
    ax.set_xlabel("Start year (monthly start dates averaged within year)")
    ax.set_ylabel("P(50% loss within 1 year)")
    pct(ax)
    ax.legend(loc="upper right")
    _headline(ax, "Single-stock ruin occurs in every period; diversified ruin is concentrated in crisis start "
                 "dates", loc="left", fontweight="bold", fontsize=9)
    return save(fig, cfg, "fig7_pruin_by_start_year")


def fig_universe(cfg, tdir):
    e = pd.read_csv(PROJECT_ROOT / "data/reference/eligibility_by_year.csv")
    fig, ax = plt.subplots(figsize=(SINGLE, 2.1))
    ax.plot(e["year"], e["listed"], color=CAT[0], marker="s", label="With prices")
    ax.plot(e["year"], e["eligible"], color=CAT[1], marker="^", label="Liquidity-eligible")
    ax.annotate("first eligible start Mar-2006\n(1-year liquidity look-back)", (2005, 0), xytext=(2015.5, 120),
                fontsize=6, color=INK2, arrowprops={"arrowstyle": "-", "color": INK2, "lw": 0.6})
    ax.set_ylabel("Stocks per start date")
    ax.set_ylim(0, 1.08 * e[["listed", "eligible"]].to_numpy().max())
    ax.legend(loc="upper left")
    _headline(ax, "Stocks with prices and liquidity-eligible stocks", loc="left", fontweight="bold")
    return save(fig, cfg, "figA1_universe_over_time")


def fig_oos_quintiles(cfg, tdir):
    """P(ruin) by out-of-sample VaR95 quintile, 50% and 70% barriers, by horizon."""
    q = pd.read_csv(tdir / "oos_indicator_quintiles.csv")
    q = q[q["indicator"] == "VaR95"]
    fig, axes = plt.subplots(1, 2, figsize=(DOUBLE, 2.4), sharey=False)
    for ax, b in zip(axes, [0.5, 0.7]):
        for T in [1, 3, 5, 10]:
            r = q[(q["barrier_loss"] == b) & (q["T"] == T)].iloc[0]
            ax.plot(range(1, 6), [r[f"Q{k}"] for k in range(1, 6)], color=SEQ[T], marker="o",
                    markersize=3.5, label=f"{T}y")
        ax.set_xticks(range(1, 6), ["Q1\n(lowest)", "Q2", "Q3", "Q4", "Q5\n(highest)"])
        ax.set_xlabel("Trailing 1-year VaR95 quintile at purchase")
        ax.set_title(BARRIER_LABEL[b], loc="left")
        pct(ax)
        ax.set_ylim(bottom=0)
    axes[0].set_ylabel("P(ruin) after purchase")
    axes[1].legend(title="Horizon", loc="upper left", title_fontsize=7)
    fig.tight_layout()
    return save(fig, cfg, "fig8_oos_var_quintiles")


def make_all(cfg: Config) -> list[str]:
    global SHOW_TITLES
    SHOW_TITLES = bool(cfg.outputs.get("figure_titles", False))
    style()
    tdir = PROJECT_ROOT / cfg.outputs["tables_dir"]
    files = []
    for f in [fig_pruin_vs_size, fig_first_passage_vs_terminal, fig_model_vs_empirical, fig_ratio_by_size,
              fig_spearman, fig_diagnostics, fig_universe, fig_oos_quintiles]:
        files += f(cfg, tdir)
    files += fig_by_start_year(cfg)
    return files
