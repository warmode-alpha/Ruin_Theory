"""v4 figures, same style and fixed palette as ruin.plots (validated: adjacent CVD dE >= 11.8).

fig_v4_size      P(ruin) by size class (point-in-time NSE market-cap rank), single stocks
fig_v4_vr        variance ratios: investable large-cap indices vs broad equal-weight portfolio
fig_v4_blocklen  bootstrap / empirical P(ruin) as the bootstrap block length grows
fig_v4_exits     distribution of 10-year terminal wealth by exit rule vs buying the index
fig_v4_forecast  out-of-sample forecasts: calibration in the large and timing by start date
Each figure is skipped (with a message) when its input table is not there yet.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..config import PROJECT_ROOT, load_config
from ..plots import BARRIER_LABEL, CAT, DOUBLE, GRID, INK, INK2, SEQ, pct, plt, save, style

BUCKETS = [("bucket_Large", "Large (rank 1-100)"), ("bucket_Mid", "Mid (101-250)"),
           ("bucket_Small", "Small (251-500)"), ("bucket_Micro", "Micro (501+)")]
SIZE_STYLE = {k: (CAT[i], m) for i, (k, m) in enumerate(zip([b for b, _ in BUCKETS], "s^Dv"))}


def fig_v4_size(cfg, tdir):
    f = tdir / "population_variants.csv"
    if not f.exists():
        return print("skip size figure: no", f.name)
    v = pd.read_csv(f)
    v = v[v["n"] == 1]
    fig, axes = plt.subplots(1, 3, figsize=(DOUBLE, 2.4))
    for ax, b in zip(axes, [0.5, 0.7, 0.9]):
        for key, lab in BUCKETS:
            g = v[(v["variant"] == key) & (v["barrier_loss"] == b)].sort_values("T")
            c, mk = SIZE_STYLE[key]
            ax.plot(g["T"], g["p_ruin"], color=c, marker=mk, label=lab)
        ax.set_xticks([1, 3, 5, 10], ["1y", "3y", "5y", "10y"])
        ax.set_title(BARRIER_LABEL[b], loc="left")
        ax.set_xlabel("Horizon")
        pct(ax)
        ax.set_ylim(bottom=0)
    axes[0].set_ylabel("P(ruin), single stock")
    for ax in axes:
        pct(ax, decimals=0)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=4, title="NSE market-cap rank at purchase", title_fontsize=6.5,
               bbox_to_anchor=(0.5, 1.12))
    fig.tight_layout()
    return save(fig, cfg, "fig_v4_size_class")


def fig_v4_vr(cfg, tdir):
    v = pd.read_csv(tdir / "variance_ratios_v4.csv")
    v = v[v["freq"] == "daily"]
    series = [("nifty50_tri", "Nifty 50 TRI", CAT[0], "s"), ("vw_top100", "Value-weighted, top 100", CAT[1], "^"),
              ("vw_eligible", "Value-weighted, all eligible", CAT[2], "D"),
              ("ew_eligible", "Equal-weighted, all eligible", CAT[3], "v"),
              ("median_stock", "Median single stock", CAT[4], "P")]
    fig, ax = plt.subplots(figsize=(DOUBLE * 0.6, 2.6))
    for key, lab, c, mk in series:
        g = v[v["series"] == key].sort_values("q")
        ax.plot(g["q"], g["VR"], color=c, marker=mk, label=lab)
        ax.annotate(f"{g['VR'].iloc[-1]:.2f}", (g["q"].iloc[-1], g["VR"].iloc[-1]), xytext=(4, 0),
                    textcoords="offset points", va="center", fontsize=6.5, color=INK2)
    ax.axhline(1, color=INK2, lw=0.8, ls="--")
    ax.set_xscale("log")
    ax.set_xticks([5, 21, 63, 252], ["1w", "1m", "3m", "1y"])
    ax.set_xlabel("Return horizon q")
    ax.set_ylabel("Variance ratio VR(q)\n(1 = i.i.d. daily returns)")
    ax.legend(loc="upper left")
    fig.tight_layout()
    return save(fig, cfg, "fig_v4_variance_ratios")


def fig_v4_blocklen(cfg, tdir):
    f = tdir / "block_length_experiment.csv"
    if not f.exists():
        return print("skip block-length figure: no", f.name)
    a = pd.read_csv(f)
    a = a[a["barrier_loss"] == 0.5]
    sizes = sorted(a["n"].unique())
    fig, axes = plt.subplots(1, len(sizes), figsize=(DOUBLE, 2.3), sharey=True)
    for ax, n in zip(np.atleast_1d(axes), sizes):
        for T in [1, 3, 5, 10]:
            g = a[(a["n"] == n) & (a["T"] == T)].sort_values("L")
            ax.plot(g["L"], g["ratio"], color=SEQ[T], marker="o", markersize=3.5, label=f"{T}y")
        ax.axhline(1, color=INK2, lw=0.8, ls="--")
        ax.set_xscale("log")
        ax.set_xticks([1, 5, 21, 63, 252], ["1d", "1w", "1m", "3m", "1y"])
        ax.xaxis.set_minor_locator(plt.NullLocator())
        ax.set_xlabel("Mean block length")
        ax.set_title(f"{n} stock{'s' if n > 1 else ''}, 50% loss", loc="left")
        ax.set_ylim(0, 1.25)
    np.atleast_1d(axes)[0].set_ylabel("Bootstrap / empirical P(ruin)\n(1 = unbiased)")
    np.atleast_1d(axes)[-1].legend(title="Horizon", loc="lower right", title_fontsize=7)
    fig.tight_layout()
    return save(fig, cfg, "fig_v4_block_length")


def fig_v4_exits(cfg, tdir, T=10, variant="nextopen_locks_nifty_cost"):
    e = pd.read_csv(tdir / "exit_rules_v4.csv")
    e = e[(e["T"] == T) & (e["variant"] == variant)].set_index("strategy")
    order = [("index_start", "Buy Nifty 50 TRI at start"), ("hold", "Hold stock"),
             ("fixed_50", "Fixed stop -50%"), ("fixed_30", "Fixed stop -30%"),
             ("trailing_50", "Trailing stop -50%"), ("trailing_30", "Trailing stop -30%")]
    fig, ax = plt.subplots(figsize=(DOUBLE * 0.62, 2.5))
    for i, (k, lab) in enumerate(order[::-1]):
        r = e.loc[k]
        ax.plot([r["p10"], r["p90"]], [i, i], color=GRID if k != "index_start" else INK2, lw=6,
                solid_capstyle="round", zorder=1)
        ax.plot([r["p25"], r["p75"]], [i, i], color=CAT[0], lw=6, solid_capstyle="round", zorder=2)
        ax.plot(r["median"], i, "o", color=INK, markersize=5, zorder=3)
        ax.plot(r["mean"], i, "|", color=CAT[1], markersize=10, mew=2, zorder=3)
        ax.annotate(f"med {r['median']:.2f}  CE(2) {r['ce2']:.2f}", (r["p90"], i), xytext=(6, 0),
                    textcoords="offset points", va="center", fontsize=6.3, color=INK2)
    ax.set_yticks(range(len(order)), [lab for _, lab in order[::-1]])
    ax.set_xscale("log")
    ax.set_xticks([0.1, 0.3, 1, 3, 10], ["0.1", "0.3", "1", "3", "10"])
    ax.set_xlim(0.05, 60)
    ax.set_xlabel(f"Wealth after {T} years (initial = 1, log scale)")
    ax.grid(axis="y", visible=False)
    from matplotlib.lines import Line2D
    h = [Line2D([], [], color=GRID, lw=6, label="10th-90th pct"), Line2D([], [], color=CAT[0], lw=6, label="25th-75th pct"),
         Line2D([], [], color=INK, marker="o", lw=0, label="Median"), Line2D([], [], color=CAT[1], marker="|", lw=0, mew=2,
                                                                          markersize=9, label="Mean")]
    ax.legend(handles=h, loc="lower center", bbox_to_anchor=(0.45, 1.0), ncol=4, fontsize=6.3, handlelength=1.5)
    fig.tight_layout()
    return save(fig, cfg, "fig_v4_exit_rules")


def fig_v4_forecast(cfg, tdir):
    f = tdir / "oos_forecast_per_start.csv"
    if not f.exists():
        return print("skip forecast figure: no", f.name)
    ps = pd.read_csv(f, parse_dates=["start_date"])
    cal = pd.read_csv(tdir / "oos_forecast_calibration.csv")
    cal = cal[cal["sample"] == "all"]
    fig, axes = plt.subplots(1, 2, figsize=(DOUBLE, 2.7), gridspec_kw={"width_ratios": [1, 1.25]})
    # left: calibration in the large
    ax = axes[0]
    cells = [(1, 1, 0.5), (1, 1, 0.7), (1, 1, 0.9), (1, 3, 0.7), (10, 1, 0.5), (10, 3, 0.5), (10, 3, 0.7)]
    meth = [("GBM0", "GBM, daily vol.", CAT[0], "o"), ("GBM0_q21", "GBM, monthly-return vol.", CAT[1], "s"),
            ("BOOT63", "Block bootstrap, L = 63", CAT[2], "D")]
    for k, (m, lab, c, mk) in enumerate(meth):
        y = []
        for n, T, b in cells:
            r = cal[(cal["n"] == n) & (cal["T"] == T) & (cal["barrier_loss"] == b) & (cal["method"] == m)]["ratio"]
            y.append(r.iloc[0] if len(r) else np.nan)
        ax.plot(np.arange(len(cells)) + (k - 1) * 0.18, y, mk, color=c, label=lab, markersize=4.5, lw=0)
    ax.axhline(1, color=INK2, lw=0.8, ls="--")
    ax.set_yscale("log")
    ax.set_yticks([0.03, 0.1, 0.3, 1, 3, 10], ["0.03", "0.1", "0.3", "1", "3", "10"])
    ax.set_xticks(range(len(cells)), [f"{'1 stock' if n == 1 else f'{n} st.'}\n{T}y, {int(b * 100)}%" for n, T, b in cells],
                  fontsize=6)
    ax.set_ylabel("Mean forecast / realised\n(1 = calibrated)")
    ax.set_title("Calibration in the large", loc="left")
    ax.legend(loc="upper left", fontsize=6)
    ax.grid(axis="x", visible=False)
    # right: timing, 10 stocks, 3 years, 50%
    ax = axes[1]
    g = ps[(ps["n"] == 10) & (ps["T"] == 3)].sort_values("start_date")
    ax.fill_between(g["start_date"], 0, g["hit_0.50"], color=GRID, step="mid", label="Realised", lw=0)
    ax.plot(g["start_date"], g["GBM0_0.50"], color=CAT[0], label="GBM, daily")
    ax.plot(g["start_date"], g["GBM0_q21_0.50"], color=CAT[1], label="GBM, monthly")
    ax.set_title("Ten stocks, 50% loss within 3 years, by start date", loc="left")
    ax.set_ylabel("P(ruin)")
    pct(ax, decimals=0)
    ax.set_ylim(0, None)
    ax.legend(loc="upper left", bbox_to_anchor=(0.17, 1.0), fontsize=6)
    fig.tight_layout()
    return save(fig, cfg, "fig_v4_forecast")


def make_all():
    cfg = load_config()
    style()
    tdir = PROJECT_ROOT / cfg.outputs["tables_dir"] / "v4"
    out = []
    for f in (fig_v4_size, fig_v4_vr, fig_v4_blocklen, fig_v4_exits, fig_v4_forecast):
        r = f(cfg, tdir)
        if r:
            out += r
    print("\n".join(out))
    return out


if __name__ == "__main__":
    make_all()
