"""v8: India vs six markets, two-page observational summary (figures + figure data).

Reads only the v6 cross-market outputs (no re-run needed):
  outputs/tables/v6/xmarket_summary.csv     ruin by portfolio size, correlation, source, stop, regime
  outputs/tables/v6/xmarket_floor.csv       drift, vol, implied correlation, variance ratio, 30-stock floors
  outputs/tables/v6/hyp_quickstats.csv      variance ratios, autocorrelation, drawdown persistence
  outputs/tables/v6/hyp_sequence_tests.csv  block-reshuffle halving rates (L = block length in days)

Writes outputs/v8_compare/: fig1..fig3 (png+pdf), figure_data_*.csv, india_vs_market_table.csv.
Usage: python -m ruin.v8.compare_figures   (then python -m ruin.v8.compare_pdf)
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[3]
V6 = ROOT / "outputs" / "tables" / "v6"
OUT = ROOT / "outputs" / "v8_compare"

ORDER = ["india", "india_survivors", "brazil", "korea", "taiwan", "indonesia", "south_africa", "us"]
LABEL = {"india": "India", "india_survivors": "India (survivors only)", "brazil": "Brazil", "korea": "Korea",
         "taiwan": "Taiwan", "indonesia": "Indonesia", "south_africa": "South Africa", "us": "US"}
# fixed categorical order (validated reference palette); India = orange, survivors = same hue dashed
COLOR = {"india": "#f47230", "india_survivors": "#f47230", "brazil": "#257de0", "korea": "#00b894",
         "taiwan": "#f2a600", "indonesia": "#ee7fac", "south_africa": "#008a17", "us": "#6a4ce2"}
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
FOREIGN = ORDER[2:]

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "axes.edgecolor": INK2, "axes.labelcolor": INK,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
                     "legend.frameon": False})


def load():
    s = pd.read_csv(V6 / "xmarket_summary.csv").set_index("market")
    f = pd.read_csv(V6 / "xmarket_floor.csv").set_index("market")
    q = pd.read_csv(V6 / "hyp_quickstats.csv").set_index("market")
    t = pd.read_csv(V6 / "hyp_sequence_tests.csv").set_index("market")
    return s, f, q, t


def _save(fig, name):
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"{name}.{ext}", dpi=220, bbox_inches="tight")
    plt.close(fig)


def fig1_ruin_by_size(s):
    """5-year and 1-year P(halve) against number of stocks."""
    sizes = [1, 3, 5, 10, 20, 30]
    rows = []
    for m in ORDER:
        for n in sizes:
            rows.append({"market": m, "horizon": "5y", "n": n, "p_halve": s.loc[m, f"p50_5y_n{n}"]})
        for n in (1, 10):
            rows.append({"market": m, "horizon": "1y", "n": n, "p_halve": s.loc[m, f"p50_1y_n{n}"]})
    d = pd.DataFrame(rows)
    d.to_csv(OUT / "figure_data_fig1_ruin_by_size.csv", index=False)

    fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 3.3), gridspec_kw={"width_ratios": [2.1, 1]})
    for m in ORDER[::-1]:
        x = d[(d.market == m) & (d.horizon == "5y")]
        india = m.startswith("india")
        a.plot(x.n, 100 * x.p_halve, color=COLOR[m], lw=2.4 if m == "india" else 1.6,
               ls="--" if m == "india_survivors" else "-", marker="o", ms=3.5 if india else 2.5,
               zorder=3 if india else 2, label=LABEL[m])
    # direct labels at n = 30, nudged apart
    ends = sorted(((100 * s.loc[m, "p50_5y_n30"], m) for m in ORDER), key=lambda z: z[0])
    ys, last = [], -9
    for y, m in ends:
        y2 = max(y, last + 2.4)
        ys.append((y2, y, m)); last = y2
    for y2, y, m in ys:
        a.annotate(LABEL[m].replace(" (survivors only)", " surv."), (30, y), (31.2, y2), fontsize=6.5, color=INK,
                   va="center", annotation_clip=False)
    a.set_xlim(0, 30); a.set_xticks([1, 3, 5, 10, 20, 30]); a.set_ylim(0, 55)
    a.set_xlabel("Stocks in equal-weight buy-and-hold portfolio")
    a.set_ylabel("P(wealth halves within 5 years), %")
    a.set_title("(a) Five-year ruin by portfolio size", loc="left", fontsize=8.5, color=INK)

    # (b) 1-year: grouped dots, n=1 and n=10
    for i, m in enumerate(ORDER):
        for j, n in enumerate((1, 10)):
            v = 100 * s.loc[m, f"p50_1y_n{n}"]
            b.scatter(v, i, s=26, marker="o" if n == 1 else "s", zorder=3,
                      facecolor=COLOR[m] if m != "india_survivors" else "white", edgecolor=COLOR[m], lw=1.2)
        b.plot([100 * s.loc[m, "p50_1y_n10"], 100 * s.loc[m, "p50_1y_n1"]], [i, i], color=GRID, lw=2, zorder=1)
    b.set_yticks(range(len(ORDER))); b.set_yticklabels([LABEL[m].replace(" (survivors only)", " (surv.)") for m in ORDER])
    b.invert_yaxis(); b.grid(axis="y", visible=False)
    b.set_xlabel("P(halves within 1 year), %")
    b.set_title("(b) One-year ruin:  ● 1 stock  ■ 10 stocks", loc="left", fontsize=8.5, color=INK)
    fig.tight_layout(w_pad=4.5)
    _save(fig, "fig1_ruin_by_size")
    return d


METRICS = [  # (column source, key, label, scale, fmt)
    ("f", "stock_vol_ann", "Avg single-stock volatility, % p.a.", 100, "{:.0f}"),
    ("f", "port_vol_ann", "Equal-weight market volatility, % p.a.", 100, "{:.0f}"),
    ("f", "drift_ann", "Equal-weight market drift, % p.a.", 100, "{:.0f}"),
    ("f", "implied_corr", "Implied avg pairwise correlation", 1, "{:.2f}"),
    ("s", "corr_calm", "Avg correlation, calm quarters", 1, "{:.2f}"),
    ("s", "corr_crash", "Avg correlation, index ≥20% down", 1, "{:.2f}"),
    ("q", "vr1m", "Variance ratio, 1 month (daily base)", 1, "{:.2f}"),
    ("q", "vr3m", "Variance ratio, 3 months", 1, "{:.2f}"),
    ("q", "vr1y", "Variance ratio, 1 year", 1, "{:.2f}"),
    ("q", "ew_maxdd", "Max drawdown, equal-weight market, %", 100, "{:.0f}"),
    ("q", "frac_below30", "Time spent >30% below peak, %", 100, "{:.0f}"),
    ("q", "longest_below30_days", "Longest spell >30% below peak, days", 1, "{:.0f}"),
]


def fig2_variability(s, f, q):
    """Strip per metric: six foreign markets as dots, India as the highlighted marker."""
    src = {"s": s, "f": f, "q": q}
    rows = []
    for k, col, lab, sc, _ in METRICS:
        for m in ORDER:
            t = src[k]
            if m in t.index:
                rows.append({"metric": col, "label": lab, "market": m, "value": t.loc[m, col] * sc})
    d = pd.DataFrame(rows)
    d.to_csv(OUT / "figure_data_fig2_variability.csv", index=False)

    fig, axs = plt.subplots(len(METRICS), 1, figsize=(7.2, 0.33 * len(METRICS) + 0.45))
    for ax, (k, col, lab, sc, fmt) in zip(axs, METRICS):
        x = d[d.metric == col].set_index("market")["value"]
        lo, hi = x.min(), x.max(); pad = 0.08 * (hi - lo or 1)
        ax.set_xlim(lo - pad, hi + pad); ax.set_ylim(-1, 1)
        ax.axhline(0, color=GRID, lw=1.5, zorder=0)
        for m in FOREIGN:
            ax.scatter(x[m], 0, s=30, color=COLOR[m], edgecolor="white", lw=0.8, zorder=2)
        if "india_survivors" in x:
            ax.scatter(x["india_survivors"], 0, s=46, facecolor="white", edgecolor=COLOR["india"], lw=1.4, zorder=3)
        ax.scatter(x["india"], 0, s=70, marker="D", color=COLOR["india"], edgecolor="white", lw=0.8, zorder=4)
        ax.annotate(fmt.format(x["india"]), (x["india"], 0), (0, 7), textcoords="offset points", ha="center",
                    fontsize=6.5, color=INK, fontweight="bold")
        ax.set_yticks([]); ax.grid(False)
        ax.spines["left"].set_visible(False); ax.spines["bottom"].set_visible(False)
        ax.tick_params(axis="x", length=0, labelsize=6.5, pad=1)
        ax.text(-0.01, 0, lab, transform=ax.get_yaxis_transform(), ha="right", va="center", fontsize=7.2, color=INK)
    from matplotlib.lines import Line2D
    h = [Line2D([], [], marker="D", ls="", color=COLOR["india"], ms=7, label="India")]
    if "india_survivors" in d.market.values:
        h.append(Line2D([], [], marker="o", ls="", mfc="white", mec=COLOR["india"], ms=6, label="India (survivors)"))
    h += [Line2D([], [], marker="o", ls="", color=COLOR[m], ms=5.5, label=LABEL[m]) for m in FOREIGN]
    fig.legend(handles=h, ncol=8, loc="upper center", bbox_to_anchor=(0.5, 1.0), fontsize=6.5,
               handletextpad=0.2, columnspacing=0.9)
    fig.subplots_adjust(left=0.37, right=0.98, top=0.93, bottom=0.02, hspace=1.05)
    _save(fig, "fig2_variability")
    return d


def fig3_sequence(t):
    """Halving rate of the equal-weight market after reshuffling returns in blocks of L trading days."""
    Ls = [1, 5, 21, 63, 252, 504]
    rows = [{"market": m, "block_days": L, "p_halve_5y": t.loc[m, f"L{L}"]} for m in t.index for L in Ls]
    rows += [{"market": m, "block_days": "actual", "p_halve_5y": t.loc[m, "actual"]} for m in t.index]
    d = pd.DataFrame(rows)
    d.to_csv(OUT / "figure_data_fig3_sequence.csv", index=False)

    fig, ax = plt.subplots(figsize=(3.5, 2.5))
    xs = list(range(len(Ls))) + [len(Ls) + 0.6]
    for m in [x for x in ORDER if x in t.index][::-1]:
        y = [100 * t.loc[m, f"L{L}"] for L in Ls] + [100 * t.loc[m, "actual"]]
        ax.plot(xs[:-1], y[:-1], color=COLOR[m], lw=2.4 if m == "india" else 1.3, marker="o", ms=2.5,
                zorder=3 if m == "india" else 2)
        ax.scatter(xs[-1], y[-1], color=COLOR[m], s=36 if m == "india" else 18, marker="D" if m == "india" else "o",
                   zorder=3)
    ax.annotate("India", (xs[-1], 100 * t.loc["india", "actual"]), (-8, 0), textcoords="offset points",
                fontsize=7, va="center", ha="right", color=INK)
    ax.set_xticks(xs); ax.set_xticklabels(["1d", "1w", "1m", "3m", "1y", "2y", "Actual"])
    ax.set_xlabel("Returns reshuffled in blocks of")
    ax.set_ylabel("Equal-weight market, P(halve 5y), %")
    ax.set_title("(a) Reshuffled vs actual return order", loc="left", fontsize=8, color=INK)
    fig.tight_layout()
    _save(fig, "fig3_sequence")
    return d


def fig4_floor(f):
    """30-stock five-year halving rate by universe."""
    cols = [("floor30_all", "All eligible"), ("floor30_top100", "100 most traded"),
            ("floor30_lowvol", "Less volatile half"), ("floor30_exgfc", "Starts ex 2007-09")]
    d = f[[c for c, _ in cols]].reset_index().melt("market", var_name="universe", value_name="p_halve_5y_n30")
    d.to_csv(OUT / "figure_data_fig4_floor.csv", index=False)

    fig, ax = plt.subplots(figsize=(3.5, 2.5))
    mk = [m for m in ORDER if m in f.index]
    for i, (c, lab) in enumerate(cols):
        for m in mk:
            v = 100 * f.loc[m, c]
            ax.scatter(v, i, s=60 if m == "india" else 22, marker="D" if m == "india" else "o", color=COLOR[m],
                       edgecolor="white", lw=0.7, zorder=4 if m == "india" else 2)
    ax.set_yticks(range(len(cols))); ax.set_yticklabels([l for _, l in cols]); ax.invert_yaxis()
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("30 stocks, P(halve 5y), %")
    ax.set_title("(b) The 30-stock floor by universe", loc="left", fontsize=8, color=INK)
    fig.tight_layout()
    _save(fig, "fig4_floor")
    return d


def table(s, f, q):
    """India minus each market on the headline statistics."""
    keys = [("p50_5y_n1", s, 100), ("p50_5y_n10", s, 100), ("p50_5y_n30", s, 100), ("p50_5y_ew_all", s, 100),
            ("p50_5y_index", s, 100), ("stock_vol_ann", f, 100), ("vr1m", q, 1), ("frac_below30", q, 100)]
    rows = []
    for m in ORDER:
        r = {"market": m}
        for k, t, sc in keys:
            r[k] = t.loc[m, k] * sc if m in t.index else float("nan")
        rows.append(r)
    d = pd.DataFrame(rows).set_index("market")
    d.to_csv(OUT / "india_vs_market_table.csv")
    return d


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    s, f, q, t = load()
    fig1_ruin_by_size(s); fig2_variability(s, f, q); fig3_sequence(t); fig4_floor(f); table(s, f, q)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
