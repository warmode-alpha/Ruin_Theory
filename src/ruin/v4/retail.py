"""Numbers and plain-language figures for the retail-investor note (paper/latex/retail.tex).

Run: ``python -m ruin.v4.retail``. Reads pipeline outputs only, plus the Nifty 50 TRI series:
  - first-passage and end-of-period probabilities for the Nifty 50 TRI itself, at the same
    monthly start dates and horizons as the stock results
  - exit-rule outcomes: means and medians, and the spread of the index outcome across start months
Writes outputs/tables/v4/retail_numbers.csv and outputs/figures/retail_*.pdf/.png. Figure labels
avoid technical terms (no P(ruin), first passage, CE or TRI).
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ..config import PROJECT_ROOT, load_config
from ..plots import CAT, GRID, INK, INK2, NEUTRAL

LOSS = {0.5: "falls to half", 0.7: "falls to 30%", 0.9: "falls to a tenth"}


def _style():
    plt.rcParams.update({"font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                         "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID, "legend.frameon": False,
                         "font.family": "DejaVu Sans"})


def index_first_passage(cfg, proc) -> pd.DataFrame:
    b = pd.read_parquet(proc / "benchmark_clean.parquet")["adj_close"].dropna()
    starts = sorted(pd.read_parquet(proc / "eligibility.parquet")["start_date"].unique())
    rows = []
    for T in cfg.ruin.horizons_years:
        H = cfg.ruin.horizon_days(T)
        hit = {bl: [] for bl in cfg.ruin.barrier_losses}
        end = {bl: [] for bl in cfg.ruin.barrier_losses}
        for s in starts:
            if s not in b.index:
                continue
            i0 = b.index.get_loc(s)
            if i0 + H > len(b) - 1:
                continue
            w = b.iloc[i0: i0 + H + 1].to_numpy() / b.iloc[i0]
            for bl in cfg.ruin.barrier_losses:
                hit[bl].append(w[1:].min() <= 1 - bl)
                end[bl].append(w[-1] <= 1 - bl)
        for bl in cfg.ruin.barrier_losses:
            rows.append({"what": "nifty50_index", "T": T, "barrier_loss": bl, "p_touch": np.mean(hit[bl]),
                         "p_end": np.mean(end[bl]), "n_starts": len(hit[bl])})
    return pd.DataFrame(rows)


def exit_summary(proc) -> pd.DataFrame:
    e = pd.read_parquet(proc / "v4_exits_per_start_nextopen_locks_nifty_cost.parquet")
    rows = []
    for (T, s), g in e.groupby(["T", "strategy"]):
        r = {"what": "exits", "T": T, "strategy": s, "mean": g["mean"].mean(), "median": g["median"].mean(),
             "p10": g["p10"].mean(), "p90": g["p90"].mean(), "n_starts": len(g)}
        if s == "index_start":   # one outcome per start month: report its spread across start months
            r.update(p10=g["median"].quantile(0.1), p90=g["median"].quantile(0.9), min=g["median"].min(),
                     max=g["median"].max(), p_below_1=(g["median"] < 1).mean())
        rows.append(r)
    return pd.DataFrame(rows)


def figures(cfg, nifty: pd.DataFrame, ex: pd.DataFrame):
    _style()
    tp = PROJECT_ROOT / cfg.outputs["tables_dir"] / "paper"
    fdir = PROJECT_ROOT / cfg.outputs["figures_dir"]
    pct = lambda x: float(str(x).split()[0])
    nif10 = nifty[(nifty["T"] == 10)].set_index("barrier_loss")["p_touch"] * 100

    # 1. company size
    s = pd.read_csv(tp / "v4_tab_size.csv")
    s = s[(s["Horizon"] == "10y") & (s["n"] == 1)].set_index("Loss")
    cls = ["Large", "Mid", "Small", "Micro"]
    lab = ["Largest 100", "Next 150", "Next 250", "All smaller"]
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    x = np.arange(4)
    for k, (loss, col) in enumerate([("50%", CAT[0]), ("90%", CAT[1])]):
        v = s.loc[loss, cls].astype(float).to_numpy()
        bars = ax.bar(x + (k - 0.5) * 0.38, v, 0.36, color=col,
                      label="Fell to half at some point" if loss == "50%" else "Fell to a tenth at some point")
        for r_, val in zip(bars, v):
            ax.text(r_.get_x() + r_.get_width() / 2, val + 1, f"{val:.0f}%", ha="center", fontsize=8, color=INK)
    ax.set_xticks(x, lab)
    ax.set_xlabel("Company size at the time of purchase (rank by market value)")
    ax.set_ylabel("Chance within 10 years")
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(decimals=0))
    ax.legend(loc="upper left")
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(fdir / f"retail_size.{ext}", dpi=200)
    plt.close(fig)

    # 2. number of stocks, with the index for comparison
    t = pd.read_csv(tp / "tab5_pruin_vs_size.csv")
    t = t[t["Horizon"] == "10y"].set_index("Loss")
    ns = [c for c in t.columns if c not in ("Loss", "Horizon")]
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    for loss, col, bl in [("50%", CAT[0], 0.5), ("70%", CAT[2], 0.7), ("90%", CAT[1], 0.9)]:
        ax.plot([int(n) for n in ns], t.loc[loss, ns].astype(float), marker="o", ms=4, lw=2, color=col,
                label=f"Portfolio {LOSS[bl]}")
    ax.axhline(nif10[0.5], color=NEUTRAL, ls="--", lw=1.5)
    ax.text(30, nif10[0.5] + 1.5, f"Nifty 50 index fund fell to half: {nif10[0.5]:.0f}%", ha="right", fontsize=8,
            color=INK2)
    ax.set_xscale("log")
    ax.set_xticks([1, 2, 3, 5, 10, 20, 30], ["1", "2", "3", "5", "10", "20", "30"])
    ax.set_xlabel("Number of stocks held (equal amounts)")
    ax.set_ylabel("Chance within 10 years")
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(decimals=0))
    ax.legend(loc="upper right")
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(fdir / f"retail_nstocks.{ext}", dpi=200)
    plt.close(fig)

    # 3. stop-losses vs the index (ten years)
    e = ex[(ex["T"] == 10)].set_index("strategy")
    order = [("hold", "Hold the stock"), ("fixed_30", "Sell after a 30% fall\nfrom the purchase price"),
             ("trailing_30", "Sell after a 30% fall\nfrom the highest price"), ("index_start", "Buy a Nifty 50\nindex fund instead")]
    fig, ax = plt.subplots(figsize=(6.4, 3.3))
    for i, (k, name) in enumerate(order):
        y = len(order) - 1 - i
        r = e.loc[k]
        ax.plot([r["p10"], r["p90"]], [y, y], color=GRID, lw=8, solid_capstyle="butt")
        ax.plot(r["median"], y, "o", color=CAT[0], ms=8, label="Typical result" if i == 0 else None)
        ax.plot(r["mean"], y, "D", color=CAT[1], ms=6, label="Average result" if i == 0 else None)
    ax.plot([], [], color=GRID, lw=8, label="Bad case to good case (worst and best 10%)")
    ax.set_yticks(range(len(order)), [n for _, n in order][::-1])
    ax.set_xscale("log")
    ax.set_xticks([0.1, 0.3, 1, 3, 10], ["0.1", "0.3", "1", "3", "10"])
    ax.axvline(1, color=INK2, lw=0.8)
    ax.set_xlabel("Value after 10 years of each rupee invested")
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", color=GRID)
    ax.legend(loc="lower center", bbox_to_anchor=(0.45, -0.52), ncol=3, fontsize=8)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(fdir / f"retail_exits.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)


def infographic(cfg, nifty: pd.DataFrame, ex: pd.DataFrame):
    """One-page summary graphic (A4 portrait) built from the same tables."""
    _style()
    tp = PROJECT_ROOT / cfg.outputs["tables_dir"] / "paper"
    fdir = PROJECT_ROOT / cfg.outputs["figures_dir"]
    t = pd.read_csv(tp / "tab5_pruin_vs_size.csv").set_index(["Loss", "Horizon"])
    s = pd.read_csv(tp / "v4_tab_size.csv")
    s = s[(s["Horizon"] == "10y") & (s["n"] == 1)].set_index("Loss")
    sv = pd.read_csv(tp / "v4_tab_survivor.csv")
    sv = sv[(sv["Horizon"] == "10y") & (sv["n"] == 1)].set_index("Loss")
    nif = nifty[nifty["T"] == 10].set_index("barrier_loss")["p_touch"] * 100
    e = ex[ex["T"] == 10].set_index("strategy")
    fig = plt.figure(figsize=(8.27, 11.69))
    fig.text(0.5, 0.955, "Buying a single stock in India: the ten-year odds", ha="center", fontsize=19, weight="bold", color=INK)
    fig.text(0.5, 0.93, "Every NSE-listed company, 2006-2026, including the 660 that stopped trading", ha="center",
             fontsize=10.5, color=INK2)

    def dots(ax, pct, title, colour):
        ax.set_axis_off()
        k = int(round(pct))
        for i in range(100):
            ax.add_patch(plt.Circle((i % 10, 9 - i // 10), 0.38, color=colour if i < k else GRID))
        ax.set_xlim(-0.6, 9.6); ax.set_ylim(-0.6, 9.6); ax.set_aspect("equal")
        ax.set_title(f"{pct:.0f} in 100\n{title}", fontsize=11, color=INK, pad=6)

    p1 = float(t.loc[("50%", "10y"), "1"]); p9 = float(t.loc[("90%", "10y"), "1"])
    dots(fig.add_axes([0.08, 0.63, 0.38, 0.24]), p1, "fell to half at some point", CAT[0])
    dots(fig.add_axes([0.54, 0.63, 0.38, 0.24]), p9, "fell to a tenth at some point", CAT[1])

    ax = fig.add_axes([0.36, 0.39, 0.56, 0.19])
    rows = [("Largest 100 companies", float(s.loc["50%", "Large"])), ("Companies ranked beyond 500", float(s.loc["50%", "Micro"])),
            ("10 stocks instead of 1", float(t.loc[("50%", "10y"), "10"])), ("Nifty 50 index fund", nif[0.5])]
    for i, (name, v) in enumerate(rows[::-1]):
        ax.barh(i, v, color=NEUTRAL if i == 0 else CAT[0], height=0.6)
        ax.text(v + 1, i, f"{v:.0f}%", va="center", fontsize=10, color=INK)
    ax.set_yticks(range(4), [r[0] for r in rows[::-1]], fontsize=10)
    ax.set_xlim(0, 100); ax.set_xticks([])
    ax.grid(False); ax.spines["bottom"].set_visible(False)
    fig.text(0.1, 0.6, "Chance of falling to half at some point within 10 years", fontsize=12, color=INK)

    fig.text(0.1, 0.32, "Today's winners hide the losers", fontsize=12, weight="bold", color=INK)
    fig.text(0.1, 0.295, f"Stocks in the Nifty 50 when bought: {float(sv.loc['90%', 'PIT Nifty 50']):.0f}% later fell to a tenth.  "
                         f"Stocks in today's Nifty 50: {float(sv.loc['90%', '2026 Nifty 50']):.0f}%.", fontsize=10, color=INK2)
    fig.text(0.1, 0.25, "Stop-losses did not beat the index", fontsize=12, weight="bold", color=INK)
    fig.text(0.1, 0.235, f"Typical value of Rs 1 after 10 years: hold the stock Rs {e.loc['hold', 'median']:.2f}, "
                         f"sell after a 30% fall from the peak Rs {e.loc['trailing_30', 'median']:.2f},\n"
                         f"Nifty 50 index fund Rs {e.loc['index_start', 'median']:.2f}. Holding the stock had the best average "
                         f"(Rs {e.loc['hold', 'mean']:.2f}) but the worst bad case.", fontsize=10, color=INK2, va="top")
    fig.text(0.1, 0.16, "Before you buy", fontsize=12, weight="bold", color=INK)
    for i, line in enumerate(["Could you live with this holding at half its value?",
                              "Hold at least 5 to 10 stocks, more if they are small companies.",
                              "Check how much the price has swung, and NSE's surveillance lists.",
                              "Never borrow against a single stock you cannot afford to see halve."]):
        fig.text(0.12, 0.135 - i * 0.022, "•  " + line, fontsize=10, color=INK2)
    fig.text(0.5, 0.03, "Source: A. Bengani, Masters Union (2026), from CMIE Prowess data. Education only, not investment advice.",
             ha="center", fontsize=8, color=INK2)
    fig.savefig(fdir / "retail_infographic.pdf")
    fig.savefig(fdir / "retail_infographic.png", dpi=150)
    plt.close(fig)


def main():
    cfg = load_config()
    proc = cfg.data.processed_dir
    tdir = PROJECT_ROOT / cfg.outputs["tables_dir"] / "v4"
    nifty = index_first_passage(cfg, proc)
    ex = exit_summary(proc)
    pd.concat([nifty, ex], ignore_index=True).to_csv(tdir / "retail_numbers.csv", index=False)
    figures(cfg, nifty, ex)
    infographic(cfg, nifty, ex)
    print(nifty.round(4).to_string())
    print(ex[ex["T"] == 10].round(3).to_string())


if __name__ == "__main__":
    main()
