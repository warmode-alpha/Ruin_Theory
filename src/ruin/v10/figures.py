"""v10 figures (PDF + PNG) for the framework note: paper/v10/figures/.
Fig 1 formula calibration (deciles and ratio by portfolio size); Fig 2 protection frontier.
Inputs: outputs/tables/v10/v10_{deciles,calibration,strategies}.csv only.
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from ..config import PROJECT_ROOT
from .framework import OUT

FIG = PROJECT_ROOT / "paper" / "v10" / "figures"
C = {1: "#257de0", 3: "#f47230", 5: "#00b894"}          # validated categorical slots 1-3
INK, MUTED, GRID = "#1f1f1f", "#6b6b6b", "#e7e7e7"
plt.rcParams.update({"font.size": 8, "axes.edgecolor": "#c2c2c2", "axes.labelcolor": INK, "xtick.color": MUTED,
                     "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "legend.frameon": False})


def fig_calibration():
    dec = pd.read_csv(OUT / "v10_deciles.csv")
    cal = pd.read_csv(OUT / "v10_calibration.csv")
    fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.8))
    a = ax[0]
    a.plot([0, 0.6], [0, 0.6], color="#c2c2c2", lw=1, ls="--", zorder=1)
    for T in (1, 3, 5):
        for per, face in (("2007-13", "white"), ("2014+", C[T])):
            g = cal[(cal["T"] == T) & (cal["period"] == per)]
            a.scatter(g["pred50_m"], g["real50"], s=26, color=face, edgecolor=C[T], lw=1.2, zorder=3,
                      label=f"{T} year" if per == "2014+" else None)
            if per == "2014+":
                for _, r in g[g.n.isin([1, 30])].iterrows():
                    a.annotate(f"n={int(r.n)}", (r.pred50_m, r.real50), xytext=(4, -3), textcoords="offset points",
                               fontsize=6, color=MUTED)
    a.set_xlabel("Predicted P(halve), mean of forecasts")
    a.set_ylabel("Realised P(halve)")
    a.set_xlim(0, 0.6), a.set_ylim(0, 0.6)
    a.legend(loc="upper left", title="filled: starts 2014+\nhollow: 2007-13", title_fontsize=6.5, fontsize=7)
    a.set_title("(a) Forecast vs realised, n = 1, 5, 10, 20, 30", fontsize=8, loc="left", color=INK)
    b = ax[1]
    c = cal[cal["period"] == "all"]
    b.axhline(1, color="#c2c2c2", lw=1, ls="--")
    for T, g in c.groupby("T"):
        b.plot(g["n"], g["ratio50_m"], "-o", color=C[T], lw=2, ms=4, mec="white", mew=1, label=f"{T} year")
    b.set_xscale("log"), b.set_xticks([1, 5, 10, 20, 30]), b.set_xticklabels(["1", "5", "10", "20", "30"])
    b.set_xlabel("Stocks in portfolio")
    b.set_ylabel("Realised / predicted P(halve)")
    b.set_ylim(0, 1.5)
    b.set_title("(b) Calibration ratio by portfolio size", fontsize=8, loc="left", color=INK)
    b.legend(loc="lower left")
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(FIG / f"fig1_calibration.{ext}", dpi=200)
    plt.close(fig)


def fig_frontier():
    """Dot plot: strategies (rows) x {P(halve 5y), geometric return}; all starts 2007-08 on;
    hollow = all eligible, filled = core_lv screen."""
    s = pd.read_csv(OUT / "v10_strategies.csv")
    s = s[(s["T"] == 5) & (s["sample"] == "full")]
    order = ["formula_stop", "stop", "formula", "bucket30", "hold"]      # bottom to top
    lab = {"hold": "Hold", "bucket30": "30% T-bill bucket", "formula": "Formula bucket (5%)", "stop": "Stop rule",
           "formula_stop": "Formula + stop"}
    fig, ax = plt.subplots(2, 2, figsize=(7.0, 3.6), sharey=True)
    for r, (n, cc) in enumerate(((1, "#257de0"), (10, "#f47230"))):
        for c, (col, xl) in enumerate((("r50", "P(wealth halves within 5 years), %"),
                                       ("geo", "Expected geometric return, % p.a."))):
            a = ax[r, c]
            for scr, face, off, nm in (("all", "white", 0.15, "All eligible"), ("core_lv", cc, -0.15, "Screened (core + low vol)")):
                g = s[(s.n == n) & (s.screen == scr)].set_index("strat").reindex(order)
                y = [i + off for i in range(len(order))]
                a.scatter(g[col] * 100, y, s=30, color=face, edgecolor=cc, lw=1.3, zorder=3, label=nm)
                for yy, v in zip(y, g[col] * 100):
                    a.annotate(f"{v:.1f}", (v, yy), xytext=(5, -2.5), textcoords="offset points", fontsize=5.8,
                               color=MUTED)
            a.set_yticks(range(len(order)))
            a.set_yticklabels([lab[o] for o in order])
            a.grid(axis="y", visible=False)
            if r == 1:
                a.set_xlabel(xl)
            if c == 0:
                a.set_title(f"{n} stock{'s' if n > 1 else ''}", fontsize=8, loc="left", color=INK)
                a.set_xlim(-2, max(50, a.get_xlim()[1]))
            if r == 0 and c == 1:
                a.legend(loc="lower left", fontsize=6.5)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(FIG / f"fig2_frontier.{ext}", dpi=200)
    plt.close(fig)


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    fig_calibration()
    fig_frontier()


if __name__ == "__main__":
    main()
