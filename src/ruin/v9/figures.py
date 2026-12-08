"""v9 figures.  Figures 1-4 reuse the v8 functions (same data, same style) written to paper/v9/figures;
Figure 5 is new: the horizon profile of risk on the like-for-like Yahoo sample (India, Brazil, China, Indonesia).

Usage: PYTHONPATH=src python -m ruin.v9.figures
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..v8 import compare_figures as v8
from .numbers import ROOT, V7, V9

OUT = ROOT / "paper/v9/figures"
B = ["in_yahoo", "brazil", "china", "indonesia"]
BL = {"in_yahoo": "India", "brazil": "Brazil", "china": "China", "indonesia": "Indonesia"}
BC = {"in_yahoo": v8.COLOR["india"], "brazil": v8.COLOR["brazil"], "china": "#4d4d4d", "indonesia": v8.COLOR["indonesia"]}


def fig5_horizon(Y: pd.DataFrame):
    plt = v8.plt
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.8), gridspec_kw={"wspace": 0.35})
    hz = ["1 day", "1 month", "3 months", "1 year"]
    rows = []
    for m in B:
        vr = [1.0, Y.loc[m, "all_vr1m"], Y.loc[m, "all_vr3m"], Y.loc[m, "all_vr1y"]]
        dd = [Y.loc[m, "all_semidev"], np.nan, np.nan, Y.loc[m, "all_semidev"] * np.sqrt(Y.loc[m, "all_dvr1y"])]
        lw = 2.4 if m == "in_yahoo" else 1.4
        ax[0].plot(range(4), vr, "-o", color=BC[m], lw=lw, ms=4, label=BL[m])
        ax[1].plot([0, 1], [100 * dd[0], 100 * dd[3]], "-o", color=BC[m], lw=lw, ms=4)
        ax[1].annotate(BL[m], (1.04, 100 * dd[3]), va="center", fontsize=7.5, color=BC[m])
        for h, v, d in zip(hz, vr, dd):
            rows.append({"market": BL[m], "horizon": h, "variance_ratio": v, "downside_dev_pa": d})
    ax[0].axhline(1, color=v8.INK2, lw=0.8, ls=":")
    ax[0].set_xticks(range(4), hz)
    ax[0].set_ylabel("Variance ratio (1 = random walk)")
    ax[0].set_title("(a) Variance builds up with horizon", loc="left", fontsize=8.5)
    ax[0].legend(loc="upper left", fontsize=7.5)
    ax[1].set_xticks([0, 1], ["Daily, annualised", "1-year returns"])
    ax[1].set_xlim(-0.25, 1.45)
    ax[1].set_ylabel("Downside deviation, % p.a.")
    ax[1].set_title("(b) Downside risk: daily vs 1-year", loc="left", fontsize=8.5)
    v8._save(fig, "fig5_horizon")
    pd.DataFrame(rows).to_csv(OUT / "figure_data_fig5_horizon.csv", index=False)


def fig6_diff(Dd: pd.DataFrame):
    """India minus each foreign market, 5y P(halve), with 95% block-bootstrap intervals."""
    plt = v8.plt
    fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.6), sharey=True, gridspec_kw={"wspace": 0.08})
    mk = v8.FOREIGN
    rows = []
    for a, st, ttl in zip(ax, ("n1", "n10", "n30"), ("1 stock", "10 stocks", "30 stocks")):
        for k, (base, mfc, off) in enumerate((("india", v8.COLOR["india"], -0.15), ("india_survivors", "white", 0.15))):
            d = Dd[(Dd.base == base) & (Dd.stat == st)].set_index("foreign").loc[mk]
            y = np.arange(len(mk)) + off
            a.errorbar(100 * d["diff"], y, xerr=[100 * (d["diff"] - d.lo), 100 * (d.hi - d["diff"])], fmt="o",
                       color=v8.COLOR["india"], mfc=mfc, ms=4.5, lw=1.1, capsize=2,
                       label="India, all firms" if k == 0 else "India, survivors only")
            for f, r in d.iterrows():
                rows.append({"size": ttl, "india_sample": base, "vs": v8.LABEL[f], "diff_pp": 100 * r["diff"],
                             "lo_pp": 100 * r.lo, "hi_pp": 100 * r.hi})
        a.axvline(0, color=v8.INK2, lw=0.8)
        a.set_title(ttl, loc="left", fontsize=8.5)
        a.set_xlabel("India minus market, pp")
        a.grid(axis="y", visible=False)
    ax[0].set_yticks(range(len(mk)), [v8.LABEL[m] for m in mk])
    ax[0].invert_yaxis()
    h, l = ax[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.08), fontsize=7.5)
    v8._save(fig, "fig6_diff")
    pd.DataFrame(rows).to_csv(OUT / "figure_data_fig6_diff.csv", index=False)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    v8.OUT = OUT
    v8.V6 = V9
    s, f, q, t = v8.load()
    v8.fig1_ruin_by_size(s); v8.fig2_variability(s, f, q); v8.fig3_sequence(t); v8.fig4_floor(f)
    fig5_horizon(pd.read_csv(V7 / "hyp_stock_stats.csv").set_index("market"))
    fig6_diff(pd.read_csv(V9 / "robust_diff.csv"))
    print("wrote", OUT)


if __name__ == "__main__":
    main()
