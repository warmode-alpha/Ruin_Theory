"""Stop-loss level sweep: which stop maximises return, and at what ruin.

Rules, applied to each stock separately (signal at a daily close, sold at the next open on which the stock
trades and is not locked at its lower circuit, 0.2% cost):
  trailing d  sell when the stock is d below its running peak since purchase, d = 10%, 15%, ..., 50%
  fixed d     sell when the stock is d below the purchase price, d = 10%, 20%, ..., 50%
Re-entry assumption for the proceeds (no re-entry into the same stock in either case):
  cash        held in T-bills to the horizon
  nifty       reinvested at once in the Nifty 50 TRI (0.2% cost) and held to the horizon
Portfolios: every eligible stock (n = 1) and 300 random equal-weight buy-and-hold ten-stock portfolios.
Horizons 1, 5 and 10 years; same paths, eligibility and ruin definition as hedges.py.

Usage: python -m ruin.v5.stop_sweep [run|tables]
"""
from __future__ import annotations

import logging
import multiprocessing as mp
import sys

import numpy as np
import pandas as pd

from ..config import PROJECT_ROOT, load_config
from ..empirical import newey_west_se
from . import hedges as Hm

log = logging.getLogger(__name__)

TRAIL = [0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50]
FIXED = [0.10, 0.20, 0.30, 0.40, 0.50]
HORIZONS = (1, 5, 10)
SIZES = (1, 10)
G = Hm.G


def _exit(W, k, nt, OFs, C, I, reinvest):
    out, sold, fv, u = Hm.exit_transform(W, k, nt, OFs, C)
    if reinvest == "nifty":
        H = W.shape[0] - 1
        uu = np.clip(u, 0, H)
        rows = np.arange(H + 1)[:, None]
        path = (fv * (1 - Hm.COST) ** 2)[None, :] * I[:, None] / I[uu][None, :]
        out = np.where(sold[None, :] & (rows >= u[None, :]), path, W)
    return out, sold


def run_start(s):
    cal, P, OF, LK, last_obs, col = G["cal"], G["P"], G["OF"], G["LK"], G["last_obs"], G["col"]
    i0 = cal.get_loc(s)
    feas = [T for T in HORIZONS if i0 + 252 * T <= len(cal) - 1]
    if not feas or i0 < 260:
        return []
    H = 252 * max(feas)
    if not np.isfinite(G["I"][i0:i0 + H + 1]).all():
        return []
    tick = np.array([t for t in G["by_start"][s] if t in col and np.isfinite(P[i0, col[t]])])
    js = np.array([col[t] for t in tick])
    seg = slice(i0, i0 + H + 1)
    Wraw = P[seg, js] / P[i0, js]
    W = pd.DataFrame(Wraw).ffill().to_numpy()
    OFs = OF[seg, js]
    nt = Hm._next_tradable(np.isfinite(OFs) & np.isfinite(Wraw) & ~LK[seg, js])
    C = G["cash"][seg]
    I = G["I"][seg] / G["I"][i0]
    variants = {("base", 0.0, "-"): (W, np.zeros(W.shape[1], bool), np.full(W.shape[1], -1))}
    for kind, levels in (("trailing", TRAIL), ("fixed", FIXED)):
        for d in levels:
            k = Hm.stop_signal(W, d, trailing=kind == "trailing")
            for re in ("cash", "nifty"):
                Wv, sold = _exit(W, k, nt, OFs, C, I, re)
                variants[(kind, d, re)] = (Wv, sold, k)
    rows = []
    for T in feas:
        h = 252 * T
        ok = np.where(last_obs[js] >= i0 + h)[0]
        if len(ok) < 10:
            continue
        rng = np.random.default_rng([20261202, 10, T, i0, 7])
        picks10 = np.stack([rng.choice(ok, 10, replace=False) for _ in range(Hm.N_DRAWS)])
        for (kind, d, re), (Wv, sold, k) in variants.items():
            trig = ((k >= 0) & (k <= h))[ok].mean()
            for n, picks in ((1, ok[:, None]), (10, picks10)):
                V = Wv[:h + 1][:, picks].mean(axis=2)
                rows.append({"start_date": s, "T": T, "n": n, "rule": kind, "level": d, "reinvest": re,
                             "trigger_rate": float(trig), **Hm.metrics(V, T)})
    log.info("start %s done", s.date())
    return rows


def step_run():
    cfg = load_config()
    starts = Hm.build_inputs(cfg)
    with mp.get_context("fork").Pool(4) as pool:
        res = pool.map(run_start, starts, chunksize=1)
    ps = pd.DataFrame([r for a in res for r in a])
    ps.to_parquet(cfg.data.processed_dir / "v5_stop_sweep_per_start.parquet", index=False)
    print(ps.shape)


def aggregate(ps):
    out = []
    for (T, n), g in ps.groupby(["T", "n"]):
        base = g[g["rule"] == "base"].set_index("start_date")
        for (rule, lvl, re), h in g.groupby(["rule", "level", "reinvest"]):
            h = h.set_index("start_date")
            b = base.loc[h.index]
            d = (h["mlog"] - b["mlog"]).to_numpy() / T
            out.append({"T": T, "n": n, "rule": rule, "level": lvl, "reinvest": re, "n_starts": len(h),
                        "trigger_rate": h["trigger_rate"].mean(), "p50": h["p50"].mean(), "p70": h["p70"].mean(),
                        "g": np.exp(h["mlog"].mean() / T) - 1, "d_g": d.mean(), "d_g_se": newey_west_se(d, 12 * T),
                        "median": h["median"].mean(), "mean": h["mean"].mean(), "ce2": h["ce2"].mean(),
                        "d_p50": (h["p50"] - b["p50"]).mean()})
    r = pd.DataFrame(out)
    # ruin cut per point of geometric return given up (only where return falls)
    r["ruin_cut_per_pp_cost"] = np.where(r["d_g"] < 0, -r["d_p50"] / (-r["d_g"] * 100), np.nan)
    return r


def best_levels(r):
    rows = []
    for (T, n, re), g in r[r["rule"] != "base"].groupby(["T", "n", "reinvest"]):
        b = r[(r["T"] == T) & (r["n"] == n) & (r["rule"] == "base")].iloc[0]
        gmax = g.loc[g["g"].idxmax()]
        cmax = g.loc[g["ce2"].idxmax()]
        rows.append({"T": T, "n": n, "reinvest": re, "base_g": b["g"], "base_p50": b["p50"],
                     "max_g_rule": f"{gmax['rule']} {gmax['level']:.0%}", "max_g": gmax["g"], "max_g_p50": gmax["p50"],
                     "max_ce2_rule": f"{cmax['rule']} {cmax['level']:.0%}", "max_ce2_g": cmax["g"],
                     "max_ce2_p50": cmax["p50"]})
    return pd.DataFrame(rows)


def step_tables():
    from ..plots import CAT, DOUBLE, INK, INK2, plt, save, style
    from ..tables import write
    cfg = load_config()
    tdir = PROJECT_ROOT / cfg.outputs["tables_dir"] / "v5"
    ps = pd.read_parquet(cfg.data.processed_dir / "v5_stop_sweep_per_start.parquet")
    r = aggregate(ps)
    r.to_csv(tdir / "stop_sweep.csv", index=False)
    best = best_levels(r)
    best.to_csv(tdir / "stop_sweep_best.csv", index=False)
    # LaTeX: trailing stops, 5 and 10 years, both re-entry assumptions
    Pf = lambda x: f"{x * 100:.1f}"                                          # noqa: E731
    tab = {}
    for (rule, lvl), _ in r[r["rule"] != "fixed"].groupby(["rule", "level"]):
        key = "None (buy and hold)" if rule == "base" else f"Trailing {lvl:.0%}"
        row = {}
        for T in (5, 10):
            for n in (1, 10):
                for re in ("cash", "nifty"):
                    q = r[(r["T"] == T) & (r["n"] == n) & (r["rule"] == rule) & (r["level"] == lvl)
                          & (r["reinvest"] == ("-" if rule == "base" else re))]
                    if q.empty:
                        continue
                    q = q.iloc[0]
                    lab = f"{T}y n={n} {'T-bills' if re == 'cash' else 'Nifty'}"
                    row[(lab, "CAGR")] = Pf(q["g"])
                    row[(lab, "P50")] = Pf(q["p50"])
        tab[key] = row
    for lvl in FIXED:
        row = {}
        for T in (5, 10):
            for n in (1, 10):
                for re in ("cash", "nifty"):
                    q = r[(r["T"] == T) & (r["n"] == n) & (r["rule"] == "fixed") & (r["level"] == lvl) & (r["reinvest"] == re)].iloc[0]
                    lab = f"{T}y n={n} {'T-bills' if re == 'cash' else 'Nifty'}"
                    row[(lab, "CAGR")] = Pf(q["g"])
                    row[(lab, "P50")] = Pf(q["p50"])
        tab[f"Fixed {lvl:.0%} below cost"] = row
    df = pd.DataFrame(tab).T
    for T in (5, 10):
        cols = [c for c in df.columns if c[0].startswith(f"{T}y")]
        sub = df[cols].copy()
        sub.columns = [f"{a.split(' ', 1)[1].replace('n=1 ', '1 stock, ').replace('n=10 ', '10 stocks, ')}: {b}"
                       for a, b in sub.columns]
        sub.columns = [c.replace(": P50", " P(halve)").replace(": CAGR", " CAGR") for c in sub.columns]
        sub.index.name = "Stop rule"
        write(sub, cfg, f"v5_tab_stop_sweep_{T}y",
              f"Stop-loss level sweep, {T}-year windows: expected geometric return (CAGR, \\%) and probability that "
              "wealth halves (\\%), by where the proceeds go.",
              f"tab:stopsweep{T}y",
              "Each stock is sold at the next tradable open after its stop triggers (circuit locks respected, 0.2\\% "
              "cost); no re-entry into the same stock. T-bills: proceeds earn the cash rate to the horizon; Nifty: "
              "proceeds are reinvested at once in the Nifty 50 TRI. CAGR $=\\exp(E\\log W_T/T)-1$. 1 stock: every "
              "eligible stock; 10 stocks: 300 random equal-weight portfolios per start month; all start months "
              "2006--2026 with a full horizon.")
        p = PROJECT_ROOT / cfg.outputs["tables_dir"] / "paper" / f"v5_tab_stop_sweep_{T}y.tex"
        lines = p.read_text().split("\n")
        i = next(j for j, l in enumerate(lines) if l.startswith("Stop rule &"))
        lines[i:i + 1] = [r" & \multicolumn{4}{c}{Single stock} & \multicolumn{4}{c}{Ten stocks} \\",
                          r"\cmidrule(lr){2-5}\cmidrule(lr){6-9}",
                          r" & \multicolumn{2}{c}{to T-bills} & \multicolumn{2}{c}{to Nifty} & \multicolumn{2}{c}{to T-bills} & \multicolumn{2}{c}{to Nifty} \\",
                          r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}\cmidrule(lr){8-9}",
                          "Stop rule" + " & CAGR & P(halve)" * 4 + r" \\"]
        p.write_text("\n".join(lines))
    # figure: CAGR and P(halve) vs trailing level, 5y
    style()
    fig, axes = plt.subplots(1, 2, figsize=(DOUBLE, 3.0))
    for ax, n, ttl in zip(axes, (1, 10), ("Single stock", "Ten-stock portfolio")):
        b = r[(r["T"] == 5) & (r["n"] == n) & (r["rule"] == "base")].iloc[0]
        for i, re in enumerate(("cash", "nifty")):
            q = r[(r["T"] == 5) & (r["n"] == n) & (r["rule"] == "trailing") & (r["reinvest"] == re)].sort_values("level")
            ax.plot(q["level"] * 100, q["g"] * 100, marker="o", ms=3, color=CAT[i],
                    label="Proceeds to T-bills" if re == "cash" else "Proceeds to Nifty 50")
        ax.axhline(b["g"] * 100, color=INK2, ls="--", lw=0.8)
        ax.text(50, b["g"] * 100 + 0.3, "no stop", color=INK2, fontsize=7, ha="right")
        ax.set_title(ttl, fontsize=9, color=INK)
        ax.set_xlabel("Trailing stop (% below peak)")
    axes[0].set_ylabel("Expected geometric return, % a year (5y)")
    axes[1].legend(frameon=False, fontsize=7)
    fig.tight_layout()
    save(fig, cfg, "fig_v5_stop_sweep")
    with pd.option_context("display.width", 250, "display.max_rows", 400):
        print(best.round(3).to_string(index=False))
        print(r[r["T"] == 5].round(3).to_string(index=False))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    for st in sys.argv[1:] or ["run", "tables"]:
        {"run": step_run, "tables": step_tables}[st]()
