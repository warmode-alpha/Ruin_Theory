"""Backtests of two corrected claims (no tax).

  reentry   Is the return edge of "20% trailing stop into the Nifty, buy back at the old peak" robust? Ten-stock
            portfolios (100 per start month), stop levels 15-35% x buy-back triggers (none; back at 90/95/100% of
            the pre-stop peak; a 20/30% rebound from the low after the exit). Full sample, from 2010, and a
            walk-forward test that picks the rule on past start dates only.
  asm       Is ASM entry a volatility warning to act on, rather than an exit signal? Rules applied while held,
            signal at the close of the effective date, executed at the next tradable open, proceeds to the
            Nifty 50 TRI: hold; exit on any measure; exit on T2T/GSM only; halve on ASM; 15% trailing stop from ASM
            entry; and each ASM rule combined with a T2T/GSM exit. One stock and ten stocks, start dates from 2014.

Usage: python -m ruin.v5.robust_rules [reentry|asm|tables]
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
from . import stop_rules as SR
from .latex import fit

log = logging.getLogger(__name__)
G = Hm.G
COST = 0.002
N_DRAWS = 100
POST = pd.Timestamp("2010-01-01")
SURV0 = pd.Timestamp("2014-01-01")


# ---------------------------------------------------------------------------
# 1. stop + buy-back grid
# ---------------------------------------------------------------------------
def grid():
    v = [dict(name="no stop", stop=None, reentry="none", replace=None)]
    for k in (0.15, 0.20, 0.25, 0.30, 0.35):
        v.append(dict(name=f"trail {k:.0%} | none", stop=("pct", k), reentry="none", replace=None, k=k, trig="none"))
        for rk in (0.90, 0.95, 1.00):
            v.append(dict(name=f"trail {k:.0%} | peak x{rk:.2f}", stop=("pct", k), reentry="peak", re_k=rk,
                          replace=None, k=k, trig=f"peak {rk:.0%}"))
        for rb in (0.20, 0.30):
            v.append(dict(name=f"trail {k:.0%} | rebound {rb:.0%}", stop=("pct", k), reentry="trough", re_k=rb,
                          replace=None, k=k, trig=f"rebound {rb:.0%}"))
    return v


def run_start_grid(s):
    cal, last_obs, col = G["cal"], G["last_obs"], G["col"]
    i0 = cal.get_loc(s)
    if i0 < 260:
        return []
    Ts = [T for T in (3, 5, 10) if i0 + 252 * T <= len(cal) - 1]
    if not Ts:
        return []
    H = 252 * max(Ts)
    if not np.isfinite(G["I"][i0:i0 + H + 1]).all():
        return []
    js = np.array([col[t] for t in G["by_start"][s] if t in col and np.isfinite(G["P"][i0, col[t]])
                   and last_obs[col[t]] >= i0 + H])
    if len(js) < 10:
        return []
    rng = np.random.default_rng([20261202, 77, i0])                  # same portfolios as stop_rules
    picks = np.stack([rng.choice(len(js), 10, replace=False) for _ in range(N_DRAWS)])
    cur0 = js[picks.ravel()]
    group = np.repeat(np.arange(N_DRAWS), 10)
    rows = []
    for v in grid():
        vals, trades = SR.simulate(i0, H, cur0, group, v, None, Ts)
        V = vals.reshape(H + 1, N_DRAWS, 10).mean(axis=2)
        for T in Ts:
            m = Hm.metrics(V[:252 * T + 1], T)
            rows.append({"start_date": s, "T": T, "variant": v["name"], **m, "trades_per_year": trades.mean() / max(Ts)})
    return rows


def step_reentry():
    cfg = load_config()
    starts = SR.setup(cfg)
    with mp.get_context("fork").Pool(4) as pool:
        res = pool.map(run_start_grid, starts, chunksize=1)
    ps = pd.DataFrame([r for a in res for r in a])
    ps.to_parquet(cfg.data.processed_dir / "v5_reentry_grid_per_start.parquet", index=False)
    print(ps.shape)


# ---------------------------------------------------------------------------
# 2. ASM rules
# ---------------------------------------------------------------------------
ASM_RULES = {
    "hold": dict(asm=None, t2t_exit=False, any_exit=False),
    "exit on any measure": dict(asm=None, t2t_exit=False, any_exit=True),
    "exit on T2T/GSM": dict(asm=None, t2t_exit=True, any_exit=False),
    "ASM: halve": dict(asm="halve", t2t_exit=False, any_exit=False),
    "ASM: 15% trailing stop": dict(asm="trail15", t2t_exit=False, any_exit=False),
    "ASM: halve; T2T/GSM: exit": dict(asm="halve", t2t_exit=True, any_exit=False),
    "ASM: 15% trail; T2T/GSM: exit": dict(asm="trail15", t2t_exit=True, any_exit=False),
}


def _surv_events(cfg):
    from ..data import external as X
    sv, _ = X.load("surveillance")
    sv = X.attach_ticker(sv)
    iv = X.surveillance_intervals(sv[sv["ticker"].notna()].assign(id=lambda d: d["ticker"]))
    iv = iv[iv["id"].isin(G["col"])]
    cal = G["cal"]
    nd, nj = len(cal), len(G["col"])
    ASM = np.zeros((nd, nj), bool)
    HARD = np.zeros((nd, nj), bool)
    for _, r in iv.iterrows():
        d = cal.searchsorted(r["start"])
        if d >= nd:
            continue
        j = G["col"][r["id"]]
        (ASM if str(r["measure"]).startswith("ASM") else HARD)[d, j] = True
    G["ASM_IN"], G["HARD_IN"] = ASM, HARD


def simulate_asm(i0, H, cur, rule):
    PF, OFz, TRAD, I = G["PF"], G["OFz"], G["TRAD"], G["I"]
    ASM, HARD = G["ASM_IN"], G["HARD_IN"]
    S = len(cur)
    us = 1.0 / PF[i0, cur]                       # stock units
    un = np.zeros(S)                             # Nifty units
    sell_frac = np.zeros(S)                      # pending sale (fraction of current stock units)
    trail_on = np.zeros(S, bool)
    peak = np.zeros(S)
    halved = np.zeros(S, bool)
    vals = np.empty((H + 1, S))
    vals[0] = 1.0
    for t in range(1, H + 1):
        d = i0 + t
        f = (sell_frac > 0) & TRAD[d, cur] & (us > 0)
        if f.any():
            q = us[f] * sell_frac[f]
            un[f] += q * PF[d, cur[f]] * OFz[d, cur[f]] * (1 - COST) / I[d]
            us[f] -= q
            sell_frac[f] = 0.0
        px = PF[d, cur]
        vals[t] = us * px + un * I[d]
        held = us > 0
        asm, hard = ASM[d, cur] & held, HARD[d, cur] & held
        if rule["any_exit"]:
            sell_frac = np.where(asm | hard, 1.0, sell_frac)
        if rule["t2t_exit"]:
            sell_frac = np.where(hard, 1.0, sell_frac)
        if rule["asm"] == "halve":
            new = asm & ~halved & (sell_frac < 1)
            sell_frac = np.where(new, 0.5, sell_frac)
            halved |= new
        elif rule["asm"] == "trail15":
            new = asm & ~trail_on
            peak = np.where(new, px, peak)
            trail_on |= new
            peak = np.where(trail_on & held, np.maximum(peak, px), peak)
            sell_frac = np.where(trail_on & held & (px <= 0.85 * peak), 1.0, sell_frac)
    return vals


def run_start_asm(s):
    cal, last_obs, col = G["cal"], G["last_obs"], G["col"]
    i0 = cal.get_loc(s)
    Ts = [T for T in (1, 3, 5) if i0 + 252 * T <= len(cal) - 1]
    if not Ts or s < SURV0:
        return []
    H = 252 * max(Ts)
    js = np.array([col[t] for t in G["by_start"][s] if t in col and np.isfinite(G["P"][i0, col[t]])
                   and last_obs[col[t]] >= i0 + H])
    if len(js) < 10:
        return []
    rng = np.random.default_rng([20261203, 91, i0])
    picks = np.stack([rng.choice(len(js), 10, replace=False) for _ in range(N_DRAWS)])
    N = len(js)
    cur = np.concatenate([js, js[picks.ravel()]])
    rows = []
    for name, rule in ASM_RULES.items():
        vals = simulate_asm(i0, H, cur, rule)
        for n in (1, 10):
            V = vals[:, :N] if n == 1 else vals[:, N:].reshape(H + 1, N_DRAWS, 10).mean(axis=2)
            for T in Ts:
                rows.append({"start_date": s, "T": T, "n": n, "variant": name, **Hm.metrics(V[:252 * T + 1], T)})
    return rows


def step_asm():
    cfg = load_config()
    starts = SR.setup(cfg)
    _surv_events(cfg)
    with mp.get_context("fork").Pool(4) as pool:
        res = pool.map(run_start_asm, starts, chunksize=1)
    ps = pd.DataFrame([r for a in res for r in a])
    ps.to_parquet(cfg.data.processed_dir / "v5_asm_rules_per_start.parquet", index=False)
    print(ps.shape)


# ---------------------------------------------------------------------------
# tables
# ---------------------------------------------------------------------------
def _agg(ps, base_name, keys):
    out = []
    for key, g in ps.groupby(keys):
        T = key[0]
        base = g[g["variant"] == base_name].set_index("start_date")
        for name, h in g.groupby("variant"):
            h = h.set_index("start_date").loc[base.index]
            d = (h["mlog"] - base["mlog"]).to_numpy() / T
            out.append({**dict(zip(keys, key)), "variant": name, "n_starts": len(h),
                        "cagr_geo": np.exp(h["mlog"].mean() / T) - 1, "cagr_mean": h["mean"].mean() ** (1 / T) - 1,
                        "p50": h["p50"].mean(), "p70": h["p70"].mean(),
                        "d_geo": d.mean(), "d_geo_se": newey_west_se(d, 12 * T),
                        "d_p50": h["p50"].mean() - base["p50"].mean()})
    return pd.DataFrame(out)


def walk_forward(ps, T, cutoffs=range(2012, 2023, 2), max_p50=None):
    """For each cut-off pick the grid rule with the best mean log wealth on start dates whose window ended before
    it (optionally subject to P(halve) <= max_p50) and evaluate it on start dates in the next two years."""
    p = ps[ps["T"] == T]
    rows = []
    for c in cutoffs:
        cut = pd.Timestamp(f"{c}-01-01")
        tr = p[p["start_date"] + pd.DateOffset(years=T) <= cut]
        te = p[(p["start_date"] >= cut) & (p["start_date"] < cut + pd.DateOffset(years=2))]
        if tr["start_date"].nunique() < 24 or te.empty:
            continue
        perf = tr.groupby("variant").agg(m=("mlog", "mean"), p=("p50", "mean"))
        perf = perf[perf.index != "no stop"]
        if max_p50 is not None:
            perf = perf[perf["p"] <= max_p50]
        pick = perf["m"].idxmax()
        for lab, v in (("walk-forward pick", pick), ("trail 20% | peak x1.00", "trail 20% | peak x1.00"),
                       ("no stop", "no stop")):
            h = te[te["variant"] == v].set_index("start_date")
            rows += [{"cutoff": c, "rule": lab, "picked": pick, "start_date": sd, "mlog": r["mlog"], "p50": r["p50"]}
                     for sd, r in h.iterrows()]
    return pd.DataFrame(rows)


def step_tables():
    from ..tables import write
    cfg = load_config()
    proc = cfg.data.processed_dir
    tdir = PROJECT_ROOT / cfg.outputs["tables_dir"] / "v5"
    pf = lambda x, d=1: "--" if pd.isna(x) else f"{x * 100:.{d}f}"          # noqa: E731
    sef = lambda q: f"{q['d_geo'] * 100:.1f} ({q['d_geo_se'] * 100:.1f})"   # noqa: E731

    # ---- re-entry grid ---------------------------------------------------------------------------
    ps = pd.read_parquet(proc / "v5_reentry_grid_per_start.parquet")
    full = _agg(ps, "no stop", ["T"]).assign(sample="all")
    post = _agg(ps[ps["start_date"] >= POST], "no stop", ["T"]).assign(sample="from 2010")
    gr = pd.concat([full, post])
    gr.to_csv(tdir / "reentry_grid.csv", index=False)
    wf = []
    for T in (3, 5):
        w = walk_forward(ps, T).assign(T=T)
        wf.append(w)
    wf = pd.concat(wf)
    wf.to_csv(tdir / "reentry_walkforward_per_start.csv", index=False)
    wsum = []
    for (T, rule), g in wf.groupby(["T", "rule"]):
        b = wf[(wf["T"] == T) & (wf["rule"] == "no stop")].set_index(["cutoff", "start_date"])["mlog"]
        h = g.set_index(["cutoff", "start_date"])
        d = (h["mlog"] - b.loc[h.index]).to_numpy() / T
        wsum.append({"T": T, "rule": rule, "test_starts": len(h), "cagr_geo": np.exp(h["mlog"].mean() / T) - 1,
                     "p50": h["p50"].mean(), "d_geo": d.mean(), "d_geo_se": newey_west_se(d, 12 * T),
                     "picks": "; ".join(f"{c}: {p}" for c, p in g.groupby("cutoff")["picked"].first().items())})
    wsum = pd.DataFrame(wsum)
    wsum.to_csv(tdir / "reentry_walkforward.csv", index=False)

    rows = {}
    trigs = ["none", "peak 90%", "peak 95%", "peak 100%", "rebound 20%", "rebound 30%"]
    meta = {v["name"]: v for v in grid()}
    for smp in ("all", "from 2010"):
        for T in (5, 10):
            g = gr[(gr["T"] == T) & (gr["sample"] == smp)].set_index("variant")
            for k in (0.15, 0.20, 0.25, 0.30, 0.35):
                r = {}
                for tg in trigs:
                    name = next(n for n, m in meta.items() if m.get("k") == k and m.get("trig") == tg)
                    q = g.loc[name]
                    r[tg.replace("none", "no buy-back")] = f"{q['d_geo'] * 100:+.1f} ({q['d_geo_se'] * 100:.1f})"
                rows[(f"{T}y, {smp}", f"trail {k:.0%}")] = r
    df = pd.DataFrame(rows).T
    df.index.names = ["Window, starts", "Stop"]
    nb = {(T, smp): gr[(gr["T"] == T) & (gr["sample"] == smp) & (gr["variant"] == "no stop")].iloc[0] for T in (5, 10) for smp in ("all", "from 2010")}
    write(df, cfg, "v5_tab_reentry_grid", "Is the buy-back edge robust? Change in expected geometric return of ten-stock "
          "portfolios relative to holding (percentage points a year, Newey--West SE), by stop level and buy-back trigger.",
          "tab:reentrygrid",
          "Trailing stop into the Nifty 50 TRI; buy-back at the next open after the stock closes at 90, 95 or 100\\% of its "
          "pre-stop peak, or 20 or 30\\% above its lowest close since the exit. Holding earns "
          + ", ".join(f"{pf(nb[(T, smp)]['cagr_geo'])}\\% ({T}y, {smp}) with P(halve) {pf(nb[(T, smp)]['p50'])}\\%"
                      for T in (5, 10) for smp in ("all", "from 2010"))
          + ". P(halve) for every buy-back rule is in reentry\\_grid.csv. 100 random ten-stock portfolios per start month; "
          "0.2\\% cost per trade; next-open fills with circuit locks; no tax.")
    fit("v5_tab_reentry_grid", size=r"\footnotesize")
    rows = {}
    for _, q in wsum.iterrows():
        rows[(f"{int(q['T'])} years", q["rule"])] = {"Test starts": f"{int(q['test_starts'])}",
                                                     "Geometric return": pf(q["cagr_geo"]),
                                                     "Diff. vs holding (SE)": "--" if q["rule"] == "no stop" else sef(q), "P(halve)": pf(q["p50"])}
    df = pd.DataFrame(rows).T
    df.index.names = ["Window", "Rule"]
    write(df, cfg, "v5_tab_reentry_wf", "Walk-forward test of stop and buy-back rules, ten-stock portfolios "
          "(\\% a year; P(halve) in \\%).", "tab:reentrywf",
          "At each cut-off year 2012, 2014, ..., 2022 the rule with the highest mean log wealth among the 30 stop and "
          "buy-back rules of Table~\\ref{tab:reentrygrid} is picked on start dates whose window ended before the "
          "cut-off and evaluated on start dates in the next two years. Picks: " +
          " | ".join(f"{int(q['T'])}y: {q['picks']}" for _, q in wsum[wsum["rule"] == "walk-forward pick"].iterrows()).replace("%", "\\%")
          + ". Newey--West standard errors with $12T$ lags over pooled test start dates.")
    fit("v5_tab_reentry_wf", size=r"\footnotesize")

    # ---- ASM rules ---------------------------------------------------------------------------------
    pa = pd.read_parquet(proc / "v5_asm_rules_per_start.parquet")
    ar = _agg(pa, "hold", ["T", "n"])
    ar.to_csv(tdir / "asm_rules.csv", index=False)
    rows = {}
    for n in (1, 10):
        for name in ASM_RULES:
            r = {}
            for T in (1, 3, 5):
                q = ar[(ar["T"] == T) & (ar["n"] == n) & (ar["variant"] == name)].iloc[0]
                r[f"{T}y diff (SE)"] = "--" if name == "hold" else sef(q)
                r[f"{T}y P(halve)"] = pf(q["p50"])
            rows[("1 stock" if n == 1 else "10 stocks", name)] = r
    df = pd.DataFrame(rows).T
    df.index.names = ["Portfolio", "Rule"]
    ns = {T: int(ar[(ar["T"] == T) & (ar["variant"] == "hold")]["n_starts"].iloc[0]) for T in (1, 3, 5)}
    hold = {(n, T): ar[(ar["T"] == T) & (ar["n"] == n) & (ar["variant"] == "hold")].iloc[0]["cagr_geo"] for n in (1, 10) for T in (1, 3, 5)}
    write(df, cfg, "v5_tab_asm_rules", "Acting on surveillance entry while holding: change in expected geometric "
          "return relative to holding (percentage points a year) and P(halve) (\\%), start dates from 2014.",
          "tab:asmrules",
          f"Start months from January 2014 ({ns[1]}, {ns[3]} and {ns[5]} at one, three and five years). Holding earns "
          + ", ".join(f"{pf(hold[(n, T)])}\\% ({n} stock{'s' if n > 1 else ''}, {T}y)" for n in (1, 10) for T in (1, 3, 5))
          + ". A measure applies on its effective date; the signal is taken at that close and executed at the next "
          "tradable open; proceeds go to the Nifty 50 TRI and are not reinvested in the stock. Halve: sell half the "
          "position at the first ASM entry while held. 15\\% trailing stop: from the first ASM entry, sell the whole "
          "position if it closes 15\\% below its highest close since entry. T2T/GSM: entry into trade-for-trade "
          "settlement or GSM. Newey--West standard errors with $12T$ lags. No purchase screen; 0.2\\% cost per trade.")
    fit("v5_tab_asm_rules", size=r"\footnotesize")
    with pd.option_context("display.width", 250, "display.max_rows", 300, "display.max_colwidth", 200):
        print(gr[gr["T"].isin([5, 10])].round(4).to_string(index=False))
        print(wsum.round(4).to_string(index=False))
        print(ar.round(4).to_string(index=False))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    for st in sys.argv[1:] or ["reentry", "asm", "tables"]:
        {"reentry": step_reentry, "asm": step_asm, "tables": step_tables}[st]()
