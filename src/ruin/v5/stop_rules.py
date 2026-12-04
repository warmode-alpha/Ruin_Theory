"""Stop rules beyond a one-way exit: re-entry, volatility-scaled stops, replacement of stopped stocks, and
four return measures side by side. No tax.

A slot simulator follows every position day by day. A slot holds one stock or, after a stop, the Nifty 50
TRI. Signals are observed at a close and executed at the next open on which the stock trades and is not
locked at its lower circuit (0.2% cost on every equity trade; the Nifty is bought and sold at its close).

Stops (trailing, from the running peak since the position was opened):
  pct k        fixed distance k (10%, 20%, 35%)
  vol k        distance k x the stock's trailing annualised volatility at entry (max of 63- and 252-day),
               clipped to 5%-60%; k = 0.5, 1, 1.5, 2
After a stop the proceeds go to the Nifty 50 TRI, then:
  reentry none   stay in the Nifty
  reentry peak   buy the same stock back when it closes at or above its peak before the stop
  reentry ma50   buy it back when it closes above its 50-day moving average
  replace X      (instead of the Nifty) buy another eligible stock not held, chosen at the fill date:
                 random | lowvol (lowest trailing volatility) | mom (highest 12-1 month return);
                 the new stock gets the same stop rule
Portfolios: every eligible stock (n = 1) and 100 random equal-weight ten-stock portfolios per start month.
Horizons 5 and 10 years.

Return measures (per start month, then averaged over start months):
  mean    E[W_T]            -> arithmetic CAGR (E W_T)^(1/T) - 1
  median  median W_T        -> median CAGR
  geo     exp(E log W_T)    -> expected geometric CAGR
  ce2     (E W_T^-1)^-1     -> certainty-equivalent CAGR at relative risk aversion 2

Usage: python -m ruin.v5.stop_rules [run|tables]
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
from .latex import fit

log = logging.getLogger(__name__)
G = Hm.G
COST = 0.002
N_DRAWS = 100
POST = pd.Timestamp("2010-01-01")


def variants():
    v = [dict(name="no stop", stop=None, reentry="none", replace=None)]
    for k in (0.10, 0.20, 0.35):
        for re in ("none", "peak", "ma50"):
            v.append(dict(name=f"trail {k:.0%} | Nifty, re-entry {re}", stop=("pct", k), reentry=re, replace=None))
    for k in (0.5, 1.0, 1.5, 2.0):
        for re in ("none", "ma50"):
            v.append(dict(name=f"vol-stop {k:g}x | Nifty, re-entry {re}", stop=("vol", k), reentry=re, replace=None))
    for k in (0.10, 0.20, 0.35):
        for rp in ("random", "lowvol", "mom"):
            v.append(dict(name=f"trail {k:.0%} | replace {rp}", stop=("pct", k), reentry="none", replace=rp))
    return v


def setup(cfg):
    starts = Hm.build_inputs(cfg)
    P = G["P"]
    PF = pd.DataFrame(P).ffill().to_numpy()
    G["PF"] = PF
    G["TRAD"] = np.isfinite(P) & np.isfinite(G["OF"]) & ~G["LK"]
    G["OFz"] = np.where(np.isfinite(G["OF"]), G["OF"], 1.0)
    G["MA50"] = pd.DataFrame(PF).rolling(50, min_periods=40).mean().to_numpy()
    G["RVSz"] = np.where(np.isfinite(G["RVS"]), G["RVS"], 0.6)
    st = sorted(G["by_start"])
    G["elig_starts"] = pd.DatetimeIndex(st)
    G["elig_idx"] = [np.array([G["col"][t] for t in G["by_start"][s] if t in G["col"]]) for s in st]
    return starts


def _level(stop, j, d):
    kind, k = stop
    if kind == "pct":
        return np.full(len(j), k)
    return np.clip(k * G["RVSz"][d, j], 0.05, 0.60)


def _candidates(d, how, rng, cache):
    key = (d, how)
    if key in cache:
        return cache[key]
    m = G["elig_starts"].searchsorted(G["cal"][d], "right") - 1
    c = G["elig_idx"][max(m, 0)]
    c = c[G["TRAD"][d, c] & np.isfinite(G["PF"][d, c])]
    if how == "lowvol":
        c = c[np.argsort(G["RVSz"][d, c])]
    elif how == "mom":
        mom = G["PF"][d - 21, c] / G["PF"][d - 252, c]
        c = c[np.argsort(-np.nan_to_num(mom, nan=-np.inf))]
    cache[key] = c
    return c


def simulate(i0, H, cur0, group, v, rng, checkpoints):
    """Returns {T: (terminal value per slot, min per *portfolio-view* computed outside)} via daily slot values."""
    PF, OFz, TRAD, I, MA = G["PF"], G["OFz"], G["TRAD"], G["I"], G["MA50"]
    S = len(cur0)
    cur = cur0.copy()
    units = 1.0 / PF[i0, cur]
    inpos = np.ones(S, bool)
    out_units = np.zeros(S)
    peak = PF[i0, cur].copy()
    level = _level(v["stop"], cur, i0) if v["stop"] else np.full(S, np.inf)
    exit_peak = np.full(S, np.inf)
    trough = np.full(S, np.inf)
    re_k = v.get("re_k", 1.0)
    pend_sell = np.zeros(S, bool)
    pend_buy = np.zeros(S, bool)
    trades = np.zeros(S)
    vals = np.empty((H + 1, S))
    vals[0] = 1.0
    cache = {}
    for t in range(1, H + 1):
        d = i0 + t
        # --- fills at the open ------------------------------------------------
        ps = pend_sell & TRAD[d, cur]
        if ps.any():
            idx = np.where(ps)[0]
            proceeds = units[idx] * PF[d, cur[idx]] * OFz[d, cur[idx]] * (1 - COST)
            trades[idx] += 1
            pend_sell[idx] = False
            if v["replace"] is None:
                inpos[idx] = False
                out_units[idx] = proceeds / I[d]
                exit_peak[idx] = peak[idx]
                trough[idx] = PF[d, cur[idx]]
            else:
                cand = _candidates(d, v["replace"], rng, cache)
                for p, pr in zip(idx, proceeds):
                    held = set(cur[group == group[p]].tolist())
                    if v["replace"] == "random":                       # independent draw per slot
                        free = cand[~np.isin(cand, list(held))]
                        new = rng.choice(free) if len(free) else cur[p]
                    else:
                        new = next((c for c in cand if c not in held), cur[p])
                    cur[p] = new
                    units[p] = pr * (1 - COST) / PF[d, new]
                    peak[p] = PF[d, new]
                    level[p] = _level(v["stop"], np.array([new]), d)[0]
        pb = pend_buy & TRAD[d, cur]
        if pb.any():
            idx = np.where(pb)[0]
            cash = out_units[idx] * I[d - 1] * (1 - COST)
            units[idx] = cash / (PF[d, cur[idx]] * OFz[d, cur[idx]])
            inpos[idx] = True
            out_units[idx] = 0.0
            pend_buy[idx] = False
            peak[idx] = PF[d, cur[idx]] * OFz[d, cur[idx]]
            level[idx] = _level(v["stop"], cur[idx], d)
            trades[idx] += 1
        # --- close ------------------------------------------------------------
        px = PF[d, cur]
        vals[t] = np.where(inpos, units * px, out_units * I[d])
        if v["stop"]:
            peak = np.where(inpos, np.maximum(peak, px), peak)
            pend_sell |= inpos & (px <= (1 - level) * peak)
        if v["reentry"] != "none":
            out = ~inpos & ~pend_buy
            if v["reentry"] == "peak":
                pend_buy |= out & (px >= re_k * exit_peak)
            elif v["reentry"] == "trough":                      # rebound of re_k from the low since the exit
                trough = np.where(out, np.minimum(trough, px), trough)
                pend_buy |= out & (px >= (1 + re_k) * trough)
            else:
                pend_buy |= out & (px > MA[d, cur])
    return vals, trades


def run_start(s):
    cal, last_obs, col = G["cal"], G["last_obs"], G["col"]
    i0 = cal.get_loc(s)
    if i0 < 260:
        return []
    Ts = [T for T in (5, 10) if i0 + 252 * T <= len(cal) - 1]
    if not Ts:
        return []
    H = 252 * max(Ts)
    if not np.isfinite(G["I"][i0:i0 + H + 1]).all():
        return []
    js = np.array([col[t] for t in G["by_start"][s] if t in col and np.isfinite(G["P"][i0, col[t]])
                   and last_obs[col[t]] >= i0 + H])
    if len(js) < 10:
        return []
    rng = np.random.default_rng([20261202, 77, i0])
    picks = np.stack([rng.choice(len(js), 10, replace=False) for _ in range(N_DRAWS)])
    N = len(js)
    cur0 = np.concatenate([js, js[picks.ravel()]])
    group = np.concatenate([np.arange(N), N + np.repeat(np.arange(N_DRAWS), 10)])
    rows = []
    idx_path = G["I"][i0:i0 + H + 1] / G["I"][i0]
    for v in variants():
        vals, trades = simulate(i0, H, cur0, group, v, np.random.default_rng([20261202, 78, i0]), Ts)
        for n in (1, 10):
            V = vals[:, :N] if n == 1 else vals[:, N:].reshape(H + 1, N_DRAWS, 10).mean(axis=2)
            tr = trades[:N] if n == 1 else trades[N:]
            for T in Ts:
                h = 252 * T
                m = Hm.metrics(V[:h + 1], T)
                rows.append({"start_date": s, "T": T, "n": n, "variant": v["name"], **m,
                             "trades_per_year": float(tr.mean() / max(Ts) )})
    for T in Ts:
        h = 252 * T
        m = Hm.metrics(idx_path[:h + 1, None], T)
        rows.append({"start_date": s, "T": T, "n": 0, "variant": "Nifty 50 bought at start", **m, "trades_per_year": 0.0})
    log.info("start %s done", s.date())
    return rows


def step_run():
    cfg = load_config()
    starts = setup(cfg)
    with mp.get_context("fork").Pool(4) as pool:
        res = pool.map(run_start, starts, chunksize=1)
    ps = pd.DataFrame([r for a in res for r in a])
    ps.to_parquet(cfg.data.processed_dir / "v5_stop_rules_per_start.parquet", index=False)
    print(ps.shape)


def aggregate(ps):
    out = []
    for (T, n), g in ps[ps["n"] > 0].groupby(["T", "n"]):
        base = g[g["variant"] == "no stop"].set_index("start_date")
        idx = ps[(ps["T"] == T) & (ps["n"] == 0)].set_index("start_date")
        for name, h in list(g.groupby("variant")) + [("Nifty 50 bought at start", idx)]:
            h = h.set_index("start_date") if "start_date" in h.columns else h
            h = h.loc[h.index.intersection(base.index)]
            b = base.loc[h.index]
            d = (h["mlog"] - b["mlog"]).to_numpy() / T
            out.append({"T": T, "n": n, "variant": name, "n_starts": len(h),
                        "cagr_mean": h["mean"].mean() ** (1 / T) - 1,
                        "cagr_median": np.exp(np.log(h["median"]).mean() / T) - 1,
                        "cagr_geo": np.exp(h["mlog"].mean() / T) - 1,
                        "cagr_ce2": h["ce2"].mean() ** (1 / T) - 1,
                        "p50": h["p50"].mean(), "p70": h["p70"].mean(),
                        "d_geo": d.mean(), "d_geo_se": newey_west_se(d, 12 * T),
                        "trades_per_year": h["trades_per_year"].mean()})
    return pd.DataFrame(out)


def step_tables():
    from ..tables import write
    cfg = load_config()
    ps = pd.read_parquet(cfg.data.processed_dir / "v5_stop_rules_per_start.parquet")
    r = aggregate(ps)
    tdir = PROJECT_ROOT / cfg.outputs["tables_dir"] / "v5"
    r.to_csv(tdir / "stop_rules.csv", index=False)
    pf = lambda x: f"{x * 100:.1f}"                                        # noqa: E731
    for T in (5, 10):
        rows = {}
        for n in (1, 10):
            for _, q in r[(r["T"] == T) & (r["n"] == n)].iterrows():
                rows[("1 stock" if n == 1 else "10 stocks", q["variant"])] = {
                    "Mean": pf(q["cagr_mean"]), "Median": pf(q["cagr_median"]),
                    "Geometric": pf(q["cagr_geo"]), "CE(2)": pf(q["cagr_ce2"]),
                    "P(halve)": pf(q["p50"]), "Trades/yr": f"{q['trades_per_year']:.1f}"}
        df = pd.DataFrame(rows).T
        df.index.names = ["Portfolio", "Rule"]
        write(df, cfg, f"v5_tab_stop_rules_{T}y", f"Stop rules with re-entry, volatility scaling and replacement, "
              f"{T}-year windows: four return measures, as annual growth rates (\\%), and P(halve) (\\%).", f"tab:stoprules{T}y",
              "Rules as in main-text Table~\\ref{M-tab:stoprules}, plus volatility stops at 0.5, 1.5 and 2 times trailing volatility, and re-entry for each. Mean CAGR $=(E W_T)^{1/T}-1$; median CAGR from the median "
              "terminal wealth; geometric $=\\exp(E\\log W_T/T)-1$; CE(2): certainty equivalent at relative risk "
              "aversion 2. Trades/yr: stop exits plus re-entries per position per year. No tax; 0.2\\% cost per equity "
              "trade; next-open fills with circuit locks.")
        fit(f"v5_tab_stop_rules_{T}y", size=r"\scriptsize")
    r10 = aggregate(ps[ps["start_date"] >= POST])
    r10.to_csv(tdir / "stop_rules_post2010.csv", index=False)
    key = ["no stop", "trail 10% | Nifty, re-entry none", "trail 10% | Nifty, re-entry peak",
           "trail 20% | Nifty, re-entry none", "trail 20% | Nifty, re-entry peak", "trail 20% | Nifty, re-entry ma50",
           "trail 35% | Nifty, re-entry none", "trail 35% | Nifty, re-entry peak", "vol-stop 1x | Nifty, re-entry none",
           "trail 20% | replace random", "trail 20% | replace lowvol", "trail 20% | replace mom",
           "Nifty 50 bought at start"]
    se = lambda q: "--" if q["variant"] == "no stop" else f"{q['d_geo'] * 100:.1f} ({q['d_geo_se'] * 100:.1f})"  # noqa: E731
    rows = {}
    for n in (1, 10):
        for v in key:
            row = {}
            for T in (5, 10):
                q = r[(r["T"] == T) & (r["n"] == n) & (r["variant"] == v)].iloc[0]
                q2 = r10[(r10["T"] == T) & (r10["n"] == n) & (r10["variant"] == v)].iloc[0]
                row[f"{T}y diff (SE)"] = se(q)
                row[f"{T}y P(halve)"] = pf(q["p50"])
            for T in (5, 10):
                q2 = r10[(r10["T"] == T) & (r10["n"] == n) & (r10["variant"] == v)].iloc[0]
                row[f"From 2010: {T}y diff (SE)"] = se(q2)
            lab = (v.replace("Nifty 50 bought at start", "Nifty 50 at start").replace(" | Nifty, re-entry none", "")
                   .replace(" | Nifty, re-entry ", ", re-entry ").replace(" | replace ", ", replace ")
                   .replace(", Nifty", ""))
            rows[("1 stock" if n == 1 else "10 stocks", lab)] = row
    df = pd.DataFrame(rows).T
    df.index.names = ["Portfolio", "Rule"]
    write(df, cfg, "v5_tab_stop_rules_key", "Re-entry, volatility-scaled stops and replacement: change in expected "
          "geometric return relative to holding (percentage points a year) and P(halve) (\\%).", "tab:stoprules",
          "Holding (no stop) earns an expected geometric return of " + ", ".join(
              f"{pf(r[(r['T'] == T) & (r['n'] == n) & (r['variant'] == 'no stop')]['cagr_geo'].iloc[0])}\\%"
              f" ({n} stock{'s' if n > 1 else ''}, {T}y)" for n in (1, 10) for T in (5, 10)) + ". "
          "Trail $k$: trailing stop $k$ below the running peak, proceeds to the Nifty 50 TRI unless a replacement "
          "rule is named. From 2010: start dates from January 2010 only. Re-entry peak: buy the "
          "stock back at the next open after it closes at or above its pre-stop peak; ma50: after it closes above "
          "its 50-day moving average. Vol-stop 1x: stop distance equal to the stock's trailing annualised volatility. "
          "Replace: buy another eligible stock not held (random, lowest trailing volatility, or highest 12--1 month "
          "return) instead of the index; for one stock the lowest-volatility and momentum rules send every position "
          "stopped on a date into the same stock and are not robust. Diff: expected geometric return minus that of holding on the same start "
          "dates, Newey--West standard error with $12T$ lags. No tax; 0.2\\% cost per equity trade; next-open fills "
          "with circuit locks. Full grid in Internet Appendix Tables~\\ref{tab:stoprules5y} and~\\ref{tab:stoprules10y}.")
    fit("v5_tab_stop_rules_key", size=r"\footnotesize",
        header=r"\multicolumn{2}{l}{} & \multicolumn{2}{c}{5 years} & \multicolumn{2}{c}{10 years} & "
               r"\multicolumn{2}{c}{From 2010: diff (SE)} \\" + "\n" + r"\cmidrule(lr){3-4}\cmidrule(lr){5-6}\cmidrule(lr){7-8}"
               + "\n" + r"Portfolio & Rule & Diff (SE) & P(halve) & Diff (SE) & P(halve) & 5 years & 10 years \\")
    with pd.option_context("display.width", 250, "display.max_rows", 200):
        print(r.round(3).to_string(index=False))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    for st in sys.argv[1:] or ["run", "tables"]:
        {"run": step_run, "tables": step_tables}[st]()
