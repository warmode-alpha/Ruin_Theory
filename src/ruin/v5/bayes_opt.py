"""Bayesian optimisation of a combined protection rule for return, with a ruin constraint, validated
walk-forward.

Decision vector (all non-option levers; options are excluded because their prices are modelled):
  stop_mode   none | trailing | fixed (from cost), applied to each stock
  stop_level  5%-60%
  reinvest    proceeds of a stopped stock to T-bills or to the Nifty 50 TRI (no re-entry into the same stock)
  brake_dd    portfolio brake trigger, 10%-50% below the running peak of total wealth (>= 45% = no brake)
  brake_cut   share of every position sold when the brake fires (0-100%), proceeds to T-bills, no re-entry
  bucket      ring-fenced T-bill share of initial wealth (0-50%); for one stock this is the position cap
Execution as in hedges.py (next tradable open, circuit locks, 0.2% cost).

Objective on a set of start dates: g = exp(mean log W_T / T) - 1 (expected geometric return, T = 3 years),
penalised by 5 x max(0, P(halve within T) - 10%). Optimiser: Gaussian-process regression (Matern 5/2 +
white noise) on the unit cube with expected improvement, 16 Sobol initial points + 44 EI steps, acquisition
maximised over 20,000 random candidates. Seeded.

Walk-forward: for each cut-off year t in 2012, 2014, ..., 2022 the rule is tuned on start dates whose
3-year window ends before t, and evaluated on start dates in [t, t + 2 years), which use only later data.
A full-sample optimisation (all start dates) gives the in-sample optimum for reference.

Usage: python -m ruin.v5.bayes_opt [run|tables]
"""
from __future__ import annotations

import json
import logging
import multiprocessing as mp
import sys

import numpy as np
import pandas as pd
from scipy.stats import norm, qmc
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel

from ..config import PROJECT_ROOT, load_config
from . import hedges as Hm
from .stop_sweep import _exit

log = logging.getLogger(__name__)

T = 3
H = 252 * T
N_DRAWS = 100
RUIN_CAP = 0.10
PENALTY = 5.0
N_INIT, N_ITER = 16, 44
CUTS = [2012, 2014, 2016, 2018, 2020, 2022]
G = Hm.G
PRE: dict = {}


def decode(x):
    m = ["none", "trailing", "fixed"][min(int(x[0] * 3), 2)]
    return {"stop_mode": m, "stop_level": round(0.05 + 0.55 * x[1], 3), "reinvest": "nifty" if x[2] >= 0.5 else "cash",
            "brake_dd": None if x[3] >= 0.875 else round(0.10 + 0.40 * x[3], 3), "brake_cut": round(float(x[4]), 3),
            "bucket": round(0.5 * x[5], 3)}


def prepare(cfg):
    starts = Hm.build_inputs(cfg)
    cal, P, OF, LK, last_obs, col = G["cal"], G["P"], G["OF"], G["LK"], G["last_obs"], G["col"]
    for s in starts:
        i0 = cal.get_loc(s)
        if i0 < 260 or i0 + H > len(cal) - 1:
            continue
        seg = slice(i0, i0 + H + 1)
        if not np.isfinite(G["I"][seg]).all():
            continue
        tick = [t for t in G["by_start"][s] if t in col and np.isfinite(P[i0, col[t]]) and last_obs[col[t]] >= i0 + H]
        if len(tick) < 10:
            continue
        js = np.array([col[t] for t in tick])
        Wraw = P[seg, js] / P[i0, js]
        W = pd.DataFrame(Wraw).ffill().to_numpy()
        OFs = OF[seg, js]
        nt = Hm._next_tradable(np.isfinite(OFs) & np.isfinite(Wraw) & ~LK[seg, js])
        rng = np.random.default_rng([20261202, 10, T, i0, 11])
        picks = np.stack([rng.choice(len(js), 10, replace=False) for _ in range(N_DRAWS)])
        PRE[s] = dict(W=W.astype(np.float32), OF=OFs.astype(np.float32), nt=nt.astype(np.int16), C=G["cash"][seg],
                      I=G["I"][seg] / G["I"][i0], picks=picks)
    return sorted(PRE)


def eval_start(args):
    s, p = args
    d = PRE[s]
    W = d["W"].astype(np.float64)
    if p["stop_mode"] != "none":
        k = Hm.stop_signal(W, p["stop_level"], trailing=p["stop_mode"] == "trailing")
        W, _ = _exit(W, k, d["nt"].astype(np.int64), d["OF"].astype(np.float64), d["C"], d["I"], p["reinvest"])
    out = {}
    for n, picks in ((1, np.arange(W.shape[1])[:, None]), (10, d["picks"])):
        V = W[:, picks].mean(axis=2)
        if p["brake_dd"] is not None and p["brake_cut"] > 0:
            V = Hm.op_brake(V, d["C"], dd=p["brake_dd"], cut=p["brake_cut"])
        if p["bucket"] > 0:
            V = Hm.op_bucket(V, d["C"], p["bucket"])
        m = Hm.metrics(V, T)
        out[n] = (m["p50"], m["mlog"], m["p70"])
    return s, out


class Evaluator:
    def __init__(self, pool):
        self.pool = pool
        self.cache = {}

    def per_start(self, p, starts):
        key = json.dumps(p, sort_keys=True)
        have = self.cache.setdefault(key, {})
        todo = [s for s in starts if s not in have]
        for s, o in self.pool.map(eval_start, [(s, p) for s in todo], chunksize=4):
            have[s] = o
        return {s: have[s] for s in starts}

    def score(self, p, starts, n):
        r = self.per_start(p, starts)
        p50 = np.mean([r[s][n][0] for s in starts])
        g = np.exp(np.mean([r[s][n][1] for s in starts]) / T) - 1
        p70 = np.mean([r[s][n][2] for s in starts])
        return {"g": g, "p50": p50, "p70": p70, "obj": g - PENALTY * max(0.0, p50 - RUIN_CAP)}


def bayes_opt(ev, starts, n, seed):
    rng = np.random.default_rng(seed)
    X = qmc.Sobol(6, seed=seed).random(N_INIT)
    y = [ev.score(decode(x), starts, n)["obj"] for x in X]
    X = list(X)
    for it in range(N_ITER):
        gp = GaussianProcessRegressor(ConstantKernel(1.0) * Matern(length_scale=np.full(6, 0.3), nu=2.5)
                                      + WhiteKernel(1e-4), normalize_y=True, random_state=seed + it,
                                      n_restarts_optimizer=2)
        gp.fit(np.array(X), np.array(y))
        cand = rng.random((20000, 6))
        mu, sd = gp.predict(cand, return_std=True)
        best = max(y)
        z = (mu - best) / np.maximum(sd, 1e-9)
        ei = (mu - best) * norm.cdf(z) + sd * norm.pdf(z)
        x = cand[int(np.argmax(ei))]
        X.append(x)
        y.append(ev.score(decode(x), starts, n)["obj"])
    i = int(np.argmax(y))
    return decode(X[i]), y, [decode(x) for x in X]


BENCH = {"unhedged": {"stop_mode": "none", "stop_level": 0.3, "reinvest": "cash", "brake_dd": None, "brake_cut": 0.0,
                      "bucket": 0.0},
         "trail35_nifty": {"stop_mode": "trailing", "stop_level": 0.35, "reinvest": "nifty", "brake_dd": None,
                           "brake_cut": 0.0, "bucket": 0.0},
         "trail10_nifty": {"stop_mode": "trailing", "stop_level": 0.10, "reinvest": "nifty", "brake_dd": None,
                           "brake_cut": 0.0, "bucket": 0.0},
         "bucket30": {"stop_mode": "none", "stop_level": 0.3, "reinvest": "cash", "brake_dd": None, "brake_cut": 0.0,
                      "bucket": 0.30}}


def step_run():
    cfg = load_config()
    starts = prepare(cfg)
    log.info("%d start dates prepared", len(starts))
    S = pd.DatetimeIndex(starts)
    rows, traces = [], []
    with mp.get_context("fork").Pool(4) as pool:
        ev = Evaluator(pool)
        folds = [("full", S, S)]
        for t in CUTS:
            cut = pd.Timestamp(f"{t}-01-01")
            train = S[S + pd.DateOffset(years=T) < cut]
            test = S[(S >= cut) & (S < cut + pd.DateOffset(years=2))]
            if len(train) >= 24 and len(test):
                folds.append((str(t), train, test))
        for name, train, test in folds:
            for n in (1, 10):
                best, ys, xs = bayes_opt(ev, list(train), n, seed=1000 * n + (0 if name == "full" else int(name)))
                traces.append({"fold": name, "n": n, "objective": ys, "params": xs})
                cand = {"bo": best, **BENCH}
                for lab, p in cand.items():
                    tr = ev.score(p, list(train), n)
                    te = ev.score(p, list(test), n)
                    rows.append({"fold": name, "n": n, "rule": lab, "params": json.dumps(p), "n_train": len(train),
                                 "n_test": len(test), **{f"train_{k}": v for k, v in tr.items()},
                                 **{f"test_{k}": v for k, v in te.items()}})
                log.info("fold %s n=%d best %s", name, n, best)
        recs = []
        for name, train, test in folds[1:]:
            for n in (1, 10):
                for lab in ["bo", *BENCH]:
                    p = json.loads([r for r in rows if r["fold"] == name and r["n"] == n and r["rule"] == lab][0]["params"])
                    r = ev.per_start(p, list(test))
                    for s_ in test:
                        recs.append({"fold": name, "n": n, "rule": lab, "start_date": s_, "p50": r[s_][n][0],
                                     "mlog": r[s_][n][1], "p70": r[s_][n][2]})
    tdir = PROJECT_ROOT / cfg.outputs["tables_dir"] / "v5"
    pd.DataFrame(rows).to_csv(tdir / "bayes_opt_folds.csv", index=False)
    (tdir / "bayes_opt_traces.json").write_text(json.dumps(traces, default=str))
    pd.DataFrame(recs).to_csv(tdir / "bayes_opt_oos_per_start.csv", index=False)


def step_tables():
    from ..empirical import newey_west_se
    cfg = load_config()
    tdir = PROJECT_ROOT / cfg.outputs["tables_dir"] / "v5"
    f = pd.read_csv(tdir / "bayes_opt_folds.csv")
    o = pd.read_csv(tdir / "bayes_opt_oos_per_start.csv", parse_dates=["start_date"])
    lab = {"bo": "Bayesian-optimised", "unhedged": "Unhedged", "trail35_nifty": "Trail 35%, to Nifty",
           "trail10_nifty": "Trail 10%, to Nifty", "bucket30": "T-bill bucket 30%"}
    rows = {}
    for n in (1, 10):
        full = f[(f["fold"] == "full") & (f["n"] == n)].set_index("rule")
        base = o[(o["n"] == n) & (o["rule"] == "unhedged")].set_index("start_date")
        for r in ["bo", "unhedged", "trail35_nifty", "trail10_nifty", "bucket30"]:
            g = o[(o["n"] == n) & (o["rule"] == r)].set_index("start_date")
            d = (g["mlog"] - base.loc[g.index, "mlog"]).to_numpy() / T
            wf = f[(f["fold"] != "full") & (f["n"] == n) & (f["rule"] == r)]
            ins = np.average(wf["train_g"], weights=wf["n_test"])
            rows[(f"{'1 stock' if n == 1 else '10 stocks'}", lab[r])] = {
                "IS CAGR": f"{full.loc[r, 'train_g'] * 100:.1f}",
                "IS P(halve)": f"{full.loc[r, 'train_p50'] * 100:.1f}",
                "WF train CAGR": f"{ins * 100:.1f}",
                "OOS CAGR": f"{(np.exp(g['mlog'].mean() / T) - 1) * 100:.1f}",
                "OOS P(halve)": f"{g['p50'].mean() * 100:.1f}",
                "OOS vs unhedged (SE)": "--" if r == "unhedged" else f"{d.mean() * 100:+.1f} ({newey_west_se(d, 12 * T) * 100:.1f})"}
    df = pd.DataFrame(rows).T
    df.index.names = ["Portfolio", "Rule"]
    from ..tables import write
    write(df, cfg, "v5_tab_bayes_opt", "Bayesian optimisation of a combined protection rule for 3-year return with "
          "P(halve) $\\le$ 10\\%: in-sample and walk-forward out-of-sample results.", "tab:bayesopt",
          "The rule jointly chooses stop type and level, where stop proceeds go (T-bills or Nifty 50), a portfolio "
          "brake (trigger and share sold) and a ring-fenced T-bill bucket; objective = expected geometric return "
          "$\\exp(E\\log W_T/T)-1$ minus 5 $\\times$ any excess of P(halve) over 10\\%; Gaussian-process optimiser "
          "with expected improvement, 60 evaluations. IS: in sample, optimised and evaluated on all start dates. WF: walk-forward; OOS: out of sample. "
          "Walk-forward: for each cut-off year 2012, 2014, ..., 2022, tuned on start dates whose 3-year window ends "
          "before the cut-off and tested on start dates in the following two years; train CAGR is the in-sample value "
          "on each fold's training set, weighted by test size. OOS vs unhedged: difference in expected geometric "
          "return on the pooled test start dates, Newey--West SE (lag 36). Benchmarks are fixed in advance.")
    from .latex import fit
    fit("v5_tab_bayes_opt")
    ch = f[f["rule"] == "bo"][["fold", "n", "params", "train_g", "train_p50", "test_g", "test_p50"]]
    ch.to_csv(tdir / "bayes_opt_chosen.csv", index=False)
    with pd.option_context("display.width", 250, "display.max_colwidth", 200):
        print(df.to_string()); print(ch.to_string(index=False))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    for st in sys.argv[1:] or ["run", "tables"]:
        {"run": step_run, "tables": step_tables}[st]()
