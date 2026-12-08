"""v10: a practical ruin-protection framework, validated out of sample on survivorship-free Prowess data.

Three parts, each tested with information available at the purchase date only (trailing 2 years):

1. Ruin formula (zero-drift GBM first passage on monthly volatility)
       P(lose L within T) = 2 * Phi( ln(1 - L) / (sigma_m * sqrt(T)) )
   sigma_m = annualised SD of overlapping 21-day log returns of the equal-weight portfolio over the trailing
   504 trading days (monthly returns carry the persistence that daily volatility misses; v4).
   No fitted parameters, so every forecast is out of sample.

2. Sizing rule (static T-bill bucket, never rebalanced). With a share f in stocks, total wealth loses L only if
   the stock sleeve falls to 1 - L / f (cash >= 1). Setting the formula's probability for that sleeve loss equal
   to a ruin budget alpha gives
       f* = min(1, L / (1 - exp(-z * sigma_m * sqrt(T)))),   z = Phi^-1(1 - alpha / 2)
   Default alpha = 5%, L = 50%, T = investment horizon.

3. Stock selection screens (point in time at s) and a stop rule:
       big250   NSE market-cap rank <= 250 (Large + Mid, SEBI)
       top100   rank <= 100
       nosurv   not under any NSE surveillance measure now or in the past 12 months (starts from 2014)
       noknife  close not more than 50% below its trailing 252-day high
       nopenny  not a penny (close < Rs 10) or SME-platform stock
       lowvol   trailing monthly volatility <= cross-sectional median
       combo    big250 & nosurv & noknife & nopenny (pre-specified, not tuned)
       combo_lv combo & lowvol;  core_lv  combo_lv without nosurv (available from 2007, covers 2008)
   stop: 20% trailing stop from the running peak; signal at a close, sold at the next close (0.2% cost),
   proceeds to the Nifty 50 TRI; the stock is bought back when it closes at or above its pre-stop peak;
   exit for good (to the Nifty) when the stock enters T2T or GSM (known from 2013).

Investor: equal-weight buy-and-hold of n stocks bought at the close of each monthly start s, 100 random
portfolios per start (single stock: 100 random eligible stocks). Ruin = total wealth touches 1 - L on any daily
close within T. Exits are held at the last price x (1 + delta) (v3 rules). Starts from Aug 2007.

Usage: python -m ruin.v10.framework run      (~10-15 min on 4 cores; needs `python -m ruin download`,
                                            `clean --skip-audit`, `python -m ruin.v4.run panel`)
Outputs: outputs/tables/v10/units.parquet (git-ignored), *.csv summaries.
"""
from __future__ import annotations

import logging
import multiprocessing as mp
import sys

import numpy as np
import pandas as pd
from scipy.special import ndtr, ndtri

from ..config import PROJECT_ROOT, load_config

log = logging.getLogger(__name__)

OUT = PROJECT_ROOT / "outputs" / "tables" / "v10"
COST = 0.002
D = 100
EST = 504
HORIZONS = (1, 3, 5)
LOSSES = (0.3, 0.5)
ALPHA = 0.05
SURV_START = pd.Timestamp("2014-01-01")
FIRST_START = pd.Timestamp("2007-08-01")
CAL_SIZES = (1, 5, 10, 20, 30)
SCREENS = ("all", "big250", "top100", "nosurv", "noknife", "nopenny", "lowvol", "combo", "combo_lv", "core_lv")
STRAT_SIZES = (1, 10, 20)
G: dict = {}


def p_ruin(sigma, T, L):
    """Zero-drift GBM probability that the minimum within T falls to 1 - L."""
    sig = np.maximum(np.asarray(sigma, float), 1e-6)
    return np.minimum(1.0, 2 * ndtr(np.log(1 - L) / (sig * np.sqrt(T))))


def f_star(sigma, T, L=0.5, alpha=ALPHA):
    """Largest stock share whose static T-bill bucket keeps P(total wealth loses L within T) <= alpha."""
    z = ndtri(1 - alpha / 2)
    k = np.exp(-z * np.maximum(np.asarray(sigma, float), 1e-6) * np.sqrt(T))
    return np.minimum(1.0, L / (1 - k))


def setup(cfg):
    from ..v4.exits import daily_cash_index
    from ..data import external as X
    proc = cfg.data.processed_dir
    prices = pd.read_parquet(proc / "adj_close_wide.parquet")
    cal = prices.index
    P = prices.ffill().to_numpy(float)
    G["P"], G["cal"], G["tick"] = P, cal, np.array(prices.columns)
    G["col"] = {t: j for j, t in enumerate(prices.columns)}
    obs = prices.notna().to_numpy()
    G["last_obs"] = np.array([np.max(np.where(obs[:, j])[0]) for j in range(P.shape[1])])
    G["first_obs"] = np.array([np.min(np.where(obs[:, j])[0]) for j in range(P.shape[1])])
    G["I"] = pd.read_parquet(proc / "benchmark_clean.parquet")["adj_close"].reindex(cal).ffill().to_numpy(float)
    G["C"] = daily_cash_index(cal, cfg.data.reference_dir / "india_3m_interbank_fred.csv").to_numpy(float)
    elig = pd.read_parquet(proc / "eligibility.parquet")
    eg = elig[elig["eligible"]]
    G["by_start"] = {s: g["ticker"].tolist() for s, g in eg.groupby("start_date")}
    ch = pd.read_parquet(proc / "v4_chars.parquet")
    G["chars"] = {s: g.set_index("ticker") for s, g in ch.groupby("start_date")}
    sv, _ = X.load("surveillance")
    sv = X.attach_ticker(sv)
    sv = sv[sv["ticker"].notna()]
    iv = X.surveillance_intervals(sv.assign(id=sv["ticker"]))
    starts = [s for s in G["by_start"] if s >= SURV_START]
    fl = X.surveillance_at(iv, starts)
    G["surv"] = {s: set(g["id"]) for s, g in fl.groupby("start_date")}
    hard = iv[iv["measure"].isin(["T2T", "GSM"])]
    G["hard"] = {t: np.sort(pd.DatetimeIndex(g["start"]).values) for t, g in hard.groupby("id")}
    return sorted(s for s in G["by_start"] if s >= FIRST_START)


def monthly_vol(R):
    """R: (t, k) daily log returns -> annualised SD of overlapping 21-day sums, per column."""
    cs = np.vstack([np.zeros((1, R.shape[1])), np.cumsum(R, axis=0)])
    m = cs[21:] - cs[:-21]
    return m.std(axis=0, ddof=1) * np.sqrt(252 / 21)


def stop_paths(Y, In, kexit, trail=0.20):
    """Per-stock wealth under the stop rule. Y: (H+1, N) price relatives, In: (H+1,) Nifty relative,
    kexit: (N,) day index of a permanent T2T/GSM exit signal (H+1 = none)."""
    H1, N = Y.shape
    held = np.ones(N, bool)
    forced = np.zeros(N, bool)
    us, ui = np.ones(N), np.zeros(N)
    peak, ref = np.ones(N), np.full(N, np.inf)
    ps, pb = np.zeros(N, bool), np.zeros(N, bool)
    V = np.ones((H1, N))
    for t in range(1, H1):
        y, ix = Y[t], In[t]
        val = np.where(held, us * y, ui * ix)
        s = ps & held
        if s.any():
            ui[s] = val[s] * (1 - COST) / ix
            held[s] = False
            ref[s] = peak[s]
        b = pb & ~held & ~forced
        if b.any():
            us[b] = val[b] * (1 - COST) / y[b]
            held[b] = True
            peak[b] = y[b]
        val = np.where(held, us * y, ui * ix)
        V[t] = val
        peak = np.where(held, np.maximum(peak, y), peak)
        hit = t >= kexit
        forced |= hit
        ps = held & ((y <= (1 - trail) * peak) | hit)
        pb = ~held & ~forced & (y >= ref)
    return V


def run_start(s):
    P, cal, col = G["P"], G["cal"], G["col"]
    i0 = cal.get_loc(s)
    Hd = {T: 252 * T for T in HORIZONS}
    feas = [T for T in HORIZONS if i0 + Hd[T] <= len(cal) - 1]
    if not feas or i0 < EST:
        return []
    Hm = Hd[max(feas)]
    tick = np.array([t for t in G["by_start"][s] if t in col and np.isfinite(P[i0, col[t]])])
    js = np.array([col[t] for t in tick])
    # trailing estimation data
    W = P[i0 - EST:i0 + 1, js]
    R = np.diff(np.log(W), axis=0)
    have = np.isfinite(R)
    R0 = np.where(have, R, 0.0)
    sig_m_stock = np.array([monthly_vol(R0[have[:, k].argmax():, [k]])[0] if have[:, k].sum() > 150 else np.nan
                            for k in range(len(js))])
    hi = np.nanmax(W[-253:], axis=0)
    knife = W[-1] < 0.5 * hi
    chars = G["chars"].get(s)
    rank = chars["mcap_rank"].reindex(tick).to_numpy(float) if chars is not None else np.full(len(tick), np.nan)
    penny = (chars["penny"].reindex(tick).fillna(False) | chars["sme"].reindex(tick).fillna(False)).to_numpy(bool) \
        if chars is not None else np.zeros(len(tick), bool)
    surv_ok = s >= SURV_START
    flag = G["surv"].get(s, set())
    nosurv = np.array([t not in flag for t in tick])
    med = np.nanmedian(sig_m_stock)
    masks = {
        "all": np.ones(len(tick), bool),
        "big250": rank <= 250,
        "top100": rank <= 100,
        "nosurv": nosurv,
        "noknife": ~knife,
        "nopenny": ~penny,
        "lowvol": sig_m_stock <= med,
    }
    masks["combo"] = masks["big250"] & masks["nosurv"] & masks["noknife"] & masks["nopenny"]
    masks["combo_lv"] = masks["combo"] & masks["lowvol"]
    masks["core_lv"] = masks["big250"] & masks["noknife"] & masks["nopenny"] & masks["lowvol"]
    fin = np.isfinite(sig_m_stock)
    # forward paths
    Y = P[i0:i0 + Hm + 1, js] / P[i0, js]
    In = G["I"][i0:i0 + Hm + 1] / G["I"][i0]
    Cn = G["C"][i0:i0 + Hm + 1] / G["C"][i0]
    kexit = np.full(len(js), Hm + 1)
    seg = cal[i0:i0 + Hm + 1].values
    for k, t in enumerate(tick):
        d = G["hard"].get(t)
        if d is not None:
            nx = d[d > seg[0]]
            if len(nx) and nx[0] <= seg[-1]:
                kexit[k] = np.searchsorted(seg, nx[0])
    Ystop = None
    rows = []
    rng = np.random.default_rng([20261208, i0])
    for scr in SCREENS:
        if scr in ("nosurv", "combo", "combo_lv") and not surv_ok:
            continue
        cand = np.where(masks[scr] & fin)[0]
        sizes = CAL_SIZES if scr == "all" else ((1, 10, 20) if scr in ("combo", "combo_lv", "core_lv") else (1, 10))
        for n in sizes:
            if len(cand) < max(2 * n, 10):
                continue
            picks = np.stack([rng.choice(cand, n, replace=False) for _ in range(D)])
            # trailing EW portfolio volatility (daily-rebalanced proxy) from available returns
            cnt = have[:, picks].sum(axis=2)
            Rp = np.log1p(np.where(cnt > 0, (np.expm1(R0)[:, picks]).sum(axis=2) / np.maximum(cnt, 1), 0.0))
            sig_m = monthly_vol(Rp)
            sig_d = Rp.std(axis=0, ddof=1) * np.sqrt(252)
            Yp = Y[:, picks].mean(axis=2)
            strat = {"hold": Yp}
            do_strat = scr in ("all", "combo", "combo_lv", "core_lv") and n in STRAT_SIZES
            if do_strat:
                if Ystop is None:
                    Ystop = stop_paths(Y, In, kexit)
                strat["stop"] = Ystop[:, picks].mean(axis=2)
            for T in feas:
                H = Hd[T]
                fs = f_star(sig_m, T)
                variants = {"hold": (strat["hold"], 1.0)}
                if do_strat:
                    variants.update({"bucket30": (strat["hold"], 0.7), "formula": (strat["hold"], fs),
                                     "formula_a01": (strat["hold"], f_star(sig_m, T, alpha=0.01)),
                                     "formula_a10": (strat["hold"], f_star(sig_m, T, alpha=0.10)),
                                     "stop": (strat["stop"], 1.0), "formula_stop": (strat["stop"], fs)})
                for name, (V, f) in variants.items():
                    Vt = f * V[:H + 1] + (1 - f) * Cn[:H + 1, None]
                    mn = Vt[1:].min(axis=0)
                    term = np.maximum(Vt[H], 1e-3)
                    rec = dict(start=s, T=T, n=n, screen=scr, strat=name, draw=np.arange(D),
                               sig_m=sig_m, sig_d=sig_d, f=np.broadcast_to(f, (D,)).astype(float),
                               logW=np.log(term), surv_ok=surv_ok)
                    for L in LOSSES:
                        rec[f"r{int(L*100)}"] = mn <= 1 - L
                    rows.append(pd.DataFrame(rec))
    return rows


def step_run(workers=4):
    cfg = load_config()
    starts = setup(cfg)
    log.info("starts %d (%s .. %s)", len(starts), starts[0].date(), starts[-1].date())
    with mp.get_context("fork").Pool(workers) as pool:
        res = pool.map(run_start, starts, chunksize=1)
    df = pd.concat([r for rr in res for r in rr], ignore_index=True)
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_parquet(OUT / "units.parquet", index=False)
    log.info("rows %d", len(df))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    for a in sys.argv[1:] or ["run"]:
        {"run": step_run}[a]()
