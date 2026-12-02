"""Hedging backtest: which practical levers cut first-passage ruin for concentrated Indian equity
portfolios, and what they cost.

Design (same population, paths and ruin definition as the v4 paper)
  * Survivorship-free CMIE Prowess total-return prices (adj_close_wide, exits held at last price x
    (1 + delta)); liquidity-eligible stocks at each monthly start date; full-horizon rule.
  * Investor: equal-weight buy-and-hold portfolio of n in {1, 5, 10} stocks bought at the close of the
    start date s. n = 1 uses every eligible stock; n > 1 uses ``N_DRAWS`` random portfolios per start.
  * Ruin: total wealth (stocks + cash + options) touches 1 - b, b in {50%, 70%, 90%}, on any daily close
    within T in {1, 3, 5, 10} years.
  * Every decision uses information available at the decision time only.

Levers (stock-level levers transform each stock's wealth path; portfolio-level levers act on the
portfolio path, so they compose):
  stop_tr30     30% trailing stop on each stock (signal at a close, sold at the next open on which the
                stock trades and is not locked at its lower circuit; 0.2% cost; proceeds earn the cash rate)
  stop_tr30_close  same, filled at the triggering close (unachievable; isolates the gap/circuit loss)
  stop_fx30     sell when a stock is 30% below cost
  brake20       portfolio brake: when total wealth is 20% below its running peak, sell half of every
                position at the next close (one-day delay stands in for an open fill; 0.2% cost); no re-entry
  nifty_put     roll quarterly 10%-OTM Nifty 50 puts, notional = 100% of wealth at each roll, premium paid
                by selling stock pro rata. Black-Scholes prices; implied vol = 1.15 x trailing realised
                Nifty vol (mean of 21- and 63-day), floor 11%, +4 vol points of put skew; 3% of premium
                round-trip spread; dividend yield 1.3% (price index = TRI x exp(-qt)). Marked to model daily
                with the roll-date vol (no vol spike in crashes, so the daily mark understates the hedge).
  nifty_put_x1.5  same with premiums x1.5 (expensive-protection sensitivity)
  nifty_collar  nifty_put plus a sold 10%-OTM quarterly call (call vol = realised x 1.15 - 2 points)
  ss_put        protective 15%-OTM quarterly put on each stock that is in the F&O segment (proxy: point-in-
                time market-cap rank <= 200 at s); implied vol = 1.10 x max(63-day, 252-day realised) + 3 skew
                points, floor 20%; 5% spread. Others stay unhedged.
  surv_screen   do not buy a stock under any NSE surveillance measure (ASM, GSM, trade-for-trade) now or
                in the past 12 months (starts from Jan 2014; circulars collected from 2013)
  surv_exit     surv_screen and sell at the next open after a held stock enters a surveillance measure
  del_exit      sell at the next open after NSE announces the stock's removal from the Nifty 500
  screens       surv_exit + del_exit
  voltgt20      monthly volatility targeting: equity share = min(1, 20% / trailing 63-day portfolio vol),
                rest in cash; 0.2% cost on the traded amount
  qkelly        quarter Kelly: equity share = min(1, 0.25 x 6% / sigma^2) (6% assumed equity premium)
  bucket20/30   20% / 30% of wealth in a ring-fenced T-bill bucket, never rebalanced
  combinations  of the above (see STRATEGIES)

Promoter pledging is NOT tested: the only pledge data is a 30-Sep-2026 snapshot, after the last price
(30-Sep-2026), so no backtest without look-ahead is possible.
"""
from __future__ import annotations

import logging
import multiprocessing as mp

import numpy as np
import pandas as pd
from scipy.special import ndtr

log = logging.getLogger(__name__)

COST = 0.002
N_DRAWS = 300
SIZES = (1, 5, 10)
HORIZONS = (1, 3, 5, 10)
LEVELS = (0.5, 0.3, 0.1)              # wealth levels for 50/70/90% loss
ROLL = 63                              # quarterly option rolls (trading days)
Q_DIV = 0.013
SURV_START = pd.Timestamp("2014-01-01")
FNO_RANK = 200

# name -> (stock-level variant, population, portfolio ops)
STRATEGIES = {
    "base": ("base", "all", ()),
    "stop_tr30": ("tr30", "all", ()),
    "stop_tr30_close": ("tr30_close", "all", ()),
    "stop_tr20": ("tr20", "all", ()),
    "stop_fx30": ("fx30", "all", ()),
    "brake20": ("base", "all", ("brake",)),
    "nifty_put": ("base", "all", ("put",)),
    "nifty_put_x1.5": ("base", "all", ("put15",)),
    "nifty_collar": ("base", "all", ("collar",)),
    "ss_put": ("sput", "all", ()),
    "del_exit": ("del", "all", ()),
    "surv_screen": ("base", "scr", ()),
    "surv_exit": ("surv", "scr", ()),
    "screens": ("survdel", "scr", ()),
    "voltgt20": ("base", "all", ("vt",)),
    "qkelly": ("base", "all", ("qk",)),
    "bucket20": ("base", "all", ("b20",)),
    "bucket30": ("base", "all", ("b30",)),
    "C1_screens+stop": ("survdel_tr30", "scr", ()),
    "C2_screens+stop+bucket20": ("survdel_tr30", "scr", ("b20",)),
    "C3_screens+brake+collar": ("survdel", "scr", ("brake", "collar")),
    "C4_screens+voltgt20": ("survdel", "scr", ("vt",)),
    "C5_screens+stop+collar+bucket20": ("survdel_tr30", "scr", ("collar", "b20")),
    "C6_screens+ss_put+nifty_put": ("survdel_sput", "scr", ("put",)),
    "C7_stop+bucket20": ("tr30", "all", ("b20",)),
    "C8_brake+nifty_put": ("base", "all", ("brake", "put")),
    "index_nifty50": ("index", "all", ()),
}

G: dict = {}


# ---------------------------------------------------------------------------
# option pricing
# ---------------------------------------------------------------------------
def bs_put(S, K, tau, r, q, v):
    tau = np.maximum(tau, 1e-9)
    sv = v * np.sqrt(tau)
    d1 = (np.log(S / K) + (r - q + 0.5 * v * v) * tau) / sv
    d2 = d1 - sv
    p = K * np.exp(-r * tau) * ndtr(-d2) - S * np.exp(-q * tau) * ndtr(-d1)
    return np.where(tau <= 1e-8, np.maximum(K - S, 0.0), p)


def bs_call(S, K, tau, r, q, v):
    return bs_put(S, K, tau, r, q, v) + S * np.exp(-q * np.maximum(tau, 0)) - K * np.exp(-r * np.maximum(tau, 0))


# ---------------------------------------------------------------------------
# stock-level transforms
# ---------------------------------------------------------------------------
def _next_tradable(trad: np.ndarray) -> np.ndarray:
    """nt[u, p] = first row >= u at which stock p is tradable (H+1 if none)."""
    H1 = trad.shape[0]
    idx = np.where(trad, np.arange(H1)[:, None], H1)
    return np.minimum.accumulate(idx[::-1], axis=0)[::-1]


def exit_transform(W, k, nt, OFs, C, ideal=False):
    """Sell each stock after its first signal day k (-1 = never). Returns new paths and fill diagnostics."""
    H = W.shape[0] - 1
    out = W.copy()
    trig = k >= 0
    if ideal:
        u = np.where(trig, k, H + 1)
        fv = np.where(trig, W[np.clip(u, 0, H), np.arange(W.shape[1])], np.nan)
    else:
        kk = np.clip(k + 1, 0, H)
        u = np.where(trig & (k + 1 <= H), nt[kk, np.arange(W.shape[1])], H + 1)
        uu = np.clip(u, 0, H)
        fv = np.where(u <= H, W[uu, np.arange(W.shape[1])] * OFs[uu, np.arange(W.shape[1])], np.nan)
    sold = u <= H
    rows = np.arange(H + 1)[:, None]
    uu = np.clip(u, 0, H)
    cash_path = (fv * (1 - COST))[None, :] * C[:, None] / C[uu][None, :]
    out = np.where(sold[None, :] & (rows >= u[None, :]), cash_path, out)
    return out, sold, fv, u


def first_signal(mask):
    any_ = mask.any(axis=0)
    return np.where(any_, mask.argmax(axis=0), -1)


def stop_signal(W, d, trailing=True):
    ref = np.fmax.accumulate(np.vstack([np.ones((1, W.shape[1])), W[1:]]), axis=0) if trailing else 1.0
    m = W <= (1 - d) * ref
    m[0] = False
    return first_signal(m)


def event_signal(dates_by_ticker, tickers, cal_seg):
    """Signal row = first trading row whose date >= first event date in (s, s+H]."""
    k = np.full(len(tickers), -1)
    lo, hi = cal_seg[0], cal_seg[-1]
    for p, t in enumerate(tickers):
        ev = dates_by_ticker.get(t)
        if ev is None:
            continue
        e = ev[(ev > lo) & (ev <= hi)]
        if len(e):
            k[p] = int(np.searchsorted(cal_seg.values, e[0].to_datetime64()))
    return k


def single_stock_put(W, rv, rates, fno, moneyness=0.85, spread=0.05):
    """Protective quarterly put on each F&O stock (columns with fno True). W relative prices (H+1, N)."""
    H = W.shape[0] - 1
    out = W.copy()
    cols = np.where(fno)[0]
    if len(cols) == 0:
        return out, 0.0
    S = W[:, cols]
    rv = rv[:, cols]
    V = np.empty_like(S)
    h = np.ones(len(cols))
    V[0] = 1.0
    prem_paid = []
    r0 = 0
    while r0 < H:
        r1 = min(r0 + ROLL, H)
        Sr = S[r0]
        K = moneyness * Sr
        iv = rv[r0]
        rr = rates[r0]
        tau0 = ROLL / 252
        p0 = bs_put(Sr, K, tau0, rr, 0.0, iv) * (1 + spread)
        Vr = V[r0]
        h = Vr / (Sr + p0)
        prem_paid.append(np.nanmean(h * p0 / Vr))
        t = np.arange(r0 + 1, r1 + 1)
        tau = (ROLL - (t - r0)) / 252
        pv = bs_put(S[t], K[None, :], tau[:, None], rr, 0.0, iv[None, :])
        V[t] = h[None, :] * (S[t] + pv)
        r0 = r1
    out[:, cols] = V
    return out, float(np.mean(prem_paid)) * 252 / ROLL


def stock_variants(i0, H, js, tick):
    P, OF, LK, cal, Ccash = G["P"], G["OF"], G["LK"], G["cal"], G["cash"]
    seg = slice(i0, i0 + H + 1)
    Wraw = P[seg, js] / P[i0, js]
    obs = np.isfinite(Wraw)
    W = pd.DataFrame(Wraw).ffill().to_numpy()
    OFs = OF[seg, js]
    trad = np.isfinite(OFs) & obs & ~LK[seg, js]
    nt = _next_tradable(trad)
    C = Ccash[seg]
    cal_seg = cal[seg]
    out, diag = {"base": W}, {}
    k_tr30 = stop_signal(W, 0.30)
    out["tr30"], sold, fv, u = exit_transform(W, k_tr30, nt, OFs, C)
    lvl = 0.70 * np.fmax.accumulate(np.vstack([np.ones((1, W.shape[1])), W[1:]]), axis=0)
    trig_lvl = np.where(k_tr30 >= 0, lvl[np.clip(k_tr30, 0, H), np.arange(W.shape[1])], np.nan)
    diag["tr30"] = dict(k=k_tr30, u=u, fill_vs_stop=fv / trig_lvl, delay=u - k_tr30)
    out["tr30_close"] = exit_transform(W, k_tr30, nt, OFs, C, ideal=True)[0]
    out["tr20"] = exit_transform(W, stop_signal(W, 0.20), nt, OFs, C)[0]
    out["fx30"] = exit_transform(W, stop_signal(W, 0.30, trailing=False), nt, OFs, C)[0]
    k_del = event_signal(G["del_dates"], tick, cal_seg)
    out["del"] = exit_transform(W, k_del, nt, OFs, C)[0]
    diag["k_del"] = k_del
    # single-stock puts (F&O proxy)
    rv = np.nan_to_num(G["RVS"][i0:i0 + H + 1, js], nan=0.6)
    rv = np.maximum(rv * 1.10 + 0.03, 0.20)
    fno = G["fno"].get(cal[i0], set())
    fmask = np.array([t in fno for t in tick])
    out["sput"], diag["sput_prem"] = single_stock_put(W, rv, G["rate"][seg], fmask)
    diag["sput_cover"] = fmask.mean()
    if cal[i0] >= SURV_START:
        k_s = event_signal(G["surv_dates"], tick, cal_seg)
        diag["k_surv"] = k_s
        out["surv"] = exit_transform(W, k_s, nt, OFs, C)[0]
        k_sd = np.where((k_s >= 0) & (k_del >= 0), np.minimum(k_s, k_del), np.maximum(k_s, k_del))
        out["survdel"] = exit_transform(W, k_sd, nt, OFs, C)[0]
        k_all = np.where((k_sd >= 0) & (k_tr30 >= 0), np.minimum(k_sd, k_tr30), np.maximum(k_sd, k_tr30))
        out["survdel_tr30"] = exit_transform(W, k_all, nt, OFs, C)[0]
        out["survdel_sput"] = single_stock_put(out["survdel"], rv, G["rate"][seg], fmask)[0]
    return out, diag


# ---------------------------------------------------------------------------
# portfolio-level operations (Y: (H+1, D) wealth of the sleeve, Y[0] = 1)
# ---------------------------------------------------------------------------
def op_bucket(Y, C, b):
    return (1 - b) * Y + b * (C / C[0])[:, None]


def op_brake(Y, C, dd=0.20, cut=0.5):
    H = Y.shape[0] - 1
    cm = np.fmax.accumulate(Y, axis=0)
    hit = Y <= (1 - dd) * cm
    hit[0] = False
    k = first_signal(hit)
    u = np.where((k >= 0) & (k + 1 <= H), k + 1, H + 1)
    uu = np.clip(u, 0, H)
    D = np.arange(Y.shape[1])
    Yu = Y[uu, D]
    rows = np.arange(H + 1)[:, None]
    after = (1 - cut) * Y + cut * Yu[None, :] * (1 - COST) * C[:, None] / C[uu][None, :]
    return np.where(rows >= u[None, :], after, Y)


def op_options(Y, opt, hr=1.0, collar=False, mult=1.0):
    """Quarterly Nifty put (and optionally call) overlay. opt: per-start dict of per-roll arrays."""
    H = Y.shape[0] - 1
    V = np.empty_like(Y)
    V[0] = 1.0
    for (r0, r1, pn, cn) in opt["rolls"]:
        if r0 >= H:
            break
        r1 = min(r1, H)
        Vr = V[r0]
        prem = hr * Vr * (pn[0] * mult * (1 + opt["spread"]))
        if collar:
            prem -= hr * Vr * cn[0] * (1 - opt["spread"])
        a = (Vr - prem) / Y[r0]
        t = np.arange(r0 + 1, r1 + 1)
        pay = pn[1:r1 - r0 + 1] - (cn[1:r1 - r0 + 1] if collar else 0.0)
        V[t] = a[None, :] * Y[t] + hr * Vr[None, :] * pay[:, None]
    return V


def op_voltarget(Y, Ypre, C, kind="vt", tgt=0.20, premium=0.06, step=21):
    H = Y.shape[0] - 1
    lr = np.diff(np.log(np.vstack([Ypre[:-1] / Ypre[-1], Y])), axis=0)   # pre-window then window
    npre = Ypre.shape[0] - 1
    V = np.empty_like(Y)
    V[0] = 1.0
    f_cur = None
    r0 = 0
    while r0 < H:
        r1 = min(r0 + step, H)
        win = lr[npre + r0 - 63: npre + r0]
        sig = np.nanstd(win, axis=0) * np.sqrt(252)
        sig = np.where(np.isfinite(sig) & (sig > 1e-4), sig, 1.0)
        f = np.minimum(1.0, tgt / sig) if kind == "vt" else np.minimum(1.0, 0.25 * premium / sig ** 2)
        Vr = V[r0]
        if f_cur is None:
            Vr = Vr * (1 - COST * f)                  # buy the initial equity sleeve (cost as in a stop)
        else:
            eq_now = f_cur                            # drifted equity share
            Vr = Vr * (1 - COST * np.abs(f - eq_now))
        t = np.arange(r0 + 1, r1 + 1)
        V[t] = Vr[None, :] * (f[None, :] * Y[t] / Y[r0][None, :] + (1 - f[None, :]) * (C[t] / C[r0])[:, None])
        eq_end = Vr * f * Y[r1] / Y[r0]
        f_cur = eq_end / V[r1]
        r0 = r1
    return V


def nifty_rolls(i0, H, ivmult=1.0):
    """Per-unit-notional Nifty put/call value paths for each quarterly roll in the window."""
    I, rate, rvn = G["I"], G["rate"], G["RVN"]
    cal = G["cal"]
    t_years = (cal[i0:i0 + H + 1] - cal[i0]).days.values / 365.0
    N = I[i0:i0 + H + 1] / I[i0] * np.exp(-Q_DIV * t_years)
    rolls = []
    r0 = 0
    while r0 < H:
        r1 = min(r0 + ROLL, H)
        atm = max(0.11, 1.15 * rvn[i0 + r0])
        ivp, ivc = atm + 0.04, max(0.08, atm - 0.02)
        rr = rate[i0 + r0]
        t = np.arange(r0, r0 + ROLL + 1)
        tt = np.clip(t, 0, H)
        tau = (ROLL - (t - r0)) / 252
        Nt = N[tt]
        pn = bs_put(Nt, 0.90 * N[r0], tau, rr, Q_DIV, ivp) / N[r0]
        cn = bs_call(Nt, 1.10 * N[r0], tau, rr, Q_DIV, ivc) / N[r0]
        rolls.append((r0, r0 + ROLL, pn, cn))
        r0 = r1
    prem = np.mean([p[2][0] for p in rolls]) * 252 / ROLL
    callp = np.mean([p[3][0] for p in rolls]) * 252 / ROLL
    return {"rolls": rolls, "spread": 0.03, "put_prem_pa": prem, "call_prem_pa": callp}


# ---------------------------------------------------------------------------
# metrics
# ---------------------------------------------------------------------------
def metrics(V, T):
    H = V.shape[0] - 1
    mn = np.nanmin(V[1:], axis=0)
    term = V[H]
    tf = np.maximum(term, 0.01)
    r = {f"p{int(round((1 - L) * 100))}": float(np.mean(mn <= L)) for L in LEVELS}
    r.update(mean=float(term.mean()), median=float(np.median(term)), ce2=float(1 / np.mean(1 / tf)),
             mlog=float(np.mean(np.log(tf))), p_loss=float(np.mean(term < 1)))
    return r


# ---------------------------------------------------------------------------
# per start
# ---------------------------------------------------------------------------
def run_start(s):
    cal, P, last_obs, col = G["cal"], G["P"], G["last_obs"], G["col"]
    i0 = cal.get_loc(s)
    members = G["by_start"][s]
    Hd = {T: 252 * T for T in HORIZONS}
    feas = [T for T in HORIZONS if i0 + Hd[T] <= len(cal) - 1]
    if not feas or i0 < 260:
        return [], []
    Hmax = Hd[max(feas)]
    if not np.isfinite(G["I"][i0:i0 + Hmax + 1]).all():
        return [], []
    tick_all = np.array([t for t in members if t in col and np.isfinite(P[i0, col[t]])])
    js_all = np.array([col[t] for t in tick_all])
    sv, diag = stock_variants(i0, Hmax, js_all, tick_all)
    scr_ok = s >= SURV_START
    flagged = G["surv_screen"].get(s, set())
    in_scr = np.array([t not in flagged for t in tick_all])
    C = G["cash"][i0:i0 + Hmax + 1]
    opt = nifty_rolls(i0, Hmax)
    pre = P[i0 - 63:i0 + 1, js_all]
    pre = pd.DataFrame(pre / pre[0]).ffill().bfill().to_numpy()
    idx_path = G["I"][i0:i0 + Hmax + 1] / G["I"][i0]
    rows, drows = [], []
    for T in feas:
        H = Hd[T]
        ok = last_obs[js_all] >= i0 + H
        for n in SIZES:
            for pop in ("all", "scr"):
                if pop == "scr" and not scr_ok:
                    continue
                cand = np.where(ok & (in_scr if pop == "scr" else True))[0]
                if len(cand) < max(n, 2):
                    continue
                if n == 1:
                    picks = cand[:, None]
                else:
                    rng = np.random.default_rng([20261202, n, T, i0, pop == "scr"])
                    picks = np.stack([rng.choice(cand, n, replace=False) for _ in range(N_DRAWS)])
                Ypre = pre[:, picks].mean(axis=2)
                cache = {}
                for name, (var, p_, ops) in STRATEGIES.items():
                    if p_ != pop:
                        continue
                    if var == "index":
                        if n != 1:
                            continue
                        V = idx_path[:H + 1, None]
                    else:
                        if var not in sv:
                            continue
                        if var not in cache:
                            cache[var] = sv[var][:H + 1][:, picks].mean(axis=2)
                        V = cache[var]
                    for o in ops:
                        if o == "brake":
                            V = op_brake(V, C[:H + 1])
                        elif o == "put":
                            V = op_options(V, opt)
                        elif o == "put15":
                            V = op_options(V, opt, mult=1.5)
                        elif o == "collar":
                            V = op_options(V, opt, collar=True)
                        elif o in ("vt", "qk"):
                            V = op_voltarget(V, Ypre, C[:H + 1], kind=o)
                        elif o == "b20":
                            V = op_bucket(V, C[:H + 1], 0.20)
                        elif o == "b30":
                            V = op_bucket(V, C[:H + 1], 0.30)
                    rows.append({"start_date": s, "T": T, "n": n, "strategy": name, "n_paths": V.shape[1],
                                 **metrics(V, T)})
        # stop diagnostics on single stocks, 1-year windows only (each stock-year once)
        if T == 1:
            d = diag["tr30"]
            sub = ok
            trig = (d["k"] >= 0) & (d["k"] <= H)
            sold = trig & (d["u"] <= H)
            ks = diag.get("k_surv")
            drows.append({"start_date": s, "n_stocks": int(sub.sum()),
                          "trig_rate": float(trig[sub].mean()),
                          "unsold_rate": float((trig & ~sold)[sub].mean()),
                          "fill_ratios": d["fill_vs_stop"][sub & sold].tolist(),
                          "delays": d["delay"][sub & sold].tolist(),
                          "tickers": tick_all[sub & sold].tolist(),
                          "del_rate": float(((diag["k_del"] >= 0) & (diag["k_del"] <= H))[sub].mean()),
                          "surv_rate": float(((ks >= 0) & (ks <= H))[sub & in_scr].mean()) if ks is not None else np.nan,
                          "sput_cover": diag["sput_cover"], "sput_prem_pa": diag["sput_prem"],
                          "put_prem_pa": opt["put_prem_pa"], "call_prem_pa": opt["call_prem_pa"],
                          "screen_excluded": float((~in_scr)[ok].mean()) if scr_ok else np.nan})
    log.info("start %s done", s.date())
    return rows, drows


# ---------------------------------------------------------------------------
# inputs
# ---------------------------------------------------------------------------
def build_inputs(cfg):
    from ..v4.exits import daily_cash_index
    from ..data import external as X
    proc = cfg.data.processed_dir
    prices = pd.read_parquet(proc / "adj_close_wide.parquet")
    cal = prices.index
    elig = pd.read_parquet(proc / "eligibility.parquet")
    of = pd.read_parquet(proc / "v4_open_frac.parquet").reindex(index=cal, columns=prices.columns)
    lk = pd.read_parquet(proc / "v4_locked.parquet").reindex(index=cal, columns=prices.columns).fillna(False)
    chars = pd.read_parquet(proc / "v4_chars.parquet")
    bench = pd.read_parquet(proc / "benchmark_clean.parquet")["adj_close"].reindex(cal).ffill()
    cash = daily_cash_index(cal, cfg.data.reference_dir / "india_3m_interbank_fred.csv")
    P = prices.to_numpy(float)
    G["P"], G["cal"], G["col"] = P, cal, {t: j for j, t in enumerate(prices.columns)}
    G["OF"], G["LK"] = of.to_numpy(float), lk.to_numpy(bool)
    G["last_obs"] = np.array([np.max(np.where(np.isfinite(P[:, j]))[0]) for j in range(P.shape[1])])
    G["I"], G["cash"] = bench.to_numpy(float), cash.to_numpy(float)
    gap = np.diff(cal.values).astype("timedelta64[D]").astype(float)
    g = cash.to_numpy()
    rate = np.concatenate([[np.nan], np.log(g[1:] / g[:-1]) * 365 / gap])
    G["rate"] = pd.Series(rate).bfill().rolling(21, min_periods=1).mean().to_numpy()
    lr = np.log(prices.ffill()).diff()
    lr = lr.where(prices.notna())
    rv63 = lr.rolling(63, min_periods=40).std() * np.sqrt(252)
    rv252 = lr.rolling(252, min_periods=120).std() * np.sqrt(252)
    G["RVS"] = np.fmax(rv63.to_numpy(), rv252.to_numpy())
    nl = np.log(bench).diff()
    G["RVN"] = (0.5 * nl.rolling(21).std() + 0.5 * nl.rolling(63).std()).bfill().to_numpy() * np.sqrt(252)
    eg = elig[elig["eligible"]]
    G["by_start"] = {s: g_["ticker"].tolist() for s, g_ in eg.groupby("start_date")}
    G["fno"] = {s: set(g_.loc[g_["mcap_rank"] <= FNO_RANK, "ticker"]) for s, g_ in chars.groupby("start_date")}
    # surveillance: entry dates per ticker, and the purchase screen (in force now or in the past 12 months)
    sv, _ = X.load("surveillance")
    sv = X.attach_ticker(sv)
    sv = sv[sv["ticker"].notna()]
    iv = X.surveillance_intervals(sv.assign(id=sv["ticker"]))
    G["surv_dates"] = {t: np.sort(g_["start"].unique()).astype("datetime64[ns]") for t, g_ in iv.groupby("id")}
    G["surv_dates"] = {t: pd.DatetimeIndex(v) for t, v in G["surv_dates"].items()}
    starts = [s for s in G["by_start"] if s >= SURV_START]
    fl = X.surveillance_at(iv, starts)
    G["surv_screen"] = {s: set(g_["id"]) for s, g_ in fl.groupby("start_date")}
    # Nifty 500 deletions, known on the announcement date
    c, _ = X.load("index_changes")
    c = X.attach_ticker(c, by_name=True)
    c = c[(c["index_name"].str.upper() == "NIFTY 500") & (c["action"] == "REMOVE") & c["ticker"].notna()]
    c = c.assign(known=c["announcement_date"].fillna(c["effective_date"]))
    G["del_dates"] = {t: pd.DatetimeIndex(np.sort(g_["known"].unique())) for t, g_ in c.groupby("ticker")}
    return sorted(G["by_start"])


def run_all(cfg, workers=4, starts=None):
    all_starts = build_inputs(cfg)
    starts = starts or all_starts
    with mp.get_context("fork").Pool(workers) as pool:
        res = pool.map(run_start, starts, chunksize=1)
    rows = [r for a, _ in res for r in a]
    drows = [r for _, b in res for r in b]
    return pd.DataFrame(rows), drows
