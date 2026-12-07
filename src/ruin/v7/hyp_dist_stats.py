"""Index-level dispersion and downside-risk statistics: India vs Brazil, China, Indonesia (Dec 2026).

Yahoo Finance price indices (no survivorship issue at index level; price, not total return, except Ibovespa).
Common window 2007-09-24 .. latest (start of Nifty Midcap 50 history is the binding one for India small/mid).
Metrics on daily log returns (annualised) and on calendar-month simple returns:
  SD, MAD (mean absolute deviation about the mean), MAD/SD (normal = 0.798), semi-deviation below the mean,
  downside deviation below zero, up/down SD ratio, skew, excess kurtosis, 5% VaR / CVaR (monthly),
  max drawdown, share of days >30% below the running peak, longest such spell, P(halving within 5y) across
  daily start dates, variance ratios (1m, 3m, 1y), monthly AC(1) and down-month AC (P(down | prior down)).
Both local currency and USD.
Usage: python -m ruin.v7.hyp_dist_stats  -> outputs/tables/v7/hyp_dist_stats.csv
"""
import numpy as np
import pandas as pd
import yfinance as yf

from ..config import PROJECT_ROOT

OUT = PROJECT_ROOT / "outputs" / "tables" / "v7"
SER = {  # label: (ticker, market, fx)
    "India Nifty 50": ("^NSEI", "india", "INR=X"),
    "India Nifty 500": ("^CRSLDX", "india", "INR=X"),
    "India Smallcap 250": ("NIFTYSMLCAP250.NS", "india", "INR=X"),
    "Brazil Ibovespa": ("^BVSP", "brazil", "BRL=X"),
    "China SSE Composite": ("000001.SS", "china", "CNY=X"),
    "China SZSE Component": ("399001.SZ", "china", "CNY=X"),
    "Indonesia JCI": ("^JKSE", "indonesia", "IDR=X"),
}
START = "2007-09-24"


def stats(p: pd.Series) -> dict:
    p = p.dropna()
    r = np.log(p).diff().dropna()
    m = p.resample("ME").last().pct_change().dropna()
    a = np.sqrt(252)
    sd = r.std() * a
    mad = (r - r.mean()).abs().mean() * a
    semi = np.sqrt(((r[r < r.mean()] - r.mean()) ** 2).sum() / len(r)) * a
    dd0 = np.sqrt((np.minimum(r, 0) ** 2).mean()) * a
    up = np.sqrt((np.maximum(r - r.mean(), 0) ** 2).sum() / len(r)) * a
    w = p / p.cummax()
    under = (w < 0.7).to_numpy()
    best = sp = 0
    for u in under:
        sp = sp + 1 if u else 0
        best = max(best, sp)
    lv = r.to_numpy()

    def vr(k):
        y = np.add.reduceat(lv, np.arange(0, len(lv), k))[:-1]
        return y.var() / (k * lv.var())
    mu = lv.mean()

    def svr(k, sign):
        y = np.add.reduceat(lv, np.arange(0, len(lv), k))[:-1]
        return np.mean(np.maximum(sign * (y - k * mu), 0) ** 2) / (k * np.mean(np.maximum(sign * (lv - mu), 0) ** 2))
    pv = p.to_numpy()
    h = 1260
    halve = [pv[i + 1:i + h + 1].min() <= 0.5 * pv[i] for i in range(len(pv) - h)]
    var5 = m.quantile(0.05)
    down = (m < 0).astype(int)
    p_dd = ((down.shift(1) == 1) & (down == 1)).sum() / max((down.shift(1) == 1).sum(), 1)
    cagr = (pv[-1] / pv[0]) ** (252 / len(pv)) - 1
    return dict(cagr=cagr, sd=sd, mad=mad, mad_sd=mad / sd, semidev=semi, downdev0=dd0, up_down_ratio=up / semi,
                sortino=cagr / dd0, m_sd=m.std() * np.sqrt(12), m_skew=m.skew(), m_exkurt=m.kurt(), m_var5=var5,
                m_cvar5=m[m <= var5].mean(), maxdd=1 - w.min(), frac_below30=under.mean(), longest_below30=best,
                p_halve_5y=np.mean(halve), vr1m=vr(21), vr3m=vr(63), vr1y=vr(252), dvr3m=svr(63, -1), uvr3m=svr(63, 1), dvr1y=svr(252, -1), uvr1y=svr(252, 1), m_ac1=m.autocorr(1),
                p_down_after_down=p_dd, p_down=down.mean())


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    tick = [v[0] for v in SER.values()] + sorted({v[2] for v in SER.values()})
    d = yf.download(tick, start="2005-01-01", auto_adjust=True, progress=False)["Close"]
    d.to_parquet(PROJECT_ROOT / "data" / "raw" / "xmarket" / "hyp_dist_prices.parquet")  # git-ignored
    rows = []
    for lab, (t, mk, fx) in SER.items():
        p = d[t].dropna()
        p = p[p.index >= START]
        f = d[fx].dropna()
        f = f[(f / f.rolling(11, center=True, min_periods=3).median() - 1).abs() < 0.1]  # Yahoo FX spikes
        f = f.reindex(p.index.union(f.index)).ffill().reindex(p.index)
        for cur, s in (("local", p), ("usd", p / f)):
            rows.append(dict(series=lab, market=mk, currency=cur, start=str(p.index[0].date()),
                             end=str(p.index[-1].date()), **stats(s)))
    t = pd.DataFrame(rows)
    t.to_csv(OUT / "hyp_dist_stats.csv", index=False)
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 20)
    print(t[t.currency == "local"].set_index("series").drop(columns=["market", "currency", "start", "end"]).T.round(3))
    print(t[t.currency == "usd"].set_index("series")[["cagr", "sd", "semidev", "maxdd", "frac_below30",
                                                      "p_halve_5y"]].round(3))


if __name__ == "__main__":
    main()
