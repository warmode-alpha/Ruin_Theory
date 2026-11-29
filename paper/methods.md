# Methods (working draft)

Living document; each phase adds its section. Written to be adapted into the paper's methodology. Numbers marked † are produced by code and also recorded in `experimental_log.md`.

## 1. Data

### 1.1 Universe
- Current constituents of the Nifty 500 index, NSE file `ind_nifty500list.csv`, downloaded 2026-11-29 (501 securities†, including one REIT).
- Membership history is not available from free sources; `in_universe_from/to` are therefore unknown.

### 1.2 Prices
- Source: Yahoo Finance via `yfinance` 1.8.0, symbols `<NSE symbol>.NS`, 2005-01-03 to 2026-11-27†.
- Field used for wealth: **adjusted close** (split- and dividend-adjusted), so price relatives approximate total returns with dividends reinvested.
- Benchmark for beta: Nifty 50 (`^NSEI`). Yahoo history starts **2007-09-17**†, so beta is estimated on the overlap only.
- Vendor returned no data for 1 security (BAGMANE, a 2025 REIT listing)†.

### 1.3 Trading calendar
A date counts as an NSE trading day if at least 20% of stocks with a price history spanning that date have a price on it. This removes stray vendor dates and keeps genuine special sessions. Result: 5,406 trading days†, about 247 per year. Horizons use the configured 252 days per year, so a "10-year" horizon (2,520 days) spans about 10.2 calendar years.

### 1.4 Cleaning rules (config `data.cleaning`)
| Rule | Value | Treatment |
|---|---|---|
| Non-positive price | — | set to missing, logged (`invalid_prices.csv`) |
| Short gap | ≤ 5 trading days | forward-filled (zero return), volume = 0, flagged `ffilled` |
| Long gap | > 5 trading days | left missing, logged (`gaps_long.csv`); 1 stock† |
| Large move | abs(daily adj. return) > 60% | flagged for review (`large_moves.csv`), not altered |
| Minimum history | ≥ 3 years | otherwise excluded |
| Zero-volume share | ≤ 5% of observed days | otherwise excluded |
| Liquidity | median daily traded value ≥ ₹1 crore | otherwise excluded |

Current outcome: 402 included, 64 short history, 24 low traded value, 10 zero volume, 1 no data†. **Two rules are under review (see 1.6).**

### 1.5 Survivorship bias
The free dataset contains only firms that survived and, as of 2026, rank among India's 500 largest. This is selection on the outcome we study.

Evidence from NSE's own delisting register (`delisted.csv`, covering 2005-01 to 2020-11 only; later delistings are not published in that file):

| Delisting type (2005–2020) | Firms | Firms with any Yahoo price data |
|---|---|---|
| Compulsory delisting | 123 | 0 |
| Liquidation | 99 | 0 |
| Voluntary delisting | 78 | 1 |

All 222 compulsory or liquidation delistings are absent from the vendor's data, and these are the firms most likely to have breached any ruin barrier†. In addition, 314 of the current constituents† listed after January 2005. They enter the sample only because they later succeeded.

**Direction of bias.** Every mechanism above removes paths that end in large losses. Empirical P(ruin) from this dataset is therefore a **lower bound**. The gap between models and data is understated whenever models underestimate ruin, and overstated whenever they overestimate it. The loader (`ruin.data.base.PriceSource`) accepts any source with a `delisted` flag, so the analysis can be re-run unchanged on a survivorship-free database such as CMIE Prowess or Refinitiv.

### 1.6 Open data-quality issues (pending author decision)
1. **Vendor price spikes.** On 2005-07-28, 48 stocks show a single zero-volume price that is 2–109× the surrounding prices and reverts the next day. This is a vendor artifact.
2. **Mis-timed or missing split and bonus adjustments.** These are persistent level shifts with no reversal, for example around 2006-12-18 / 2007-09-19 and on 2024-01-01 for CGCL, GPIL and MOTILALOFS. Left uncorrected, they create spurious ruin events.
3. **Demergers** (e.g. BAJAJFINSV 2008, JSL 2015, VEDL 2026, HEGAM 2026). The price drop reflects value distributed as new shares, not a loss to the shareholder.
4. **Genuine wipe-outs** (e.g. PATANJALI, formerly Ruchi Soya, after its insolvency resolution in 2020) must be kept.
5. **Missing volume.** Yahoo reports volume = 0 for whole years (e.g. NESTLEIND, ABBOTINDIA 2005–2009), so the zero-volume rule excludes liquid blue chips.
6. **Liquidity rule look-ahead and inflation.** A full-history median of nominal traded value penalises stocks with long histories (e.g. SOLARINDS, SCHAEFFLER).
