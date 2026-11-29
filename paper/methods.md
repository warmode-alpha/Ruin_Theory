# Methods (working draft)

Living document; each phase adds its section. Written to be adapted into the paper's methodology. Numbers marked † are produced by code and recorded in `experimental_log.md`.

## 1. Data

### 1.1 Universe
- Current constituents of the Nifty 500, NSE file `ind_nifty500list.csv`, downloaded 2026-11-29: 501 securities†, including one REIT.
- Free sources provide no membership history. The universe is therefore today's snapshot (see 1.7).

### 1.2 Prices and snapshot
- Source: Yahoo Finance via `yfinance` 1.8.0, symbols `<NSE symbol>.NS`, downloaded 2026-11-29. The vendor returned no data for 1 security (BAGMANE, a 2025 REIT listing)†.
- Wealth uses the **adjusted close** (split- and dividend-adjusted), so price relatives approximate total returns with dividends reinvested.
- Benchmark for beta: Nifty 50 (`^NSEI`). Yahoo history starts **2007-09-17**†, so beta uses 2007-09 onward.
- Yahoo revises history over time. The exact raw download is committed in compressed form at `data/snapshots/20261129/` so every result can be reproduced.

### 1.3 Sample period and calendar
- **Analysis sample: 2005-08-01 to 2026-11-27**†. Before August 2005 the vendor series has widespread scaling errors: on 2005-07-28, 48 stocks show prices 2–109× normal, and several have mis-scaled multi-month windows. Starting the sample after this removes the problem at a cost of 7 months.
- Trading calendar: a date counts as an NSE trading day if at least 20% of stocks alive on that date (between their first and last price) have a price. This removes stray vendor dates and keeps genuine sessions. Result: 5,260 trading days†, or 246.7 per calendar year†. Horizons use the configured 252 days per year, so "T years" spans about 1.02·T calendar years.

### 1.4 Vendor-error corrections (automatic, logged in `vendor_fixes.csv`)
Applied in this order, per stock:

| Rule | Definition | Treatment | Rationale |
|---|---|---|---|
| Invalid price | price ≤ 0 | set missing | not a valid quote |
| Stale block | ≥ 5 consecutive days with zero volume **and** an unchanged price | set missing; a block at the start of a stock's history moves its start date | The vendor stopped updating. Blocks lasting 1–3 years were found (e.g. NESTLEIND flat for 813 days). A real price cannot stay identical with no trades for weeks. |
| One-day spike | abs(daily return) > 35% and the next price returns to within [0.8, 1.25]× the previous price | set missing | A single bad print that fully reverses. A genuine 35% one-day move almost never fully reverses the next day. |
| Gap-jump truncation | the first observed move after a gap of more than 5 days exceeds 35% | drop the history before the gap | The pre-gap level is a frozen, often mis-scaled vendor price, and the true move across the outage cannot be verified. Applied to 4 stocks† (NESTLEIND, ABBOTINDIA, GVT&D, J&KBANK). Verified genuine events are exempt. |

Totals: 7,097 stale rows (32 stocks), 5 spikes (4 stocks), 2,214 rows removed by gap-jump truncation†.

### 1.5 Corporate-action corrections (manual, `corporate_actions_manual.csv`)
Every remaining daily move above 35% was checked individually, using web sources (URLs stored per row) or the vendor's own split records. Corrections act on the adjusted close only. `close × volume`, the traded value, is left unchanged because vendor split errors scale price and volume in opposite directions.

| Action | Count | Treatment | Examples |
|---|---|---|---|
| Unadjusted split or bonus | 6 | prices before the event × 1/k | RADICO, ELECON (1:5 splits); ZYDUSLIFE (1:1 bonus); CGCL, GPIL, MOTILALOFS (factor 4/5/4; the vendor placed the break at 2024-01-01 instead of the true ex-dates) |
| Split adjusted twice | 6 | prices before the event × k | ABB, CGPOWER, GLENMARK, SUPREMEIND, THERMAX, VOLTAS: the vendor recorded split k and the price jumps up about k× on that day |
| Mis-scaled window | 3 | window × k | ARE&M, GMDCLTD (between a vendor glitch date and the recorded split); ZENSARTECH (3 days at half level) |
| Unreliable early history | 12 | history starts at the event | listing-date errors (KEC, TITAGARH, CDSL); parent-company history attached to a demerged firm (BAJAJFINSV, BAJAJ-AUTO, ZFCVINDIA); unverifiable early segments (ANANTRAJ, KPIL, PIDILITIND, JBMA, KIRLOSENG, CASTROLIND) |
| Demerger | 7 | prices before the ex-date scaled so the ex-date return is 0 | BAJAJHLDNG 2008, ADANIENT 2015, JSL 2015, ABREL 2019, TMPV 2025, VEDL 2026, HEGAM 2026 |
| Genuine, kept | 5 | none | PATANJALI (Ruchi Soya insolvency, 2020), YESBANK (2020), SUZLON (2008), IDEA (2020), POLICYBZR (2026) |

**Demerger assumption.** The value of the spun-off shares on the ex-date is not observed: the new shares list weeks later and are absent from the dataset. We assume the holder's total wealth is unchanged on the ex-date. This removes a spurious 40–65% "loss" and costs one day's true return. The alternative, apportioning by the company's cost-of-acquisition ratio, uses book values and implied a −33% ex-day return for VEDL, so we rejected it.

**Residual.** Nineteen moves above 35% remain†. All 5 downward moves are the verified genuine events above. The 14 upward moves are known rallies (2017 PSU bank recapitalisation, the 2020 Yes Bank rescue and Covid rebound, Zee–Sony 2021, Vodafone Idea) or high-volume moves we could not verify (CHAMBLFERT 2007, STLTECH 2008, CGPOWER 2006, HAVELLS 2009, VTL 2005). Upward errors cannot create false ruin events, but they slightly inflate volatility estimates.

### 1.6 Missing data, volume, and eligibility
- **Gaps:** gaps of 5 days or fewer are forward-filled (zero return, flagged). Longer gaps stay missing: 23 included stocks have at least one†. Ruin is checked only on observed days; wealth after a gap uses the next observed price (Phase 3).
- **Volume semantics:**
  - zero volume with an unchanged price is a genuine no-trade day;
  - zero volume with a changed price means the vendor has the price but not the volume, so volume is treated as missing.
  Without this distinction, years of missing vendor volume would have excluded liquid blue chips such as Nestlé and Hindustan Zinc.
- **Static exclusion:** fewer than 3 years (756 days) of observed prices (64 stocks†); no vendor data (1 stock). **436 stocks remain†.**
- **Point-in-time eligibility.** Evaluated at each of 256 monthly start dates (the first trading day of each month)†, using only the trailing 252 trading days:
  1. a price exists on the start date;
  2. at least 126 days with known volume;
  3. no-trade days ≤ 5% of days with known volume;
  4. median traded value ≥ ₹1 crore in 2026 rupees, deflated by India's CPI (World Bank FP.CPI.TOTL, annual, 2010 = 100). The 2026 CPI is extrapolated at the 2025 inflation rate. The threshold rises from ₹27.7 lakh in 2005 to ₹1 crore in 2026†.

  Rationale: the full-history nominal median used earlier penalised long-lived stocks (Solar Industries and Schaeffler were excluded) and used future information.
- **Consequence:** the liquidity test needs 126 days of history, so the first eligible start date is about February 2006. The average number of eligible stocks per start date grows from about 144 (2006) to 436 (2026)†. Totals: 72,351 eligible stock-months; 9,483 stock-months fail on traded value, 2,861 on insufficient volume data and 196 on zero volume†.

### 1.7 Survivorship bias
The dataset contains only firms that survived and that rank among India's 500 largest in 2026. This is selection on the outcome we study.

| NSE delisting type, 2005–2020 (from NSE `delisted.csv`; the file is not updated after 2020-11) | Firms | With any Yahoo data |
|---|---|---|
| Compulsory delisting | 123 | 0 |
| Liquidation | 99 | 0 |
| Voluntary delisting | 78 | 1 |

All 222 compulsory delistings and liquidations are absent†. These are the firms most likely to have hit a ruin barrier. In addition, 314 of today's constituents† listed after January 2005 and are included only because they later succeeded. Truncating unreliable early histories (1.4–1.5) removes some pre-event paths but adds no survivors.

**Direction of bias.** Every mechanism removes paths that end in large losses, so empirical P(ruin) is a **lower bound**. If a model's P(ruin) is below this lower bound, the true underestimation is at least as large as measured. The loader interface (`ruin.data.base.PriceSource`) accepts a dataset that includes delisted stocks, so the analysis can be re-run unchanged on a survivorship-free database such as CMIE Prowess.
