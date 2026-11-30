# v3: Prowess survivorship-free rerun — changes, assumptions and reasoning

Date: 2026-11-30. Branch `claude/project-thread-ibimri`. Every number below is produced by code
(`paper/experimental_log.md`, `outputs/tables/`). v2 (Yahoo, Nifty 500 survivors) is archived in
`outputs/archive_yfinance_v2/`.

## 1. Data checks on the export
| Check | Result |
|---|---|
| Parts | 29 of 29 zips, 29 CSVs; rows 8,459,145 NSE + 15,894,784 BSE, matching the export note exactly |
| Duplicates (company, date) | 0 |
| Prices ≤ 0 | 0 |
| Window | 2005-08-01 to **2026-09-30** (latest Prowess vintage; 2026-10-01..11-27 not released yet) |
| Prowess `returns` on ex-dividend days | equals (close + DPS)/previous close in 99.8% of 13,476 rows: **dividends included** |
| Prowess `returns` on unflagged days | equals the close ratio except 643 rows; 597 are a placeholder 1.0000 after a gap |
| Demergers (XA) | adjusted for some firms (Adani 2015, Vedanta 2026), not others (JSL 2015, IDFC 2015, Tata Motors 2025, HEG 2026) |
| Zero-volume days | absent: Prowess stores no row when a stock does not trade |
| Delisting reason | no field; inferred from the "[MERGED]" tag, NSE's delisting list and the M&A file |
| Cross-check vs Yahoo (494 common stocks) | median daily-return correlation 0.997 |

## 2. Changes and reasoning
| # | Change | Why |
|---|---|---|
| 1 | New loader `src/ruin/data/prowess_source.py`; `config data.source: prowess` | Plugs Prowess into the existing `PriceSource` interface, so every later phase runs unchanged |
| 2 | Universe = every company with NSE prices (3,843) | Spec option A. Point-in-time liquidity rules decide eligibility, not today's index membership |
| 3 | NSE only, no BSE splicing | Switching exchange mid-series mixes two price records; BSE-only firms are mostly too illiquid to pass the ₹1 crore filter |
| 4 | Total-return index: close ratio on unflagged days, Prowess `returns` on flagged ex-dates | Close ratio is exact where nothing happened; Prowess `returns` carry the split/bonus/dividend adjustment. Avoids the 643 bad vendor returns |
| 5 | Flagged ex-date with Prowess |return| > 35% → ex-day return set to 0 (91 dates) | Unadjusted demergers / capital reductions would create fake 40–90% crashes. Same rule as v2's manual demerger fix. Costs one day's true return |
| 6 | Exited stocks (660) held at last price × (1 + δ) after the last trade | Without this the full-horizon rule silently drops every firm that fails inside the horizon, i.e. survivorship bias again. Shumway (1997) |
| 7 | δ = 0 for mergers/voluntary offers, −30% otherwise; sensitivity 0, −100%, survivors-only | Holders of merged firms are paid about market; −30% is Shumway's estimate for performance delistings. The sensitivity bounds the assumption |
| 8 | Min history 3 years → 0.5 years | A 3-year full-sample rule uses the future: it removes firms because they died young. 0.5 years = eligibility's own minimum |
| 9 | Gap-jump truncation switched off | In Yahoo the pre-gap price was frozen/mis-scaled. In Prowess a big move after a suspension is a real collapse; truncating it would delete ruin events |
| 10 | Eligibility: a listed day without a row = no-trade day; traded value = Prowess turnover | Keeps the v2 liquidity definition meaningful when the vendor omits no-trade days |
| 11 | Portfolio members in a long gap valued at last trade | One suspended member no longer blanks the portfolio's wealth path; single-stock results unchanged |
| 12 | Benchmark: Nifty 50 Total Returns Index (from 2005-08) | Consistent with total-return stock prices; v2's price index started only in 2007-09 |
| 13 | v2 manual Yahoo corrections not applied (empty Prowess file) | They fixed Yahoo-specific errors |
| 14 | Models fitted only for the 2,134 stocks that enter an empirical population | Others carry zero weight in the aggregation; saves about 40 minutes, results unchanged |
| 15 | Risk measures computed on observed prices only | The post-exit cash value is an assumption, not a market price |
| 16 | New experimental log; v2 log, tables and methods archived | Keeps v3 numbers clean for the paper while preserving v2 for the survivorship comparison |
| 17 | Tests: `tests/test_prowess.py` (index rules, delisting extension, mark-to-last-trade); min-history test updated | Covers every new rule |

## 3. Assumptions to be aware of
1. **Delisting return** −30% for non-merger exits. Results barely move between 0% and −100% (§4).
2. **Exit classification** is inferred; 328 of 660 exits have no recorded reason beyond a delisting date, a suspension, or simply no more trades.
3. **Data end 2026-09-30**, two months short of the requested end.
4. **Demerger ex-days** assume wealth unchanged.
5. **Spike rule** removes 589 one-day reversing moves, mostly penny stocks alternating by one tick. A genuine one-day dip that fully reverses is lost.
6. **SME-platform stocks** cannot be separated in the export; they are kept and are mostly filtered out by the liquidity rule.
7. **Raw Prowess data is licensed** and is not committed to git.

## 4. Headline results (v3 vs v2)
| Cell | v2 Yahoo survivors | v3 Prowess | v3 survivors-only |
|---|---|---|---|
| 1 stock, 50% loss, 10y | 36.8% | **57.0%** | 51.7% |
| 1 stock, 90% loss, 10y | 3.4% | **21.0%** | 12.6% |
| 1 stock, 70% loss, 1y | 2.1% | **5.4%** | 4.0% |
| 10 stocks, 50% loss, 10y | 7.8% | **22.5%** | 18.9% |
| 10 stocks, 50% loss, 1y | 2.8% | **5.2%** | 4.7% |

Delisting return δ = 0 vs −100%: no cell moves by more than 1 pp.

| Model ÷ empirical (95% CI) | v2 | v3 |
|---|---|---|
| GBM, 1 stock, 50%/10y | 0.70 (0.55–0.90) | 0.82 (0.70–0.97) |
| GBM, 1 stock, 70%/1y | 0.16 (0.06–0.45) | 0.33 (0.17–0.66) |
| GBM, 10 stocks, 50%/1y | 0.01 | 0.18 (0.04–0.74) |
| GBM, 10 stocks, 50%/10y | 0.09 (0.03–0.30) | 0.75 (0.32–1.74) |
| Block bootstrap, portfolios, 50% | 0.26–0.79 | 0.64–1.12 |

What changed in the story:
1. Ruin is far more common than the survivor sample suggested, especially deep (90%) losses.
2. Models still underestimate, most at short horizons and deep barriers, but at long horizons the gap is smaller and often within the CI. Models fitted to the full sample now see the failed firms' crashes too.
3. Beta is nearly useless for ranking ruin risk (ρ 0.12–0.16, v2 0.45–0.56). SD/VaR/CVaR stay at about 0.7.
4. Trailing stops with reinvestment in the Nifty 50 TRI now beat buy-and-hold on median 10-year wealth (2.89× vs 2.11×), reversing v2.

The LaTeX draft (`paper/latex/`) still carries v2 numbers; redrafting is the next step.
