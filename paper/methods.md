# Methods

Written to be adapted into the paper's methodology section. Numbers marked † are produced by code and recorded in `experimental_log.md`. Never edit them by hand; rerun the pipeline instead.

## 0. Reproducibility
- **Code:** Python 3.13 package `ruin` (`src/ruin/`). Exact versions are pinned in `requirements.txt`: numpy 2.5.5, pandas 3.1.1, scipy 1.18.1, arch 9.0.0, matplotlib 3.11.2, pyarrow 26.0.1 (yfinance 1.8.0 only for the archived v2 data).
- **Parameters:** every parameter is in `config/config.yaml`. Each run copies the config, git commit and package versions to `outputs/logs/<timestamp>_<stage>/`.
- **Randomness:** one master seed (20261129). Every random task (portfolio draws, each model × unit simulation) uses its own stream derived from (seed, task name, unit), so results do not depend on run order or the number of parallel workers.
- **Raw data:** v3 uses the licensed CMIE Prowess export, kept in `data/raw/prowess/` (git-ignored, not redistributed; §1.2). The v2 Yahoo download remains committed at `data/snapshots/20261129/`.
- **Full pipeline:**
  - `python -m ruin download` (Prowess: ingests the zip parts in `data/raw/prowess/zips/`);
  - `clean`, `empirical` and `models`;
  - `python -m ruin.empirical_pipeline delisting` (delisting sensitivity);
  - `python -m ruin.robustness merton_thr_mc`, `python -m ruin.robustness bootstrap_mc` and `python -m ruin.extended_sizes`;
  - `python -m ruin.mitigation_pipeline` and `python -m ruin.exit_reinvest` (Phase 7);
  - `compare` and `paper`.
  The run takes about 1 hour on 4 cores.
- **Tests:** `pytest` runs 51 tests covering first-passage logic, the GBM closed form (reflection principle, limits, daily-step Monte Carlo agreement), cleaning rules, corporate-action corrections, estimators and the comparison statistics.

## 1. Data (v3: CMIE Prowess, survivorship-free)

The v2 data (Yahoo Finance, current Nifty 500 survivors) and its methods text are archived at `outputs/archive_yfinance_v2/` (`methods_v2.md`, `tables/`, `experimental_log.md`). v2 results are used only to measure how much survivorship and universe choice change the answer.

### 1.1 Universe
- **Source:** CMIE Prowess dx, vintage 2026-09-30. Company master (batch 132885) of all 10,049 companies in the "listed on BSE & NSE superset", including delisted, suspended, merged and liquidated firms. Daily prices (batch 132886) for the same company set.
- **Universe:** every company with at least one NSE price row in the window: **3,843 companies**†. This is the spec's option A (all NSE-listed equities). Eligibility at each start date is then decided by the point-in-time liquidity rules (§1.6), not by today's index membership.
- **One exchange per company (NSE).** BSE prices are not spliced in where NSE is missing, because switching exchange mid-series mixes two price records. BSE-only companies (mostly tiny, illiquid firms that the liquidity rule would exclude anyway) are outside the universe.
- **Tickers:** the NSE symbol, or `SYMBOL_cocode` when a symbol was reused by two companies.

### 1.2 Prices: total-return index
- **Window delivered:** 2005-08-01 to **2026-09-30**† (the latest Prowess vintage; the requested end 2026-11-27 is not yet released). 8,459,145 NSE company-day rows†.
- **Gross daily return** g_t used to build the index A_t = Π g_u:
  - on days **without** an ex-date flag, g_t = close_t / close_{t−1} (raw closing prices);
  - on **flagged** ex-dates (XD dividend, XB bonus, SS split, XR rights, XA arrangement, CS consolidation …), g_t = Prowess `returns`, which is adjusted for the corporate action.
- **Dividends are included.** On 13,476 NSE ex-dividend rows with a matching dividend record, Prowess `returns` equals (close_t + DPS)/close_{t−1} in 99.8% of cases. A_t is therefore split-, bonus-, rights- and dividend-adjusted, the same definition as Yahoo's Adj Close in v2.
- **Why not Prowess `returns` on every day:** on unflagged days it equals the raw close ratio except in 643 rows (471 firms). 597 of these are a placeholder 1.0000 on the first day after a trading gap although the price moved; 46 disagree for no recorded reason. The raw close ratio is exact on those days (logged in `prowess_return_fixes.csv`).
- **Volume and traded value:** traded quantity, and Prowess turnover (₹ million × 10⁶). Prowess stores **no row on a day without trades** (§1.6).
- **Benchmark:** Nifty 50 **Total Returns Index** (NSE), 2005-08-01 onwards. v2 used the Nifty 50 price index from Yahoo, available only from 2007-09.
- **Validation against v2:** 494 of the 500 v2 stocks match by NSE symbol. The median correlation of daily log returns between the Prowess index and the raw Yahoo series is 0.997 (interquartile range 0.994–0.998)†.
- **Licensing:** raw Prowess files are licensed and are not committed. They stay in `data/raw/prowess/` (git-ignored); `python -m ruin download` rebuilds every derived file from the 29 zip parts.

### 1.3 Sample period and calendar
- **Analysis sample: 2005-08-01 to 2026-09-30**†. Trading calendar rule unchanged (a date is an NSE trading day if ≥ 20% of stocks alive that day have a price): **5,248 trading days**†, 248.0 per calendar year†.

### 1.4 Vendor-error and corporate-action corrections (automatic, logged)
| Rule | Definition | Treatment | Count |
|---|---|---|---|
| Unadjusted corporate action | flagged ex-date where the Prowess return still implies a move above 35% | ex-day return set to 0 (wealth unchanged that day) | 91 ex-dates† (60 XA demergers, 16 XE/XECS capital reductions, others) |
| Placeholder / disagreeing return | unflagged day, Prowess return ≠ close ratio | close ratio used | 643 rows† |
| One-day spike | abs(daily return) > 35% that reverses to within [0.8, 1.25]× the previous price next day | set missing | 589 rows†, mostly penny stocks alternating by one tick (e.g. ₹0.10 ↔ ₹0.05) |
| Invalid price, stale block | as v2 | as v2 | 0 (Prowess has no zero-volume rows) |
| Gap-jump truncation | v2 rule | **switched off** | — |

- **Demergers.** Prowess adjusts some demergers (Adani Enterprises 2015, Vedanta 2026) but not others (Jindal Stainless 2015, IDFC 2015, Future Enterprises 2016, Tata Motors 2025, HEG 2026). The unadjusted ones are caught by the first rule. As in v2, the holder's wealth is assumed unchanged on the ex-date, because the spun-off shares' value is not observed that day.
- **Why gap-jump truncation is off.** In v2 the pre-gap price was a frozen, often mis-scaled Yahoo price, so history before a long gap was dropped. Prowess has no frozen prices (no row on no-trade days). A large move after a trading suspension is usually a genuine collapse, and truncating it would delete exactly the ruin events this study measures.
- **No manual corrections.** The 39 v2 manual corrections fixed Yahoo errors and do not apply. `corporate_actions_manual_prowess.csv` is empty.
- **Residual large moves:** 683 moves above 35% remain in included stocks (158 down)†, listed in `large_moves.csv`. Spot checks of the largest drops are genuine events (Satyam 2009, 63 Moons/NSEL 2013, GTL 2011, Yes Bank 2020).

### 1.5 Exits (delisting, suspension, merger)
- **Exited:** last NSE trade more than 31 calendar days before the data end, or an NSE delisting date. **660 companies**† exit in the window; **341** of them were liquidity-eligible at some start date†.
- **Classification**, in priority order: "[MERGED]" name tag → NSE's official delisting type (NSE `delisted.csv`, about 330 firms) → Prowess M&A events within [−730, +365] days of the last trade (target of a Merger deal; target of a "Delisting" offer) → Prowess delisting date → suspension date → none.

| Exit class | Firms | Ever eligible | Delisting return δ |
|---|---|---|---|
| Merger | 201 | 118 | 0 |
| Voluntary delisting offer | 60 | 27 | 0 |
| Delisted, reason not recorded | 210 | 96 | −30% |
| Suspended | 69 | 37 | −30% |
| Liquidation | 37 | 27 | −30% |
| Compulsory delisting | 34 | 21 | −30% |
| Stopped trading, no record | 49 | 15 | −30% |

- **Delisting return.** After its last trade, an exited stock is held as cash at P_last × (1 + δ) to the end of every horizon. This is Shumway's (1997) correction: dropping delisted stocks, or assuming their last price is realised, biases returns upward. δ = 0 for mergers and voluntary delisting offers, where holders are paid roughly the market price. δ = −30% for every other exit, Shumway's estimate for performance-related delistings. Prowess has no field for the delisting reason, so compulsory, voluntary and liquidation exits are separated only where NSE's list or the M&A file says so.
- **Sensitivity:** δ_other ∈ {0, −30%, −100%}, and a survivors-only sample that drops every stock that later exits (§2.4).

### 1.6 Missing data, volume, and eligibility
- **No row = no trade.** Every calendar day between a stock's first and last NSE trade counts as a day with known volume; days without a row count as no-trade days.
- **Gaps:** gaps of 5 days or fewer are forward-filled (zero return, flagged). Longer gaps stay missing: 982 included stocks have at least one†.
- **Static exclusion:** fewer than **0.5 years** (126 days) of observed prices, 396 stocks†. v2 required 3 years. With delisted firms in the sample, a 3-year full-sample rule is look-ahead: it removes firms because they died young. 126 days equals the eligibility rule's minimum, so the static rule no longer removes anyone who could be eligible. **3,447 stocks remain†.**
- **Point-in-time eligibility** (unchanged rules, 254 monthly start dates†): price on the start date; ≥ 126 days with known volume in the trailing 252; no-trade days ≤ 5%; median traded value ≥ ₹1 crore in 2026 rupees, CPI-deflated (₹27.7 lakh in 2005).
- **Consequence:** 2,291 stocks are eligible at some start date†. The average number eligible per start date is 714 (interquartile range 478–884)†, against at most 436 in v2. Totals: 181,285 eligible stock-months; 176,088 fail on traded value, 38,309 on no-trade days and 21,441 on insufficient history†.

### 1.7 Survivorship
- The Prowess sample keeps firms that later fail: 10.5% of eligible stock-months belong to stocks that later exit†.
- Of the 300 NSE delistings in the window that Yahoo lacked in v2, Prowess has prices for 204 (68 of 123 compulsory delistings, 73 of 99 liquidations, 63 of 78 voluntary); the rest delisted before the sample start or traded only on BSE†.
- **Remaining biases:** discrete monitoring of daily closes; the delisting-return assumption (bounded by the δ sensitivity); and firms that never listed on NSE.

## 2. Empirical probability of ruin (Phase 3)

### 2.1 Definitions
- **Wealth:** for a portfolio of n stocks bought in equal amounts at start date s and never rebalanced, W_t = (1/n) Σ_i P_{i,s+t} / P_{i,s}, with W_0 = 1, using adjusted closes.
- **Ruin** at barrier b (b = 0.50, 0.30, 0.10 of starting wealth, i.e. losses of 50/70/90%) within horizon T (H = 252·T trading days) is the first-passage event min_{1≤t≤H} W_t ≤ b. This is evaluated on daily closes. Inside a long trading gap a member is valued at its last observed price (mark to last trade), so one suspended member does not blank the portfolio's path. For a single stock this changes nothing, because the running minimum is unchanged. After an exit the member is held at P_last × (1 + δ) (§1.5).
- **Terminal criterion**, for contrast: W_H ≤ b. Because {W_H ≤ b} ⊆ {min_t W_t ≤ b}, the terminal probability is never larger than the first-passage probability.
- **Discrete monitoring:** checking daily closes misses intraday breaches, so the estimates are slightly conservative.

### 2.2 Sampling design
- **Start dates:** the first trading day of each month. A start date is used for horizon T only if s + H falls within the sample. This gives 235, 211, 187 and 125 start dates for T = 1, 3, 5 and 10†. The first usable start date is 2006-03-01† because of the liquidity look-back.
- **Population** at s: stocks eligible at s under the point-in-time rules (§1.6) whose path covers s + H. An exited stock covers every horizon through its delisting value (§1.5), so firms that fail inside the horizon stay in the population. In v2 the same rule silently removed them.
- **Size 1:** every stock in the population is a path, so no sampling is needed.
- **Sizes 3, 5, 10:** 2,000 random portfolios per start date and horizon, drawn without replacement within a portfolio. Each draw uses its own random stream derived from the master seed (§0), so results are exactly reproducible.

### 2.3 Estimators and uncertainty
- **Point estimate:** p_s is the share of paths starting at s that are ruined. The reported P(ruin) is the mean of p_s over start dates, so each start month has equal weight. The pooled share, which gives more weight to later and larger cross-sections, is also stored and differs by at most 2.1 percentage points†.
- **Standard error:** Newey–West (Bartlett kernel) on the series p_s, with lag 12·T months. Paths from adjacent months overlap almost entirely, so the naive binomial SE, √(p(1−p)/N_paths), understates uncertainty by a factor of about 3–100† and is reported only for illustration.
- **Effective sample:** the sample contains about 21/T non-overlapping T-year windows, roughly 2 for T = 10. Long-horizon estimates are therefore inherently imprecise.

### 2.4 Robustness
- **Global financial crisis:** a sensitivity table excludes start dates in 2007–2008. Diversified-portfolio ruin is concentrated in GFC start dates. Single-stock ruin is spread across all start years.
- **Delisting returns:** δ_other ∈ {0, −30%, −100%}, and a survivors-only sample on the same Prowess data (every stock that later exits removed), which measures survivorship bias directly (`empirical_pruin_delisting_sensitivity.csv`).

## 3. Model-based probability of ruin (Phase 4)

### 3.1 Data for estimation
Each stock's model is fitted to its full cleaned history of daily log returns r_t = ln(P_t/P_{t−1}). Only returns between adjacent observed (not forward-filled) trading days are used, so multi-day returns across gaps are excluded. This is **in-sample** estimation on the same data used for the empirical estimate. It gives the models every advantage, so any underestimation we find is conservative.

### 3.2 Models
All five are standard in the literature. One trading day is one time step.
1. **GBM, closed form.** r_t ~ i.i.d. N(ν, σ²), with ν̂ the sample mean and σ̂ the sample SD of daily log returns. With a = ln b, continuous-monitoring first passage over H days has the reflection-principle formula P = Φ((a − νH)/(σ√H)) + e^{2νa/σ²} Φ((a + νH)/(σ√H)). We also report the Broadie–Glasserman–Kou daily-monitoring correction, which replaces a with a − 0.5826·σ√Δt, Δt = 1 day.
2. **GBM, Monte Carlo.** The same model simulated with daily steps. It should match the corrected closed form; this is the implementation check (§3.4).
3. **Student-t.** r_t = m + s·T_ν with i.i.d. Student-t innovations, fitted by maximum likelihood: fat tails, no volatility clustering.
4. **GARCH(1,1).** r_t = μ + σ_t z_t with σ_t² = ω + α ε²_{t−1} + β σ²_{t−1} and normal z_t, fitted by quasi-maximum likelihood (`arch` 9.0). Each path starts from the sample variance and runs 500 burn-in days, so the starting volatility state is drawn from the model's stationary distribution. This matches the empirical design, which averages over calm and turbulent start dates.
5. **Merton jump-diffusion.** r_t = m + s z_t + Σ_{k≤N_t} J_k, with N_t ~ Poisson(λ) and J_k ~ N(μ_J, s_J²). Fitted by maximum likelihood of the Poisson mixture density, truncated at 5 jumps per day. The optimiser starts from a 3-SD threshold split.

### 3.3 Drift matching
Different estimators imply different mean log returns. GARCH QMLE downweights high-variance days, and the Student-t location is a robust centre. Over multi-year horizons the drift dominates first-passage probabilities, so unmatched drifts would confound "distribution shape" with "estimated mean". For YESBANK, unmatched GARCH gave a 10-year P(ruin at 50%) of 28%, against 67% for GBM. We therefore set every model's expected daily log return to the sample mean ν̂: Student-t location = ν̂, GARCH μ = ν̂, Merton m = ν̂ − λμ_J. Each model's own scale, tail, clustering and jump parameters are left as fitted. The fitted locations are stored for reference.

### 3.4 Simulation and precision
- **Paths:** 5,000 per stock per model and 20,000 per portfolio per model. Each path is 2,520 daily steps, and every horizon is read from the same paths. Each (model, unit) uses its own random stream from the master seed.
- **Monte Carlo SE:** √(p(1−p)/N), so at most 0.71 percentage points per stock.

### 3.5 Portfolios
For each size n ∈ {3, 5, 10}, 100 portfolios are drawn. Each draw picks a random empirical start date, then n distinct stocks eligible on that date. The models are fitted to the portfolio's own daily return series, as a risk manager would model portfolio P&L. That series is log(1 + mean of member simple returns) on days when every member has a return. This is an equal-weight, daily-rebalanced approximation to the buy-and-hold portfolio.

### 3.6 Aggregation for comparison with the empirical estimate
- **Size 1:** for each start date s, average the model P(ruin) of the stocks in the empirical population E(s, T), then average over start dates. The weights are identical to the empirical estimator, so any difference comes from the model, not from the mix of stocks.
- **Sizes 3, 5, 10:** the mean over the 100 fitted portfolios.

### 3.7 Implementation check and fitted parameters (results, v3)
- **GBM simulation vs corrected closed form**, over 22,495 stock × barrier × horizon cells: z-scores have mean 0.01 and SD 1.00; 4.9% exceed 1.96 and 0.52% exceed 3, as pure Monte Carlo noise would produce†. Mean absolute difference 0.28 pp with the daily-monitoring correction, 0.48 pp for the continuous formula†.
- **Parameters (medians across 2,134 stocks)†:**
  - annualised volatility 49%; annualised mean log return 8.4% (v2 survivors: 40% and 16%);
  - Student-t degrees of freedom 3.3 (676 stocks below 3, 35 at or below 2; kept as estimated);
  - GARCH persistence α+β = 0.91 (26 stocks at or above 1);
  - Merton: λ = 92 jumps per year, μ_J = +0.8%, jumps account for 64% of variance.
- **Merton identification caveat:** the maximum-likelihood fit treats "jumps" as frequent, small, symmetric shocks, which effectively makes it a second fat-tailed distribution, rather than rare crashes. This is a known identification problem for Merton fitted to daily data. A robustness variant with rare crash jumps (λ capped, or calibrated by threshold) is planned for Phase 5.

## 4. Comparison (Phase 5)

### 4.1 Model versus empirical
- **Ratio:** model ÷ empirical P(ruin) for every barrier × horizon × size cell. A ratio of 1 means unbiased; below 1 means the model underestimates.
- **Confidence interval:** 95%, by the delta method on logs, var(ln ratio) ≈ (SE_model/p_model)² + (SE_emp/p_emp)². SE_emp is the Newey–West SE. SE_model is the Monte Carlo SE for stocks and the between-portfolio SE for portfolios.
- **Cells with empirical P = 0:** reported as differences in percentage points only.
- **Size-1 weighting:** model P(ruin) is aggregated with the empirical start-date weights, so the stock mix is identical.
- **Robustness:**
  - comparisons recomputed excluding 2007–2008 start dates;
  - a threshold-calibrated "rare-crash" Merton variant, in which jumps are returns beyond 3 robust SDs (1.4826 × MAD), with drift matched;
  - a stationary block bootstrap (Politis–Romano, mean block 63 days) of each unit's own returns. This diagnostic model keeps multi-day dependence, so it tests whether serial dependence explains the gap.

### 4.2 Risk measures and rankings
- **Measures per stock** (full cleaned history):
  - annualised SD of daily log returns;
  - beta against the Nifty 50 (overlapping days from 2007-09);
  - historical VaR95, the negative 5th percentile of daily simple returns;
  - CVaR95, the negative mean of returns at or below it;
  - maximum drawdown.
- **Empirical P(ruin) per stock** is the share of its start dates on which it hit the barrier. Only stocks with at least 12 start dates for that horizon are used.
- **Agreement** with P(ruin) is measured by Spearman's ρ for each barrier × horizon. Disagreements are counted as stocks in the top 20% by P(ruin) that a measure places in its bottom 40%.
- **Caveat:** maximum drawdown and P(ruin) are mechanically related, since both are path-minimum statistics. Their high correlation is expected; it is the agreement of the other measures that is informative.

### 4.3 Diagnostics
- **Variance ratio:** VR(q) = Var(q-day log return) / (q · Var(daily)), with overlapping q-day sums, for each stock and for an equal-weight daily-rebalanced market portfolio. VR = 1 under i.i.d. daily returns.
  - Caveat: non-synchronous trading of less liquid stocks inflates the portfolio VR (Lo & MacKinlay 1990). The effect on drawdowns is nonetheless real for the investor.
- **Average pairwise correlation** of daily returns, by calendar month: the mean of the off-diagonal elements, for stocks with at least 15 observations in the month.

### 4.4 Results summary (v3; numbers in `experimental_log.md`, v2 in brackets)
- **Empirical P(ruin) is much higher without survivorship.** Single stock, 50% loss within 10 years: 57.0% (36.8%); 90% loss within 10 years: 21.0% (3.4%); 10-stock portfolio, 50% within 10 years: 22.5% (7.8%)†. On the same Prowess data, dropping stocks that later exit lowers 90%/10y single-stock ruin from 21.0% to 12.6%; the rest of the gap to v2 is the wider universe (2,291 liquid NSE stocks against 436 large survivors)†. δ between 0 and −100% moves no cell by more than 1 pp†.
- **Single stocks:** models still underestimate, but less than in v2. 50%/10y: GBM 0.82 (95% CI 0.70–0.97), Student-t 0.86 (0.73–1.01)†. Deep losses over short horizons remain the worst: 70%/1y GBM 0.33 (0.17–0.66)†.
- **Portfolios:** short horizons are badly underestimated: 10 stocks, 50%/1y, GBM 0.18 (0.04–0.74)†. At 10 years the gap narrows and is imprecise: GBM 0.75 (0.32–1.74)†, against 0.09 in v2. Fat tails and both Merton variants change ratios little (mostly by less than 0.05); GARCH helps most at short-horizon 70% portfolio cells but still captures at most a fifth of ruin there†.
- **Block bootstrap** (keeps multi-day dependence) raises 50%-barrier portfolio ratios to 0.64–1.12†, so serial dependence and crisis co-movement remain the main missing ingredient. Variance ratio at 1 year: 3.0 for the equal-weight market against 1.1 for the median stock†. Average pairwise correlation 0.27 in the GFC and 0.22 in Covid, against 0.17 overall†.
- **Rankings:** SD, VaR95, CVaR95 correlate with 50% ruin at ρ ≈ 0.68–0.76; GBM P(ruin) 0.74–0.80; beta only 0.12–0.16, much weaker than in v2 (0.45–0.56)†. Max drawdown is highest (0.74–0.89 at 50% and 70%) but partly mechanical.

## 5. Outputs for the paper (Phase 6)
Regenerate with `python -m ruin paper`.
- **Figures:** `outputs/figures/`, PNG at 300 dpi plus vector PDF.
- **Tables:** `outputs/tables/paper/`, CSV plus LaTeX (requires `\usepackage{booktabs,threeparttable}`).

| Output | Shows |
|---|---|
| Fig 1 `fig1_pruin_vs_portfolio_size` | Empirical P(ruin) against number of stocks (1–30), one panel per barrier, one line per horizon |
| Fig 2 `fig2_first_passage_vs_terminal` | First-passage against end-of-horizon probability (1 stock and 10 stocks, 50% barrier) |
| Fig 3 `fig3_model_vs_empirical` | Empirical P(ruin) with 95% CI against all models, by horizon |
| Fig 4 `fig4_ratio_by_portfolio_size` | Model ÷ empirical ratio (log scale) against portfolio size |
| Fig 5 `fig5_spearman_risk_measures` | Spearman ρ of risk measures with P(ruin) (heatmap) |
| Fig 6 `fig6_diagnostics_dependence` | Variance ratios and average pairwise correlation over time |
| Fig 7 `fig7_pruin_by_start_year` | P(50% loss within 1 year) by start year |
| Fig A1 `figA1_universe_over_time` | Stocks with prices and stocks liquidity-eligible per start date |
| Tab 1 `tab1_data_summary` | Universe, sample, corrections, survivorship |
| Tab 2 `tab2_empirical_pruin` | Empirical P(ruin) (SE) by barrier × horizon × size, plus terminal |
| Tab 3 `tab3_model_vs_empirical` | Model ÷ empirical ratios, all models |
| Tab 4 `tab4_spearman` | Spearman ρ, risk measures against P(ruin) |
| Tab 5 `tab5_pruin_vs_size` | P(ruin) by 1–30 stocks |
| Tab 6 `tab6_diagnostics` | Variance ratios, correlations, fitted parameters |

**Figure style:**
- Categorical colours follow a fixed order per entity, so a model keeps its colour across figures. The palette was validated for colour-vision deficiency (worst adjacent ΔE 11.8).
- Every series also has a distinct marker, so figures stay legible in grayscale.
- Horizons use a single-hue light-to-dark ramp.
- No figure has two y-axes.

## 6. Assumptions and limitations (consolidated)
1. **Survivorship and delisting.** v3 keeps 660 firms that stop trading; after the last trade they are held at last price × (1 + δ), δ = 0 for mergers and voluntary offers, −30% otherwise. Results move by under 1 pp between δ = 0 and −100%. Exit reasons are partly inferred (§1.5). Firms never listed on NSE are outside the universe.
2. **Vendor data.** Prowess returns are used on flagged ex-dates and raw close ratios elsewhere; 91 unadjusted corporate actions set to a zero ex-day return, 643 vendor returns replaced, 589 one-day reversing spikes removed (§1.4). Data end 2026-09-30.
3. **Total-return proxy.** Adjusted closes reinvest dividends. Taxes, transaction costs and dividend-timing details are ignored.
4. **Investor.** Lump sum, equal weights at the start, buy-and-hold, no withdrawals, no leverage. The withdrawal and leverage options exist in the config but are disabled.
5. **Monitoring.** Ruin is checked on daily closes and only on observed days (gaps longer than 5 days are skipped). Intraday breaches are missed, so the estimates are slightly conservative.
6. **Calendar.** Horizons use 252 days per year against about 248 actual trading days per year, so "T years" spans about 1.02·T calendar years.
7. **Demergers.** The ex-date return is set to zero, because the spun-off value is unobserved on that day.
8. **Liquidity.** Eligibility is point-in-time, with a CPI-deflated ₹1 crore threshold. The 2026 CPI is extrapolated, and the first eligible start date is February 2006.
9. **Overlap and sample size.** The sample contains about 21/T non-overlapping windows (about 2 for T = 10). Standard errors are HAC, and long-horizon estimates are imprecise. Diversified ruin is dominated by 2007–08 start dates, so a sensitivity analysis excluding them is reported.
10. **Models.**
    - Fitting is in-sample on full histories, which favours the models.
    - Drift is matched across models.
    - Portfolio models are fitted to daily-rebalanced equal-weight returns, an approximation to buy-and-hold.
    - Merton by maximum likelihood is weakly identified on daily data, so a rare-crash variant is added.
    - 2 Student-t fits have df ≤ 2 and 4 GARCH fits have α + β ≥ 1; these are kept as estimated.
11. **Bootstrap.** The block bootstrap is a diagnostic, not one of the five pre-specified models. Non-synchronous trading inflates portfolio variance ratios to some degree.

## 7. Citation hints for the writing stage (to be verified before citing)
These are working pointers only. Under the research-paper-orchestra workflow each must be verified against a bibliographic API before it is cited.
- Reflection principle and first-passage of Brownian motion with drift (standard stochastic-calculus texts).
- Broadie, Glasserman & Kou (1997), discrete barrier continuity correction.
- Bollerslev (1986), GARCH.
- Merton (1976), jump-diffusion.
- Politis & Romano (1994), stationary bootstrap.
- Newey & West (1987), HAC standard errors.
- Lo & MacKinlay (1988, 1990), variance ratios and non-synchronous trading.
- Literature on survivorship bias in returns (e.g. Brown, Goetzmann, Ibbotson & Ross 1992).
- Literature on idiosyncratic risk and concentration (e.g. Campbell, Lettau, Malkiel & Xu 2001; Bessembinder 2018 on skewed stock returns).
- Literature on correlation asymmetry in crises (e.g. Longin & Solnik 2001; Ang & Chen 2002).

## 8. Phase 7: anticipating and limiting ruin

### 8.1 Test 1: out-of-sample indicators
- **Design:** at each monthly start date, indicators are computed from the trailing 252 trading days only: SD, beta, VaR95, CVaR95, window max drawdown, current drawdown from the 1-year high, negative 12-month momentum, and trailing-parameter GBM P(ruin). They are scored against ruin realised after the start date (the Phase 3 paths), so there is no look-ahead (a unit test verifies this).
- **Scores:**
  - within-date AUC averaged over start dates, with a Newey–West SE (lag 12T);
  - P(ruin) by within-date quintile, with the Q5−Q1 difference.
- **Results (v3):**
  - SD, VaR95, CVaR95 and window max drawdown discriminate best (AUC ≈ 0.70–0.73 for 50% and 70% losses)†.
  - Beta is weak (AUC 0.33–0.65), below 0.5 at 70%/1y and 90%/1–3y†.
  - For a 50% loss within 10 years, stocks in the riskiest VaR quintile were ruined 80.1% of the time against 32.8% in the safest (difference 47.3 pp, SE 2.8)†.

### 8.2 Test 2: exit rules
- **Rules:** fixed stop-losses at −30% and −50% from the purchase price, and trailing stops at −30% and −50% from the running peak. The exit happens at the actual close on the trigger day (gaps through the stop are realised) into cash earning 0%.
- **Results (v3):**
  - Every rule eliminates ruin at −90%: over 10 years it falls from 21.0% to 0.00%†.
  - Median 10-year terminal wealth falls from 2.11× (hold) to 0.84–1.05× when exits go to 0% cash†.
  - After a −50% fixed trigger, 37.9% of stocks go on to lose 90% within the 10-year window†.
- **Caveat:** 0% cash ignores interest and reinvestment, so the cost of exiting is overstated (see §8.3).

### 8.3 Test 2b: exit rules with reinvestment
- **Design:** the same paths and rules as §8.2, but exit proceeds are reinvested until the horizon end in:
  - **(a) the Nifty 50 price index.** Only start dates with the index available over the whole window are used (from September 2007; 169 five-year and 108 ten-year start dates). Dividends are excluded, which slightly understates reinvestment. Buy-and-hold and cash are re-measured on the same dates.
  - **(b) an equal-weight, daily-rebalanced index of the sample stocks.** This is survivor-only and therefore embeds look-ahead; it is an upper bound only.
- **Losses after reinvestment** are counted (unit test included).
- **v3 benchmark:** the Nifty 50 Total Returns Index from 2005-08, so every start date is used and dividends are included (v2: price index from 2007-09).
- **Results (Nifty 50 TRI, v3):**
  - Median 10-year wealth: trailing stops 2.89× (−30%) and 2.36× (−50%), against 2.11× for holding; fixed stops 2.23× and 1.83×†. With failed firms in the sample, **trailing stops with index reinvestment beat buy-and-hold**, reversing v2.
  - At 5 years: trailing −30% 1.63× vs hold 1.48×; the other rules are below holding†.
  - P(90% loss) is 0.00% (to four decimals) under every rule†.
- **Equal-weight sample index:** in v3 it includes failed firms but also illiquid stocks that cannot be rebalanced daily, so it is not investable and is not used for conclusions.

## v4 additions (referee response)

- **Inference.** Circular moving-block bootstrap of the start-month series p_s (block min(12T, n/2), 4,000 reps, percentile). Effective-N t-interval with n_eff = (n + 12T − 1)/(12T). Start-year cohort range, ex-2007/08, 2010+ and leave-one-year-out (`ruin.v4.inference`).
- **Size classes.** Point-in-time NSE market-cap rank among all NSE firms: Large 1–100, Mid 101–250, Small 251–500, Micro 501+ (SEBI 2017). Penny stocks have an unadjusted close below Rs 10. SME stocks are detected when the gcd of the last 63 daily traded quantities is ≥ 100 (`ruin.v4.panel`).
- **Survivorship decomposition** on one database: survivors only, point-in-time top 500, and the 2026 Nifty 500 list (`ruin.v4.variants`).
- **Real ruin** uses CPI-deflated wealth. **Relative ruin** uses wealth divided by Nifty 50 TRI growth.
- **Mechanism.** Lo–MacKinlay VR with robust z* on investable and non-investable series. A stationary bootstrap of each unit's own returns with L ∈ {1, 5, 21, 63, 126, 252}. Model/empirical ratios by size class (GBM, GARCH, L = 1, L = 63) (`ruin.v4.mechanism`).
- **Portfolio model fits** require ≥ 756 common observed days (`models.portfolio_min_common_days`).
- **Betas:** daily OLS, Dimson (−1, 0, +1) and weekly (Wednesday). A real-time ridge logit is fitted out of sample (`ruin.v4.predict`).
- **Exit rules.** Trigger at the close, fill at the next open not locked at the lower circuit (high = low and close < previous close). 0.2% per trade; proceeds go to the Nifty 50 TRI or to cash at the 3-month interbank rate (FRED INDIR3TIB01STM; the 2011–26 mean is used before Nov 2011). Optional STCG/LTCG tax. Mean, quantiles and CRRA certainty equivalents (γ = 2, 5; W floored at 0.01) are compared against holding and against buying the index at the start (`ruin.v4.exits`).
- **Corporate actions.** Before the zero-ex-day-return rule, NSE cumulative adjustment factors within ±3 days are applied when they reconcile the move.

## v4.1: out-of-sample forecast test (`src/ruin/v4/forecast.py`, step `forecast`)
At each monthly start date with three years of history (first: Aug 2008), single stocks (eligible, full horizon, ≥ 504 trailing returns) and 200 random 3- and 10-stock equal-weight buy-and-hold portfolios are forecast from trailing 756-day log returns only. Forecasters (all zero drift except GBM): closed-form GBM with BGK daily-monitoring correction using daily volatility, or volatility from overlapping 21/63-day returns (σ_q² = Var(q-day return)/q); i.i.d. and 63-day stationary bootstraps of the demeaned trailing returns (500 paths); and the closed forms on all history up to s. Evaluation: mean forecast / realised rate (start dates weighted equally), Brier score, within-date AUC, and correlation over start dates between average forecast and realised rate.

## v4.2: browser-collected public data (`src/ruin/data/external.py`)
- **Cash:** monthly mean RBI 91-day T-bill cut-off yield before Nov 2011 (FRED interbank after); step `exits_cash` reruns the cash-reinvestment exit variant.
- **Index membership:** start from the Dec-2026 Nifty 50/500 lists and undo every published change with effective date after s (demerger placeholders excluded). Changes are matched to Prowess tickers by ISIN, current symbol, historical symbol (symbol–ISIN pairs from surveillance circulars), then normalised company name (industry suffix cut, legal words dropped, spaced initials collapsed, difflib ratio ≥ 0.92). Step `indexpit`.
- **Surveillance:** ENTRY/EXIT events per (stock, measure) become spells; a stock is flagged at s if a spell covers s, and `any_12m` if one overlaps the prior 365 days. Analysis from 2014 starts (step `surv`): P(ruin) by flag, flagged-minus-unflagged within trailing-SD quintiles, and the real-time logit with and without flags.

## v4.3: zero-drift comparison and explicit dependence models (`src/ruin/v4/zerodrift.py`, step `zerodrift`)

Units: the 400-stock random subsample and 300 fitted portfolios (n = 3, 5, 10) of the block-length experiment, full-history parameters. Every model is rerun with zero drift: closed-form GBM (BGK correction) with daily volatility or volatility from overlapping 21-day returns; Gaussian GARCH(1,1) with μ = 0; AR(1)-GARCH(1,1) and AR(5)-GARCH(1,1) (`arch`, mean="AR", Gaussian errors, fitted on returns × 100), simulated as r_t = Σ φ_i r_{t-i} + e_t with GARCH errors and a 500-day burn-in; stationary bootstraps (L = 1, 63) of demeaned returns. 1,000 paths per stock, 2,000 per portfolio. Drift-matched references come from the Phase 4 and block-length runs. Output: `outputs/tables/v4/zero_drift_comparison.csv`, `zero_drift_ar_coefs.csv`; table `v4_tab_zerodrift`.

Out-of-sample multipliers (`v4_tab_multipliers`): realised first-passage rate divided by the mean zero-drift closed-form forecast from trailing three-year data (Section "OOS forecast" above), by size class for single stocks and for 3- and 10-stock portfolios; cells with realised rate below 0.3% are omitted.

## v4.4: out-of-sample AR-GARCH (`src/ruin/v4/forecast_ar.py`, step `forecast_ar`)

The design is the same as the OOS forecast test, on a lighter grid:
- every second monthly start date from August 2008;
- 100 random eligible stocks and 100 random portfolios of 3 and of 10 stocks per date;
- each unit's trailing 756 daily returns;
- AR(1)- and AR(5)-GARCH(1,1), Gaussian, zero unconditional mean, refitted at every date.

Each fit is simulated with 400 paths over 3 years from a stationary start (500-day burn-in). The 1-year outcome is read from the same paths. Fits are dropped if they fail, if α+β ≥ 0.999 or if Σ|φ| ≥ 0.95 (1–4% of units). GBM0 and GBM0_q21 are recomputed on the same units. Evaluation uses `forecast.evaluate`. Output: `outputs/tables/v4/oos_forecast_ar*.csv`, table `v4_tab_forecast_ar`.

Retail note numbers (`python -m ruin.v4.retail`) are written to `outputs/tables/v4/retail_numbers.csv`:
- Nifty 50 TRI first-passage and end-of-period probabilities at the eligible monthly start dates;
- exit-rule mean, median, P10 and P90, and the index's spread across start months.
