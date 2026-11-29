# Methods

Written to be adapted into the paper's methodology section. Numbers marked † are produced by code and recorded in `experimental_log.md`. Never edit them by hand; rerun the pipeline instead.

## 0. Reproducibility
- **Code:** Python 3.13 package `ruin` (`src/ruin/`). Exact versions are pinned in `requirements.txt`: numpy 2.5.5, pandas 3.1.1, scipy 1.18.1, arch 9.0.0, matplotlib 3.11.2, yfinance 1.8.0.
- **Parameters:** every parameter is in `config/config.yaml`. Each run copies the config, git commit and package versions to `outputs/logs/<timestamp>_<stage>/`.
- **Randomness:** one master seed (20261129). Every random task (portfolio draws, each model × unit simulation) uses its own stream derived from (seed, task name, unit), so results do not depend on run order or the number of parallel workers.
- **Raw data:** the raw vendor download is committed at `data/snapshots/20261129/`.
- **Full pipeline:**
  - `python -m ruin download` (or restore the snapshot);
  - `clean`, `empirical` and `models`;
  - `python -m ruin.robustness merton_thr_mc`, `python -m ruin.robustness bootstrap_mc` and `python -m ruin.extended_sizes`;
  - `compare` and `paper`.
  The run takes about 1 hour on 4 cores.
- **Tests:** `pytest` runs 51 tests covering first-passage logic, the GBM closed form (reflection principle, limits, daily-step Monte Carlo agreement), cleaning rules, corporate-action corrections, estimators and the comparison statistics.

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
Every remaining daily move above 35% was checked individually, and a second pass checked all 66 idiosyncratic drops of 20–35% (stock down 20–35% while the cross-sectional median moved less than −3%), using web sources (URLs stored per row) or the vendor's own split records. Corrections act on the adjusted close only. `close × volume`, the traded value, is left unchanged because vendor split errors scale price and volume in opposite directions.

| Action | Count | Treatment | Examples |
|---|---|---|---|
| Unadjusted split or bonus | 8 | prices before the event × 1/k | RADICO, ELECON (1:5 splits); ZYDUSLIFE (1:1 bonus); CGCL, GPIL, MOTILALOFS, CONCOR, TRENT (factors 4, 5, 4, 1.25, 1.5; the vendor placed the break on 1 January of the year rather than on the true ex-date) |
| Split adjusted twice | 6 | prices before the event × k | ABB, CGPOWER, GLENMARK, SUPREMEIND, THERMAX, VOLTAS: the vendor recorded split k and the price jumps up about k× on that day |
| Mis-scaled window | 3 | window × k | ARE&M, GMDCLTD (between a vendor glitch date and the recorded split); ZENSARTECH (3 days at half level) |
| Unreliable early history | 13 | history starts at the event | listing-date errors (KEC, TITAGARH, CDSL); parent-company history attached to a demerged firm (BAJAJFINSV, BAJAJ-AUTO, ZFCVINDIA); unverifiable early segments (ANANTRAJ, KPIL, PIDILITIND, JBMA, KIRLOSENG, CASTROLIND, FEDERALBNK) |
| Demerger | 9 | prices before the ex-date scaled so the ex-date return is 0 | BAJAJHLDNG 2008, GRASIM 2010, ADANIENT 2015, CGPOWER 2016, JSL 2015, ABREL 2019, TMPV 2025, VEDL 2026, HEGAM 2026 |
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
- **Consequence:** the liquidity test needs 126 days of history, so the first eligible start date is about February 2006. The average number of eligible stocks per start date grows from about 143 (2006) to 436 (2026)†. Totals: 72,335 eligible stock-months; 9,483 stock-months fail on traded value, 2,860 on insufficient volume data and 196 on zero volume†.

### 1.7 Survivorship bias
The dataset contains only firms that survived and that rank among India's 500 largest in 2026. This is selection on the outcome we study.

| NSE delisting type, 2005–2020 (from NSE `delisted.csv`; the file is not updated after 2020-11) | Firms | With any Yahoo data |
|---|---|---|
| Compulsory delisting | 123 | 0 |
| Liquidation | 99 | 0 |
| Voluntary delisting | 78 | 1 |

All 222 compulsory delistings and liquidations are absent†. These are the firms most likely to have hit a ruin barrier. In addition, 314 of today's constituents† listed after January 2005 and are included only because they later succeeded. Truncating unreliable early histories (1.4–1.5) removes some pre-event paths but adds no survivors.

**Direction of bias.** Every mechanism removes paths that end in large losses, so empirical P(ruin) is a **lower bound**. If a model's P(ruin) is below this lower bound, the true underestimation is at least as large as measured. The loader interface (`ruin.data.base.PriceSource`) accepts a dataset that includes delisted stocks, so the analysis can be re-run unchanged on a survivorship-free database such as CMIE Prowess.

The 20–35% second pass verified as genuine: MPHASIS 2011 (results), Ruchi Soya and Capri Global (the December 2010 market-manipulation crash), POLYCAB 2024 (tax raid), the Adani group 2023 (Hindenburg report), GODFRYPHLP 2026 (cigarette excise hike) and others. Unverified drops in this range were kept unaltered. Undetected corporate actions smaller than 20% would slightly overstate ruin; we judge this a second-order effect relative to the survivorship bias, which works in the opposite direction.

## 2. Empirical probability of ruin (Phase 3)

### 2.1 Definitions
- **Wealth:** for a portfolio of n stocks bought in equal amounts at start date s and never rebalanced, W_t = (1/n) Σ_i P_{i,s+t} / P_{i,s}, with W_0 = 1, using adjusted closes.
- **Ruin** at barrier b (b = 0.50, 0.30, 0.10 of starting wealth, i.e. losses of 50/70/90%) within horizon T (H = 252·T trading days) is the first-passage event min_{1≤t≤H} W_t ≤ b. This is evaluated on daily closes. Days on which any member lacks a price are skipped (§1.6).
- **Terminal criterion**, for contrast: W_H ≤ b. Because {W_H ≤ b} ⊆ {min_t W_t ≤ b}, the terminal probability is never larger than the first-passage probability.
- **Discrete monitoring:** checking daily closes misses intraday breaches, so the estimates are slightly conservative.

### 2.2 Sampling design
- **Start dates:** the first trading day of each month. A start date is used for horizon T only if s + H falls within the sample. This gives 237, 213, 188 and 127 start dates for T = 1, 3, 5 and 10†. The first usable start date is 2006-03-01† because of the liquidity look-back.
- **Population** at s: stocks eligible at s under the point-in-time rules (§1.6) that have a price on or after s + H. In this survivors-only dataset every stock has prices to the sample end, so the second condition only binds near the end of the sample.
- **Size 1:** every stock in the population is a path, so no sampling is needed.
- **Sizes 3, 5, 10:** 2,000 random portfolios per start date and horizon, drawn without replacement within a portfolio. Each draw uses its own random stream derived from the master seed (§0), so results are exactly reproducible.

### 2.3 Estimators and uncertainty
- **Point estimate:** p_s is the share of paths starting at s that are ruined. The reported P(ruin) is the mean of p_s over start dates, so each start month has equal weight. The pooled share, which gives more weight to later and larger cross-sections, is also stored and differs by at most 2.1 percentage points†.
- **Standard error:** Newey–West (Bartlett kernel) on the series p_s, with lag 12·T months. Paths from adjacent months overlap almost entirely, so the naive binomial SE, √(p(1−p)/N_paths), understates uncertainty by a factor of about 3–100† and is reported only for illustration.
- **Effective sample:** the sample contains about 21/T non-overlapping T-year windows, roughly 2 for T = 10. Long-horizon estimates are therefore inherently imprecise.

### 2.4 Robustness
- **Global financial crisis:** a sensitivity table excludes start dates in 2007–2008. Diversified-portfolio ruin is concentrated in GFC start dates. Single-stock ruin is spread across all start years.
- **Interpretation:** all estimates are lower bounds because of survivorship (§1.7).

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

### 3.7 Implementation check and fitted parameters (results)
- **GBM simulation vs corrected closed form**, over 4,150 stock × barrier × horizon cells: z-scores have mean −0.04 and SD 0.99. 4.2% exceed 1.96 and 0.55% exceed 3, which is what pure Monte Carlo noise would produce†. The mean absolute difference is 0.19 pp with the daily-monitoring correction and 0.31 pp for the continuous formula†. The correction therefore matters, and the simulation engine is validated.
- **Parameters (medians across stocks)†:**
  - annualised volatility 40%; annualised mean log return 16% (survivors);
  - Student-t degrees of freedom 3.3 (118 stocks below 3, and 2 at or below 2, i.e. infinite variance; kept as estimated);
  - GARCH persistence α+β = 0.94 (4 stocks at or above 1, i.e. non-stationary; simulated as fitted from the sample variance with burn-in);
  - Merton: λ = 103 jumps per year, μ_J = +0.4%, jumps account for 65% of variance.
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

### 4.4 Results summary (numbers in `experimental_log.md`)
- **Single stocks:** all parametric models underestimate empirical P(ruin) by 25–30% at the 50% barrier over 10 years. The GBM ratio is 0.70 (95% CI 0.55–0.90) and Student-t 0.76 (0.59–0.98)†. Deep losses over short horizons are underestimated most: at the 70% barrier within 1 year, GBM is 0.16 (0.06–0.45)†.
- **Portfolios:** the parametric models capture 1–30% of empirical ruin. For 10 stocks, 50% barrier, 10 years, GBM is 0.09 (0.03–0.30)†. Fat tails, GARCH and both Merton variants change this by only about 0.01–0.03†.
- **Block bootstrap**, which keeps multi-day dependence, raises the portfolio ratios to 0.26–0.79 at the 50% barrier†. Serial dependence, together with crisis co-movement, is therefore the main missing ingredient.
  - Variance ratios: 2.2 for the equal-weight market at 1 year versus 1.1 for the median stock†.
  - Average pairwise correlation: 0.30 during the GFC and 0.34 during Covid, against 0.21 overall†.
- **Excluding 2007–08 start dates:** single-stock ratios rise to 0.76–0.87, and 10-year portfolio ratios approach or exceed 1. Short-horizon portfolio underestimation remains at 0.17–0.40†. Cells where empirical P is below 0.5% are uninformative because of tiny denominators.
- **Rankings:**
  - VaR95, CVaR95 and SD are almost the same ranking (ρ ≈ 0.97 with each other).
  - All three correlate with 50% ruin at ρ ≈ 0.65–0.73; beta does so at only 0.45–0.56.
  - At the 90% barrier every measure is weak (ρ = 0.12–0.58).
  - Beta places 13 of the 75 highest-ruin stocks (5-year, 50%) in its lowest 40%†.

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
1. **Survivorship.** The universe is today's Nifty 500. All 222 compulsory delistings and liquidations (2005–2020) are missing, so empirical P(ruin) is a lower bound, and model underestimation is measured conservatively. Upside statistics are strongly inflated and should only be compared across portfolio sizes.
2. **Vendor data.** Yahoo prices needed extensive correction (§1.4–1.5): 39 manual corrections (plus 5 large moves verified genuine), 7,097 stale rows and 4 gap-jump truncations. Corporate actions smaller than 20% were not systematically reviewed.
3. **Total-return proxy.** Adjusted closes reinvest dividends. Taxes, transaction costs and dividend-timing details are ignored.
4. **Investor.** Lump sum, equal weights at the start, buy-and-hold, no withdrawals, no leverage. The withdrawal and leverage options exist in the config but are disabled.
5. **Monitoring.** Ruin is checked on daily closes and only on observed days (gaps longer than 5 days are skipped). Intraday breaches are missed, so the estimates are slightly conservative.
6. **Calendar.** Horizons use 252 days per year against about 247 actual trading days per year, so "T years" spans about 1.02·T calendar years.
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
- **Results:**
  - SD, VaR95 and CVaR95 discriminate best for 50% and 70% losses (AUC ≈ 0.70–0.81).
  - Beta is weak at short horizons (AUC 0.62–0.64 at 1 year) but competitive at 10 years (0.72–0.75).
  - Momentum is near uninformative (AUC 0.47–0.70).
  - For a 50% loss within 10 years, stocks in the riskiest VaR quintile were ruined 58.2% of the time against 14.7% in the safest quintile (difference 43.4 pp, SE 1.3)†.
  - 90% barrier, 1–3-year cells rest on only 29–80 start dates.

### 8.2 Test 2: exit rules
- **Rules:** fixed stop-losses at −30% and −50% from the purchase price, and trailing stops at −30% and −50% from the running peak. The exit happens at the actual close on the trigger day (gaps through the stop are realised) into cash earning 0%.
- **Results:**
  - Every rule essentially eliminates ruin at −90%: over 10 years it falls from 3.43% to 0.00%†.
  - Rules trigger often: 37% of 10-year paths for the −50% fixed stop, 98% for the −30% trailing stop.
  - Most exited stocks later recover: 82–86% end above the exit price†.
  - Median 10-year terminal wealth falls from 3.97× (hold) to 1.07–2.79×†.
  - After a −50% fixed trigger, 10.1% of stocks go on to lose 90% within the 10-year window, against 3.4% unconditionally.
- **Caveats:**
  - Survivorship strongly favours holding, because failed firms, which would hit the stop and keep falling, are missing.
  - 0% cash ignores interest and any reinvestment, which would favour exiting.

  The median-wealth cost is therefore an upper bound.

### 8.3 Test 2b: exit rules with reinvestment
- **Design:** the same paths and rules as §8.2, but exit proceeds are reinvested until the horizon end in:
  - **(a) the Nifty 50 price index.** Only start dates with the index available over the whole window are used (from September 2007; 169 five-year and 108 ten-year start dates). Dividends are excluded, which slightly understates reinvestment. Buy-and-hold and cash are re-measured on the same dates.
  - **(b) an equal-weight, daily-rebalanced index of the sample stocks.** This is survivor-only and therefore embeds look-ahead; it is an upper bound only.
- **Losses after reinvestment** are counted (unit test included).
- **Results (Nifty 50):**
  - Median 10-year wealth is 2.59–3.26× under the four rules against 3.99× for holding, i.e. 18–35% lower (SEs 0.06–0.21); 13–23% lower at 5 years†.
  - The share of outcomes below half the initial value falls from 7.0% to at most 0.2%, and P(90% loss) is at most 0.01%†.
  - Holding still ends higher on 59–62% of triggered 10-year paths†.
- **Equal-weight sample index:** exits beat holding (median up to 7.96×), but this reflects look-ahead in a survivor index and is not used for conclusions.
