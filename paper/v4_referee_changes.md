# v4: response to the referee review of v3

The v3 draft was rated 6/10. Below, each review item maps to the change in v4, where it lives in the code, and what we found. The numbers come from `paper/experimental_log_v4.md` and `outputs/tables/v4/`.

**Audience.** The paper is now written for risk modellers. The new title is *Model Risk in First-Passage Loss Probabilities for Concentrated Equity Portfolios*. A new Section 10 gives calibration guidance and multipliers by size class.

## Major issues

| # | Review item | v4 change | Result |
|---|---|---|---|
| 1 | The claim that a trailing stop beats holding compares a median with a mean, and the benchmark is wrong | `src/ruin/v4/exits.py`. Adds a buy-Nifty-50-TRI-at-start benchmark and reports mean, quantiles and CRRA certainty equivalents (γ = 2, 5) against both holding and the index, with Newey–West SEs. Execution is at the next open; circuit-locked days are skipped; 0.2% costs; an STCG/LTCG tax variant; cash at the 3-month interbank rate. | **Claim dropped.** Over 10 years the index gives median and CE 3.22. The 30% trailing stop gives median 2.88 (−0.35 vs the index, SE 0.04). Holding the stock has the highest mean (4.06) but a CE of 0.16. Stops remove the wipe-out tail but are dominated by buying the index at the start. |
| 2 | The VR of 3.0 may be a thin-trading artefact | `mechanism.lo_mackinlay` (robust z*), daily and weekly, on the Nifty 50 TRI, VW top-100, VW eligible, EW eligible and the median stock. Adds a block-length experiment (L = 1…252) and a size-class model comparison. | Nifty 50 TRI VR(1y) is 1.01 (not significant) and EW eligible is 2.27 (z* 4–8), so the dependence sits in small stocks. An i.i.d. bootstrap (L = 1) understates ruin as much as GBM, and the ratio rises monotonically with L (10 stocks, 1y: 0.16 → 0.92). For large-cap portfolios the shortfall is a 2007–08 crisis-regime effect: GARCH helps most there. |
| 3 | 10-year CIs are too narrow (NW lag 120 on 125 obs) | `v4/inference.py`. Adds a circular moving-block bootstrap, an effective-N t-interval, the start-year cohort range, ex-2007/08, 2010+ and leave-one-year-out. | Effective-N intervals at 5–10 years are close to [0, 1], so those horizons are presented as descriptive. The block bootstrap is the main interval. Model-ratio CIs use max(NW, MBB) SEs. |
| 4 | Results by size bucket | Point-in-time NSE market-cap rank (SEBI classes: Large 1–100, Mid 101–250, Small 251–500, Micro 501+), plus a value-weighted single-stock estimate. | 10-year halving is 38% for Large and 75% for Micro; a 90% loss is 8% vs 34%. VW single stock is close to Large. |
| 5 | Measure survivorship within Prowess and drop Yahoo v2 | `v4/variants.py`. Survivors-only, point-in-time top-500, and the 2026 Nifty 500 list, all on the same data and seeds. Yahoo is moved to a footnote. | 10-year 90% loss: 21.0 (all) → 12.6 (survivors) → 17.8 (PIT top 500) → 3.6 (2026 N500). The last matches the old Yahoo result (3.4), so most of the bias comes from selecting on future size. |
| 6 | Portfolio models fitted on short common histories | `config.models.portfolio_min_common_days: 756`. Draws that fail are replaced. | Short-horizon ratios are unchanged. The 10-year deep-loss overstatement remains (2.9×) and is now attributed to drift convexity: 7 of 100 portfolios with drifts of −8% to −30% a year make up 57% of the model total. |

## Assumptions

- **Beta.** Dimson (−1, 0, +1) and weekly betas added. Rank correlation with P(halve) rises from 0.12–0.16 to 0.25–0.36, still far below SD/VaR (0.68–0.76).
- **Stop fills.** Fills at the next open, with lower-circuit locks. Median fill/trigger ≈ 1.002, and 1–4% of fills are delayed.
- **Cash.** 3-month interbank rate (OECD via FRED) from Nov 2011. Before that, the 2011–26 mean (6.4%) is used, because RBI T-bill data was blocked by a CAPTCHA. This is listed as a limitation.
- **Demergers.** NSE adjustment factors are applied where present (only 1 case recovered). The 90 remaining cases still get a zero ex-day return. Excluding these stocks changes the 10-year results by ≤ 0.8 pp.
- **Penny/SME.** Penny stocks (< Rs 10) and SME stocks (detected from fixed-lot trading) are flagged. Excluding them changes headline numbers by ≤ 0.6 pp.
- **Point-in-time index membership.** Official historical lists were not obtainable, so top-500 by point-in-time market cap is used as a proxy (stated in the paper).

## Extensions

- **Real (CPI) and relative-to-Nifty ruin.** 10-year single-stock halving is 65.7% in real terms and 67.7% relative to the index.
- **Out-of-sample logit, refitted in real time,** using SD, VaR, CVaR, MaxDD, CurDD, −Mom, Dimson beta, log mcap, log turnover, penny and SME. It does not beat SD at the 50% or 70% barrier, but adds +0.10 AUC (SE 0.045) for a 90% loss within 1 year, where size carries the weight.
- **Dependence-aware model:** block bootstrap with L up to 1 year (Table 7, Fig. 6).
- **Post-2010 subsample** added to every headline cell.
- **Sector table** (appendix).
- **Robustness table** covering penny/SME/clean-actions/real/relative.

## Minor fixes

- Table 6 note: the cell count is now read from the run, and VR rows moved to the new VR table.
- Fig. A1: first eligible start is now Mar-2006, the y-axis is no longer truncated, and the "survivors" label is removed.
- 22.6 vs 22.5: the headline uses the 2,000-draw run (22.6) everywhere in the text. Variant tables use 1,000 draws with common seeds (22.7), and their notes say so.
- "Stop-losses eliminate wipe-outs" is now described as mechanical.
- The stop −50% P(end < 0.5) = 56.9% artefact is gone with index reinvestment: it is now 0.9%.
- Spearman sample: ≥ 12 start dates, stated.
- MaxDD is removed from the rank-correlation table because the relation is mechanical.
- The abstract leads with three findings.
- References: page ranges, years, journals and authors corrected; 12 references added.

## What would raise it further (data we could not get)

- Official historical NSE index constituents.
- Daily 91-day T-bill yields before 2011.
- NSE surveillance flags (T2T/ASM/GSM) and promoter pledging, for prediction.
