# Research context and handoff

Author: Arihant Bengani, Masters Union.

This file summarises the whole project so that you can pick it up in a new session without the original conversation. Read it first. `CLAUDE.md` points here.

## Current work in progress (v4.3, Dec 2026) — read this first

Request from the author: fix the 7.5/10 review of v4.2 (https://claude.ai/artifact/3ukL6oeDYnnbUdkZ9fLGiD) and write **two papers**: one for risk modellers (journal version, `paper/latex/main.tex`) and one for retail investors (plain language).

Status (updated at each milestone; commits are pushed after each one):
- [x] 1. Zero-drift model comparison + explicit dependence models (AR(1)-GARCH, AR(5)-GARCH). Code `src/ruin/v4/zerodrift.py`, step `python -m ruin.v4.run zerodrift`; outputs `outputs/tables/v4/zero_drift_*.csv`, table `v4_tab_zerodrift`.
  - 1-year shortfall survives zero drift (GBM0 captures 0.18 for 10 stocks, 0.38 for 3 stocks vs 0.16/0.24 drift-matched). At 3–5 years most of the gap is drift (GBM0 0.59 at 3y, 0.89 at 5y for 10 stocks).
  - AR(1)-GARCH lifts 1y capture to 0.54–0.65, AR(5)-GARCH to 0.62–0.71; zero-drift block bootstrap (L=63) 0.92–0.96; GBM with monthly-return volatility 0.72–0.79. So explicit short-lag AR closes about half the gap; the rest is longer-lag dependence.
- [x] 2. OOS multipliers table `v4_tab_multipliers` (realised / trailing-3y forecast) replaces the in-sample multipliers.
- [x] 3. Modeller paper restructured: new Section 6.3 (zero drift, AR-GARCH), OOS multipliers in Section 6.6, abstract 187 words, revised intro/implications/conclusion. Surveillance, exit rules, robustness details, data details and four supplementary floats moved to `paper/latex/internet_appendix.tex` (9 pp; cross-refs via `xr-hyper`). Main text ends p. 30 (34 pp with references). Build everything with `paper/latex/build.sh`. Submission package updated (abstract, highlights, cover letter, PDFs, `internet_appendix.pdf`).
- [x] 4. Retail-investor note `paper/latex/retail.tex` / `retail.pdf` (8 pp, plain language). Every number is taken from the v4 tables (headline, size, survivor, n-stocks, exits, surveillance, OOS forecast); keep it in sync if those change.
- [x] 5. PDFs rebuilt with `paper/latex/build.sh`; submission package updated; `paper/referee_pass_v4_3.md` (self-rated: modeller paper 8.5/10, retail note 8/10).

Independent review of v4.3 (1 Dec 2026): `paper/review_v4_3.md`. Modeller paper 8.0/10, retail note 7.0/10. Top open items: (1) state in the abstract that out-of-sample zero-drift daily GBM is calibrated in the large for portfolios (Table 11 multiplier ~1.0) while in-sample capture is 18-42%; (2) out-of-sample AR(5)-GARCH forecaster; (3) note that Table 7 uses a 400-stock subsample; (4) public code/DOI. Retail note: soften the 'treat as a floor' claim (Sec. 9), report means and the index spread in Table 5, remove jargon from figures, cut to ~1,800 words.

Next steps if continuing: an out-of-sample AR-GARCH forecaster; a regime-switching model for portfolio timing; verify the PBFJ guide (abstract limit, anonymisation, AI policy) and submit (see `paper/submission/README.md`).

## Goal and audience

The paper is about the **probability of ruin for undiversified (concentrated) Indian equity investors**: the probability that wealth *touches* a 50%, 70% or 90% loss within 1, 3, 5 or 10 years. This is a first-passage measure, not a terminal one. It covers single stocks and equal-weight buy-and-hold portfolios of n = 1–30 stocks.

The **audience is risk modellers** (decided by the author, 30 Nov 2026). Many of them handle concentrated portfolios, and the paper is meant to inform their judgment. The paper is therefore framed as *model risk in first-passage loss probabilities*.

Current title: *Model Risk in First-Passage Loss Probabilities for Concentrated Equity Portfolios: Survivorship-Free Evidence from India.*

## Versions

| Version | Data | Status |
|---|---|---|
| v2 | Yahoo Finance prices for the 2026 Nifty 500 (survivor sample) | Superseded. Outputs are archived in `outputs/archive_yfinance_v2/`. |
| v3 | CMIE Prowess, all 3,843 NSE firms 2005-08 to 2026-09, including 660 exits | Was PR #1 (branch `claude/project-thread-ibimri`). A referee review rated it 6/10. |
| v4 | Same data. Implements every referee fix and is reframed for risk modellers. | Branch `claude/project-thread-cczoc4` (PR #2). Paper is `paper/latex/main.tex` / `main.pdf`. |
| v4.3 | Zero-drift and AR-GARCH model comparison, OOS multipliers, Internet Appendix, retail-investor note. | Same branch. `paper/referee_pass_v4_3.md`. |
| v4.1–4.2 | Adds the out-of-sample forecast test and the browser-collected data (point-in-time index membership, surveillance, T-bills). | Same branch. Self-rated 8/10 for PBFJ (`paper/referee_pass_v4_2.md`). Submission package in `paper/submission/`. |

The v3 referee review (Claude Doc): https://claude.ai/artifact/2Ufc9Vec6FKXayyzxgxTnU. Every item and how it was handled is in `paper/v4_referee_changes.md`.

## Data (licensed, never commit)

- **Prowess prices.** CMIE Prowess daily prices, vintage 30 Sep 2026, 29 zip parts. Put them in `data/raw/prowess/zips/`, which is git-ignored. They are licensed and must not be redistributed. `config.data.source: prowess`, and `python -m ruin download` ingests them.
- **Total-return index.** Built from the close ratio on unflagged days and the Prowess `returns` field (includes dividends) on flagged ex-dates.
  - Unadjusted demergers or capital reductions (|move| > 35% on a flagged day) use NSE adjustment factors where available (1 case). The other 90 cases get an ex-day return of 0.
  - 589 one-day reversing spikes are removed.
- **Exits.** 261 mergers or voluntary delistings get δ = 0. The other 399 exits get δ = −30% (Shumway). Sensitivity runs use 0 and −100%.
- **Eligibility** is point-in-time at each monthly start date, using the previous 252 days:
  - listed on at least 126 of those days;
  - failed to trade on at most 5% of them;
  - median turnover of at least ₹1 crore in 2026 prices.
- **Size classes** use point-in-time NSE market-cap rank among all NSE firms, following SEBI 2017: Large 1–100, Mid 101–250, Small 251–500, Micro 501+.
- **Penny and SME stocks.** Penny means close below ₹10. SME stocks are detected from fixed trading lots.
- **Reference series** in `data/reference/`:
  - Nifty 50 TRI;
  - cash rate: FRED `INDIR3TIB01STM` from Nov 2011; before that the monthly mean RBI 91-day T-bill cut-off yield (`data/external/india_tbill_91d.csv`);
  - CPI from the World Bank;
  - the November 2026 Nifty 500 list.

## Pipeline

All runs are seeded (master seed in `config/config.yaml`, named streams in `ruin.rng`).

```
python -m ruin download | clean --skip-audit | empirical | models | compare | paper
python -m ruin.robustness merton_thr_mc ; python -m ruin.robustness bootstrap_mc
python -m ruin.mitigation_pipeline           # OOS indicators, v3 exit tables
python -m ruin.v4.run panel ci vw variants defs exits vr beta blocklen predict sector buckets forecast indexpit surv exits_cash
python -m ruin.v4.tables ; python -m ruin.v4.figures
cd paper/latex && pdflatex main && bibtex main && pdflatex main && pdflatex main
```

- `models` takes about 100 minutes on 4 cores. Each robustness run takes about 25 minutes.
- The v4 `variants` step takes about 35 minutes. The `forecast` step takes about 12 minutes (cached in `data/processed/v4_forecast_units.parquet`).
- Numbers are logged in `paper/experimental_log.md` (v3) and `paper/experimental_log_v4.md` (v4).
- Methods are in `paper/methods.md`.

## Main v4 results

These numbers are what the paper reports.

**Headline ruin rates**
- A single stock halves within 10 years with probability 57.0% (MBB 95% CI 49.8–63.9; start-year cohorts range 41–78%). It loses 90% with probability 21.0%.
- A 10-stock portfolio halves within 10 years with probability 22.6%.

**By size class**
- Over 10 years, halving: Large 38.3%, Mid 52.0%, Small 61.4%, Micro 75.0%.
- Over 10 years, 90% loss: Large 8.0%, Micro 33.8%.
- A value-weighted single stock is close to the Large class.

**Survivorship** (10-year probability of a 90% loss)
- All firms: 21.0%. Survivors only: 12.6%. Point-in-time top 500: 17.8%. 2026 Nifty 500 list: 3.6%.
- The 2026 Nifty 500 result reproduces the old Yahoo survivor result.

**Real and relative ruin** (10 years, single stock, halving)
- Real (CPI-deflated): 65.7%.
- Relative to the Nifty 50 TRI: 67.7%.

**Model risk**
- GBM, Student-t, GARCH and Merton capture 15–29% of 1-year ruin for 3–10 stock portfolios, and 31–41% of 3-year ruin.
- Fat tails and jumps do not help.

**Mechanism**
- An i.i.d. bootstrap (L = 1) understates ruin as much as GBM does.
- The model/empirical ratio rises monotonically with block length (10 stocks, 1 year: 0.16 at L = 1, 0.44 at 1 week, 0.67 at 1 month, 0.79 at 3 months, 0.92 at 1 year).
- So the shortfall comes from dependence across days, not from tail shape.

**Where the dependence sits**
- The 1-year variance ratio is 1.01 for the Nifty 50 TRI, 1.23 for the value-weighted top 100 and 2.27 for the equal-weighted eligible universe. Most of the dependence is in small, thinly traded stocks.
- For large-cap portfolios, 1-year ruin occurs only for 2007–08 start dates. There GARCH helps most.

**Long horizons**
- At 10 years, deep-loss probabilities for diversified portfolios are overstated by the models (2.9×).
- The cause is drift convexity: 7 of 100 portfolios with negative drift account for 57% of it.

**Out-of-sample forecasts** (Section 6.4, Table `tab:forecast`, Fig. `fig_v4_forecast`; trailing 3-year data only, zero drift, starts from Aug 2008)
- Single stocks, 70% loss within 1 year: daily-vol GBM forecasts 0.47 of the realised rate, i.i.d. bootstrap 0.45, GBM with volatility from overlapping 21-day returns 0.89, 63-day block bootstrap 0.95. For a 90% loss: 0.03 / 0.03 / 0.23 / 0.39.
- Monthly-return volatility also ranks best (within-date AUC 0.76 halving, 0.78 for 70%, vs 0.74 daily).
- Portfolios: no forecaster has timing (corr. over start dates −0.25 to −0.02). Realised ruin clusters in 2008 and 2017–19 starts; forecasts peak after crises. Zero-drift i.i.d. is ~calibrated on average (0.97, 10 stocks 1y) only through offsetting errors; dependence-aware forecasts overstate 1.6–4.2× at 50%.
- Calibration guidance revised: monthly-return volatility for single names; for portfolios report an i.i.d.–dependence-aware range plus stress scenarios.

**Index membership and surveillance (v4.2)**
- 10-year 90% loss, single stock: PIT Nifty 500 (rebuilt) 15.1% vs top-500 proxy 17.8% vs 2026 Nifty 500 3.6%. PIT Nifty 50 7.3% vs 2026 Nifty 50 0.0%; halving 36.9% vs 18.4%.
- Surveillance flag at purchase (5.4% of stocks): 1-year halving 29.7% vs 11.0%; 70% loss 11.3% vs 2.7%. Within trailing-SD quintiles still +7.7 pp (SE 4.2) at 1y/50%, +14.8 pp (3.0) at 5y/70%. Adds ≤ 0.01 AUC to the logit → use as an override, not a score input.

**Ranking risk measures**
- Spearman ρ with P(halve): SD and VaR 0.68–0.76, daily beta 0.12–0.16, Dimson beta 0.25–0.31, weekly beta 0.32–0.36.
- Out-of-sample AUC for SD is about 0.72.
- A real-time logit does not beat SD, except for a 90% loss within 1 year (+0.10 AUC, where size matters).

**Exit rules** (next-open fills, circuit locks, costs, Nifty reinvestment)
- None beats buying the Nifty 50 TRI at the start on median or certainty-equivalent wealth (10 years: index 3.22 vs 30% trailing stop 2.88).
- Holding the stock has the highest mean (4.06) but a CE(γ = 2) of only 0.16.
- The v3 claim that a trailing stop beats holding was dropped.

## Limitations and open items (could raise the paper further)

**Browser-collected public data (Dec 2026, in `data/external/`, sources in `data/external/SOURCES.md`)**
- Validate with `python -m ruin.data.external`; loaders in `src/ruin/data/external.py`.
- T-bills (337 auctions 2005–11): replace the pre-2011 cash proxy. Effect on exit results ≤ 0.004 in median wealth.
- Index changes (2,260, 2005–26) + Dec-2026 lists: `pit_membership` rebuilds point-in-time Nifty 50/500 (92% of changes matched by ISIN/symbol/name). Step `indexpit` adds variants `nifty500_pit`, `nifty50_pit`, `nifty50_today` to `population_variants.csv`.
- Surveillance (48k ASM/GSM/T2T entry-exit records, 2013–26): step `surv` (starts from 2014).
- Promoter pledging: only a current snapshot exists (kept in `data/external/snapshots/`, not used: look-ahead).

**Data we could not obtain**
- Historical promoter pledging (only per-company XBRL filings from ~2016; no bulk route).

**Known limitations**
- There are only about two independent 10-year windows, so 5- and 10-year results are descriptive.
- Model parameters are fitted in sample.
- 90 demergers get a zero ex-day return.

**Possible extensions**
- Leveraged or withdrawing investors (margin-call ruin).
- Regime-switching or longer-memory dependence models (AR-GARCH done in v4.3; it closes only about half the gap).
- Other markets with survivorship-free data.

**Paper tasks**
- Chosen target: Pacific-Basin Finance Journal. The package is in `paper/submission/` (anonymised manuscript, title page with declarations, highlights, cover letter, SSRN version and abstract); see its README for the steps only the author can do (email, confirmations, checking the guide and the AI policy). Alternatives: Journal of Risk, Journal of Risk Model Validation. FAJ would need a version about half the length.
- Build: `pdflatex main` gives the named version; `pdflatex manuscript_anon` (`\def\ANON{1}`) gives the anonymised, double-spaced, line-numbered version. Run bibtex on each.
- Remaining weaknesses: `paper/referee_pass_v4_2.md`.

## Working preferences

- Concise replies.
- Go ahead with fixes, and list each change with its reasoning.
- Never commit Prowess raw data.
