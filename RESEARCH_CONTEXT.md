# Research context and handoff

Author: Arihant Bengani, Masters Union.

This file summarises the whole project so that you can pick it up in a new session without the original conversation. Read it first. `CLAUDE.md` points here.

## v12 (26 Dec 2026): gaps closed, journal version cut to 25 pages (read this first)

Asked by the author: list the gaps in the paper and fix them. Same branch, PR #9.
- `paper/latex/main.tex` is now the journal version, one question: do horizon-scaled models get multi-year path losses right? The 53-page v11 text (hedges, exits, surveillance, cross-market) is kept as `long_main.tex` + `long_appendix.tex`; its model-risk conclusions are superseded.
- New code `src/ruin/v11/gaps.py` (steps in the docstring; needs `python -m ruin download` and `clean --skip-audit`) and `src/ruin/v11/tables.py` (tables + `\V{key}` macros). Outputs in `outputs/tables/v11/`.
- **2008.** Models and data both restricted to April 2009 on: zero-drift daily GBM still understates one-year portfolio halving (0.38--0.56 vs 0.15--0.41 in the full sample, n = 3-10), but dependence-aware models that fit the full sample now overstate it (1.27--2.39 for the 63-day block bootstrap). Single stocks barely change.
- **Conflicting forecast tests.** Not the window: the 2007-08 starts. 10 stocks 1y, daily vol: 0.27 with 2007 starts, 0.77 / 0.91 (2y / 3y window) on common starts, 1.44 from 2009.
- **Delisting.** 132 of 399 non-merger exits keep trading on BSE. Using that path moves no probability by more than 0.1 pp; total loss for the rest, 0.8 pp.
- **Touch vs end.** 10 stocks, 3y: 16x in data, 1.8--2.9x in fitted models; the gap also holds without 2007-08 starts.
- `paper/submission/` rebuilt. Open for the author: rework text, Scopus check, email and declarations, licence, Zenodo DOI, submission and fee.

## v11 (26 Dec 2026): positioning against the published literature

Asked by the author: compare the paper with published ruin-theory work, build on it, get it published. Branch `claude/project-thread-i1xp7o` (built on the v10 branch).
- `paper/lit/positioning_2026-12.md`: comparison table, defensible claims, referee risks, journal choice, steps.
- Key point: the measure is known as intra-horizon (within-horizon) risk (Kritzman-Rich 2002, Boudoukh et al. 2004 MaxVaR, Bakshi-Panayotov 2010) and was uncited. Wang-Yeh-Cheng 2011 already show serial dependence is the first-order reason sqrt-of-time fails (47 indices, 10/30 days). Novelty = survivorship-free test on single stocks and small portfolios, deep losses, 1-10 years, out of sample.
- `paper/latex/main.tex` changed: abstract/keywords, intro positioning paragraph, contribution paragraph, Section 2 (intra-horizon risk, actuarial ruin theory, drawdown and dependence), Section 5.1 touch-vs-end multiples, Section 6.5 fragility of the average portfolio calibration (0.97 vs 1.39 vs 0.30). 24 references added; DOIs checked on Crossref except Martin-Shi (discussion paper, no DOI).
- Risk Journals (Journal of Risk) list only three permitted AI uses; Elsevier allows code/analysis with a declaration. The author must rework the text.

## v10 (Dec 2026): ruin-protection framework (formula, sizing rule, selection screens, do's/don'ts)

Asked by the author (2026-12-08): how to tackle risk of ruin in practice: a formula, selection criteria, do's and don'ts, protections. Branch `claude/project-thread-q26k2a` (built on v9 branch `claude/project-thread-s5p4ue`). PDF `paper/v10/framework.pdf` (5 pp, for risk modellers); copy in project files `final_v10/`.
- Code: `src/ruin/v10/framework.py` (backtest, `python -m ruin.v10.framework run`, ~1 min on 4 cores; needs `python -m ruin download`, `clean --skip-audit`, `python -m ruin.v4.run panel`), `analyze.py` (CSVs in `outputs/tables/v10/`; `units.parquet` is git-ignored), `numbers.py` (\V macros + tables), `figures.py`; build `paper/v10/build.sh` (needs only the committed v10 CSVs + v5 CSVs).
- Design: monthly starts Aug 2007-Sep 2025, 100 random EW buy-and-hold portfolios per start (n = 1, 5, 10, 20, 30), ruin = total wealth touches -50% (also -30%) within 1/3/5y. All inputs from the trailing 504 days only; formula has no fitted parameters (fully OOS).
- Formula: P(lose L in T) = 2 Phi(ln(1-L)/(sigma_m sqrt T)), zero drift, sigma_m = SD of overlapping 21-day log returns (x sqrt 12) of the EW portfolio. Realised/predicted: single stock 1.12/0.98/0.99 (1/3/5y); 10 stocks 1.12/0.73/0.63 (conservative beyond 1y); 1y regime-dependent (2007-13 1.38, 2014+ 0.46). Daily vol understates 10-stock 1y ruin 3.3x. Within-month AUC: 0.69 single stock, 0.52-0.59 portfolios (sizing tool, not timing).
- Sizing rule: f* = min(1, L/(1-exp(-z sigma_m sqrt T))), z = Phi^-1(1-alpha/2), static never-rebalanced T-bill bucket. alpha 5%: realised 5y halving 3.3% (1 stock, vs 46.4% unmanaged), 1.1% (10 stocks, vs 20.5%); 1y single stock 8.5% (2008 starts). Cost 10 stocks 5y 14.0 -> 12.6% geo; single stock geo rises 2.7 -> 8.5%.
- Screens (2014+, 5y): rank<=250 -17.8pp halving (10 stocks), low vol (<= cross-sectional median sigma_m) -15.2pp, knife (>50% below 1y high) -3.4, surveillance -2.0, penny/SME -1.4; none costs significant return. Full sample `core_lv` (rank<=250, no knife, no penny/SME, low vol; no surveillance filter): 10 stocks 5y halving 20.5 -> 4.5%, geo 14.0 -> 15.7%; + formula 0.3%; + stop (20% trail to Nifty, peak buy-back, T2T/GSM exit) 0.0%, geo 14.5%, p5 6.2% vs -3.7%.
- Limits: static bucket (no re-sizing tested), stop fills at next close without circuit locks, ~4 independent 5y windows, pledging untested.

## v9 (Dec 2026): India vs seven markets, full journal-style paper + two-page summary

Asked by the author (2026-12-08): build the cross-market comparison into a full research paper (observational; hypotheses only as open questions, author is reworking them) plus a 2-page summary of findings and all assumptions. Branch `claude/project-thread-s5p4ue` (= v7 branch `claude/project-thread-88mr4w` merged with v8 branch `claude/project-thread-nuwnlq`). PDFs also in project files `final_v9/`.
- Outputs: `paper/v9/xmarket_paper.pdf` (20 pp, "Ordinary Volatility, Persistent Losses"), `paper/v9/summary.pdf` (2 pp), `paper/v9/referee_pass_v9.md` (self-score 7.0/10, list of new analyses a referee would want).
- Build: `paper/v9/build.sh` runs `python -m ruin.v9.numbers` (365 `\V{key}` macros, 7 booktabs tables in `paper/v9/generated/`, `paper/v9/experimental_log.md`) and `python -m ruin.v9.figures` (figs 1-4 reuse v8 code, new fig5 horizon profile), then pdflatex/bibtex. Inputs: only committed CSVs in `outputs/tables/v6`, `outputs/tables/v7`, plus `data/external/worldbank/wdi_4mkts_2005_2024.csv`. No hand-typed numbers in the .tex.
- Panels: A = ruin panel (India Prowess + survivors, Brazil, Korea, Taiwan, Indonesia, S. Africa, US); B = like-for-like Yahoo (India, Brazil, China, Indonesia); C = indices local vs USD from Sep 2007.
- Citations: 12 added (`paper/lit/add_v9_citations.py`), verified on OpenAlex via WebFetch (scripts cannot reach OpenAlex/Crossref from the cloud proxy). Bekaert-Harvey 1997 and Morck-Yeung-Yu 2000 have no OpenAlex abstract (flagged `abstract=False`).
- Story: India ordinary on daily SD/MAD/semi-dev/correlation; extreme on persistence (VR 1m/3m, time under water, 1y downside deviation); reshuffling days removes India's excess; Shapley puts it on return sequence; excess is outside top-100 stocks; currency can flip rankings (Ibovespa 5.5% -> 51.3% in USD).
- Open: CIs on ruin levels (need per-start series), survivorship-free foreign data, USD portfolio ruin, causal tests (author's hypotheses).

## v8 (Dec 2026): India vs six markets, two-page observational summary 

Asked by the author (2026-12-07): a comparison of India vs the v6 markets (Brazil, Korea, Taiwan, Indonesia, South Africa, US) on return variability and risk of ruin, purely observational (no hypotheses on why), as a two-pager with figures to build on. Branch `claude/project-thread-nuwnlq` (built on v6 branch `claude/project-thread-p47y9a`, PR #5).
- Output: `outputs/v8_compare/india_vs_markets_summary.pdf` (2 pages: ruin by portfolio size 5y/1y, Table 1 India vs each market, variability strip chart, reshuffle/floor panels, data caveats). Copy in project files `final_v8/`.
- Code: `src/ruin/v8/compare_figures.py` (figures + `figure_data_*.csv` + `india_vs_market_table.csv`) and `src/ruin/v8/compare_pdf.py` (reportlab; every number in the text is read from the CSVs). Inputs are only the committed v6 CSVs in `outputs/tables/v6/` (xmarket_summary, xmarket_floor, hyp_quickstats, hyp_sequence_tests), so no Prowess/Yahoo download is needed to rebuild: `PYTHONPATH=src python -m ruin.v8.compare_figures && PYTHONPATH=src python -m ruin.v8.compare_pdf` (needs matplotlib, pandas, reportlab, pillow).
- Headline observations: 5y halving, 1 stock India 47.9% (survivors 44.0%) vs 26.8-51.3% (2nd of 7); 10 stocks 22.8% vs 6.9-15.9%; 30 stocks 18.6% vs 2.9-10.1%; 1->30 stocks removes 61% of single-stock ruin in India vs 73-92% elsewhere. Index ruin is typical (2.8% vs 0-7.1%); the equal-weight all-stock market is not (16.6% vs 0-9.7%). Volatility, drift and correlation levels are inside the foreign range; persistence is not (VR 1m 1.77 vs 0.99-1.32; time >30% below peak 34% vs 3-11%; longest spell 537 vs 123-209 days). 1-year ruin: India at the top of the range, not outside it.
- Not done (by design): no causal explanation. Foreign data are survivor-only; compare against the "India survivors" row.

## v7 (Dec 2026): why is India riskier? hypotheses v3 — builds on v8

Asked by the author (2026-12-07): testable hypotheses (macro, micro, SD, MAD, semi-deviation, downside risk) for why India is riskier than Brazil, China and Indonesia; author will pick which to validate. Branch `claude/project-thread-88mr4w` (built on v6 branch). Live doc https://claude.ai/artifact/1aBNpd7qHKJhDrcckjKkqx; repo copy `paper/hypotheses_v3_india_riskier.md`. No heavy tests run yet.
- Code: `src/ruin/v7/hyp_stock_stats.py` (like-for-like Yahoo survivors: `in_yahoo` = NSE listings today, `china` = random 2,000 of 5,222 SSE/SZSE, `brazil`, `indonesia`; stock SD/MAD/semi-dev, EW all/top-100/rest persistence, downside/upside variance ratios, block-shuffle ruin, floors), `src/ruin/v7/hyp_dist_stats.py` (index-level, local and USD). Markets `china` and `in_yahoo` added to `src/ruin/v6/xmarket_data.py` / `xmarket.py` FX map. Raw in `data/raw/xmarket/` (git-ignored). Macro: `data/external/worldbank/wdi_4mkts_2005_2024.csv` (fetched via WebFetch; cloud proxy blocks api.worldbank.org).
- Findings: India not riskier on daily dispersion (stock SD 41.9 vs 37.7-46.1; EW semi-dev 17.2 vs 16.1-23.2); riskier on persistence (EW VR1y 2.83 vs 0.75-2.05; 1y downside deviation 28.7% vs 12.7-22.7) and ruin (EW 5y halving 19.9 vs 7.7-8.8; 30-stock floor 15.8 vs 6.4-8.3; top-100 floor ordinary 7.9). Daily shuffle: India lowest ruin (0.6). Beyond-quarter dependence +9.4pp India vs China -6.9 (mean-reverts). China: more volatile, more limit hits (3.8% vs 2.1%), faster diffusion (delayed beta 0.11 vs 0.25), still half India's floor.
- Chain: H1 domestic credit cycle (NPL 5%+ 2015-21, peak 10%) / H2 valuation bust (mcap/GDP 98%) -> H3 RBI cannot ease (hikes 2010-11, 2013, 2018) -> H4 credit-dependent small-cap earnings (preferred) vs H5 slow diffusion, H6 bands, H7 forced selling (all weakened by quick stats) -> signature -> ruin. Test order A (free macro panel) -> B (data in hand) -> C (needs Prowess balance sheets/EPS/P/E) -> D counterfactual floor.
- Data note: install `pyarrow` before starting a Yahoo download (installing it mid-run breaks the final parquet write).

## v6 (Dec 2026): do the findings hold in other markets?

Asked by the author (2026-12-04): "compare with similar markets to check if this holds true". Branch `claude/project-thread-p47y9a` (built on v5 branch `claude/project-thread-4l1j7f`).
- Code: `src/ruin/v6/xmarket_data.py` (Yahoo download: every common stock listed today on the main exchange; US = random 2,000 of 5,512 NYSE/Nasdaq listings; raw in `data/raw/xmarket/`, git-ignored), `src/ruin/v6/xmarket.py` (one engine for every market: `python -m ruin.v6.xmarket build run tables latex text [market ...]`, ~3 min per market on 4 cores). India columns need the Prowess panel (`python -m ruin download`, `clean --skip-audit`, `python -m ruin.v4.run panel`).
- Outputs: `outputs/tables/v6/xmarket_summary.csv` (all statistics), main-text Table `tab:xmarket` (`outputs/tables/paper/v6_tab_xmarket.tex`) and Section `sec:xmarket` "Do the findings hold in other markets?", generated from `paper/templates/sec_xmarket.tex.in` (numbers filled from the CSV; edit the template, not the generated file). Abstract, intro (new fifth finding), implications (floor rule), limitations, conclusion updated. Second table `tab:floorwhy` (`v6_tab_floor_why.tex`).
- Design: monthly starts from Aug 2005; eligibility on prior 252 days (listed >=126, traded >=95%, median traded value >= USD 100k in 2026 $, FX from Yahoo); equal-weight buy-and-hold, 300 nested draws n=1..30; stop = 20% trailing to the index, buy back at pre-stop peak, next-close fills, 0.2% cost, 100 ten-stock portfolios; crash quarter = index >=20% below 1-year high; NW SE 60 lags. Indices: Nifty 50 TRI, Ibovespa (TR), KOSPI, TAIEX, JCI, JSE Top 40 (price), S&P 500 TR. Brazil: one share class per firm. Yahoo = survivors only.
- Survivorship calibration: India rerun on firms still listed in Sep 2026 (no exits) = what Yahoo gives. Gap: 5y halving 1 stock 47.9 -> 44.0, 10 stocks 22.8 -> 20.1, 30 stocks 18.6 -> 17.1; index and correlations unchanged; survivors make ruin look as if it rose after 2015 (change -5.1 -> -0.9pp) and hide the stop's return gain (+1.7 -> -0.1pp). So foreign levels are lower bounds, foreign trends biased up by a few points.
- Results (5y halving; 5 EMs + US, 2,000-stock random US sample): (a) floor general, height Indian: 30 stocks 2.9-10.1% abroad (US 9.8%) vs 18.6% India; correlation rises in crashes everywhere. (b) 10-stock ruin in worst 10% of quarters 88-100% everywhere; single-stock halvings with index down >=20%: Korea/Taiwan/Brazil 58-65% (market-driven), Indonesia/S. Africa/US 32-36% ~ India 37% (mixed, NOT "less idiosyncratic abroad"). (c) stop cuts 10-stock ruin everywhere (Korea 14.0->2.7, Indonesia 15.3->2.8, S. Africa 8.3->0.3, US 12.1->6.8) but only to the index's own rate (Taiwan 6.9->5.3, Brazil 11.6->6.5); geometric return effect -1.8 to +2.1pp, not general. (d) pre/post 2015: fell in Brazil and Taiwan, rose in Korea, Indonesia, S. Africa, little change US (+4.6, SE 9.3); India flat.
- Why India's floor is higher (`python -m ruin.v6.xmarket floor ...`, `xmarket_floor.csv`, Table `tab:floorwhy`): (1) composition: among each market's 100 most traded stocks India's 30-stock floor is 8.3%, inside the foreign range 3.1-11.0% (US 9.8%) -> India's eligible universe reaches deep into small caps; (2) not 2008: ex 2007-09 starts India 10.5% vs 0.1-6.5%; (3) drift, avg stock vol and implied correlation of the EW market are typical; Shapley on EW-market 5y halving: these three net -5 to +5pp, the standardised return sequence +11 to +21pp; reshuffling India's daily returns cuts its halving 22.7% -> 2.2% (foreign 0-2%); 1y variance ratio 1.24 India vs 0.63-0.76 Brazil/Korea/Taiwan/US (mean reversion). So: persistent small-cap drawdowns (2008, 2018-20), the same dependence behind the model shortfall.
- Data note: Yahoo rate-limits (HTTP 429) after ~5,000 symbols; the downloader backs off and resumes per market (skips markets whose index file exists). The cloud environment needed Yahoo hosts allowed (added to the Default environment 2026-12-04).
- Next: survivorship-free foreign data (e.g. CRSP for the US, Refinitiv/Compustat Global) would turn the levels into estimates; possible referee ask: currency (all in local currency).

## Previous work (v5, Dec 2026): hedging backtest

Asked by the author: "how do I really hedge and protect my capital (not diversification)? Backtest it exactly." Branch `claude/project-thread-4l1j7f` (built on v4.4).
- Code: `src/ruin/v5/hedges.py` (engine; docstring lists every lever and assumption), `src/ruin/v5/run.py` (`python -m ruin.v5.run run tables`, ~10 min on 4 cores; needs `python -m ruin download`, `clean`, `python -m ruin.v4.run panel` first), `src/ruin/v5/tables.py` (LaTeX tables + `fig_v5_frontier`).
- Outputs: `outputs/tables/v5/hedge_results.csv` (every lever x horizon 1/3/5/10 x n 1/5/10, samples `full` and `post2014`), `stop_gap_diagnostics.csv`, `hedge_cost_inputs.csv`; log `paper/experimental_log_v5.md`.
- Paper: new main-text Section "Which hedges cut ruin, and at what cost?" (`sec:hedges`, Table `tab:hedges`, `tab:gaps`, Fig. `fig:frontier`); Internet Appendix section `app:hedges` (1y and 10y tables). Abstract (194 words) and a seventh implication rule updated.
- Design: same survivorship-free paths; ruin on total wealth (stocks+cash+options); next-open fills, circuit locks, 0.2% costs, T-bill cash. Options priced by Black-Scholes (no option data): Nifty IV = 1.15 x realised (+4 put skew, floor 11%), stock IV = 1.10 x max(63d,252d realised)+3; F&O proxy = mcap rank <= 200; premium x1.5 sensitivity. Surveillance levers from 2014. Pledging NOT testable (only a Sep-2026 snapshot).
- Results (5y, all starts): single stock halves 47.7% unhedged (g 2.3%/yr). 30% trailing stop 0.7%, brake (halve at -20%) 4.1%, quarter Kelly 0.2%, vol target 11.3% — all RAISE g (cash beats one stock's volatility drag) but none beats buying the Nifty at the start. Nifty puts 44.3% (-1.9pp/yr), stock puts 45.0%, deletion exit 44.1%.
  Ten stocks: unhedged 22.7% (g 13.4%). 30% T-bill bucket 0.6% for -1.1pp; 20% bucket 5.2% for -0.7pp; brake 0.1% for -2.1pp; collar 8.3% for -1.6pp; vol target 8.5% for -1.7pp; Nifty puts 12.9% for -2.1pp; stops 0% for -4.7pp.
  Post-2014: surveillance purchase screen lowers single-stock halving 43.1->40.9% and raises g by 0.8pp (SE 0.2), the only near-free lever; exit on surveillance entry/deletion cuts 10-stock ruin 19.5->3.8% but costs ~5pp/yr (ASM flags also hit winners).
  Gaps: median stop fill 1.5% below stop; 6.1% of fills >10% below, 1.7% >20% below; 1.2% delayed by circuit locks (~8 days). Raises 5y single-stock halving under the stop from 0.1% (ideal) to 0.7%.
- Stop-loss sweep (`python -m ruin.v5.stop_sweep run tables`, ~5 min): trailing 10-50%, fixed 10-50%, proceeds to T-bills or Nifty 50 TRI, 1/5/10y; IA section `app:stopsweep`, `outputs/tables/v5/stop_sweep*.csv`. Single stock: tighter is better; 10% trailing into Nifty maximises CAGR (5y 12.1% vs 2.3% unhedged; ~= buying the index, triggers on 99.8% of paths). Ten stocks: no stop raises CAGR; 35% trailing into Nifty is the best trade-off (12.9% vs 13.4%, P(halve) 22.3 -> 5.0%); stops into T-bills cost 3-6 pp.
- Bayesian optimisation (`python -m ruin.v5.bayes_opt run tables`, ~8 min; GP + EI, 60 evals): jointly tunes stop type/level, reinvest, brake, bucket for 3y CAGR with P(halve) <= 10%, walk-forward folds 2012-2022; IA section `app:bayesopt`, Table `tab:bayesopt`. Chosen parameters unstable across folds (overfitting); OOS it does not beat the simple rules (1 stock +4.6pp vs +6.5 for trail 10% to Nifty; 10 stocks -2.5pp vs -1.0 for trail 35% to Nifty). Only stable choices: proceeds to the index, tight stop for single names.
- Stop rules beyond one-way exits (`python -m ruin.v5.stop_rules run tables`, ~15 min; slot simulator, 1 stock + 100 ten-stock portfolios per start, 5y/10y, no tax): re-entry (none / back to pre-stop peak / above 50-day MA), vol-scaled trailing stops (k x trailing vol, k 0.5-2), four return measures (mean, median, geometric, CE at RRA 2), and replacing a stopped stock (random / lowest vol / top 12-1 momentum) instead of the Nifty. Output `outputs/tables/v5/stop_rules.csv`, `v5_tab_stop_rules_{5y,10y}` (in the paper since 2026-12-03). Findings: 10 stocks, 20% trailing to Nifty with re-entry at the old peak: geo 14.9% vs 13.4% (5y, SE 1.3), 10y +0.9pp (SE 0.3), halving 22.0->3.2% (5y); MA50 re-entry whipsaws (3.5-9.5 trades/yr), no gain. Vol-scaled stops never beat fixed ones. Arithmetic mean always favours holding (rare multibaggers); median, geometric and CE favour stops for one stock. Replacement with a random stock adds +2.3pp (20% trail, SE 0.5) but halving ~10%; momentum replacement +8.6pp 5y / +5.6pp 10y but halving 17-18% (a momentum tilt, not a hedge); low-vol replacement no ruin but -1 to -3pp. Single-stock deterministic replacement crowds all slots into the same name and is not robust.
- Ruin structure diagnostics (`python -m ruin.v5.ruin_structure run surv tables`, ~10 min; `outputs/tables/v5/ruin_structure_*.csv`; in the paper since 2026-12-03). (1) Clustering: 1-stock 5y halvings are mostly idiosyncratic (median market share of the loss ~0, 37% occur with Nifty down >=20%); 10-stock halvings are market events (93% of hit dates in the worst 10% of quarters, 2008Q4/2020Q1 lead; R2 on Nifty max drawdown 0.6). (3) Surveillance: ASM flags run-ups, not collapses (median +37% in the year before, +23% in the month before entry; 1y abnormal return vs matched stock +2%, n.s.); T2T entries do worse (median -8%, mean -23% SE 15; 24% halve within a year vs 12% matched). Pooled 45% of the peak-to-trough loss is taken before entry. GSM: only 2 liquid events. (5) Saturation: 5y P(halve) n=1 47.5%, 10 22.7%, 20 19.6%, 30 18.4%, 50 17.5%; within 1pp of n=50 at 30 stocks (1y: 7). Floor ~16-18% = equal-weight Indian market risk (Nifty 2.8%). Avg pairwise corr 0.22 calm vs 0.37 in crash quarters (Nifty dd >=20%). (8) Regime: start months 2015+ vs before: 1y single-stock 21.4% -> 11.7% (-9.7pp, NW SE 7.1), market-adjusted -6.9 (SE 4.1); 5y 50.0 -> 44.5 (SE 11.9), 10 stocks unchanged 23%; ex-GFC pre 43% vs ex-COVID post 44%: no structural change once 2008 is removed.
- 2026-12-03, written into the paper (author approved): new main-text Section 8 `sec:sources` "Where does ruin come from?" with `sec:surv-event` (Table `tab:survevents`, Fig. `fig:survpath`: ASM flags run-ups, T2T entry 22.5% vs 12.6% halving, diff 9.9pp SE 2.9 bootstrapped over entry months; 44% of loss before entry), `sec:floor` (Table `tab:floor`: saturation ~30 stocks, floor ~17-18% 5y vs Nifty 2.8%; corr 0.22 -> 0.37 in 5 crash quarters), `sec:cluster` and `sec:regime` (IA Tables `tab:cluster`, `tab:regime`, IA section `app:timing`). Hedges section: new paragraph + Table `tab:stoprules` (key rules, full sample and from 2010) and IA section `app:stoprules` (full grids). Post-2010 check: 20% trail + peak re-entry, 10 stocks, +0.4pp (SE 1.4) 5y, +0.7 (0.4) 10y, P(halve) 0 -> protection robust, return gain not. Abstract (184 words), intro 4th finding, 8th implication rule, limitations, conclusion updated. Wide tables are capped with `src/ruin/v5/latex.py:fit` (adjustbox). Regenerate: `python -m ruin.v5.ruin_structure tables paper`, `python -m ruin.v5.stop_rules tables`.
- 2026-12-03 (author: "correct this and backtest"): `python -m ruin.v5.robust_rules reentry asm tables` (~5 min). (a) ASM rules while held, starts from 2014 (main Table `tab:asmrules`): single stock, halve on ASM +1.2pp (SE 0.2), + T2T/GSM exit +2.0 (0.8), P(halve) 43.1 -> 38.5%; ten stocks, every ASM rule costs (halve -1.2, 15% trail -2.8), exit on T2T/GSM alone -0.3 (0.4) with ruin 19.7 -> 16.4% = the efficient surveillance rule. (b) Stop + buy-back grid 15-35% x peak 90/95/100% / rebound 20/30% (IA `tab:reentrygrid`): all peak buy-backs beat holding at 10y (+0.5-1.1 all, +0.3-1.0 from 2010, SE 0.3-0.5); 5y within ~1 SE; rebound worse; no buy-back always loses. Walk-forward pick (IA `tab:reentrywf`) -1.1pp OOS (early folds pick fast rebound re-entry from 2008); fixed 20%/peak +0.3-0.4 (SE >2), ruin 0. Paper text: protection robust at no cost, return gain small/consistent sign, secure only at 10y.
- 2026-12-03 (not in paper yet; author will ask): `python -m ruin.v5.stop_where stocks wf dist tables` (~15 min). Tables `v5_tab_stop_cost`, `v5_tab_stop_where`, `v5_tab_stop_where_wf`, `v5_tab_stop_dist`, fig `fig_v5_stop_dist`; CSVs `outputs/tables/v5/stop_cost.csv`, `stop_where_*.csv`, `stop_dist.csv`. (1) Return given up, 10 stocks 5y, 20% trail: to Nifty mean -3.4pp, median -0.8, geometric -0.6 (SE 1.6); to T-bills -8.7/-5.9/-5.3. Single stock: mean always lower, median/geo higher into Nifty. Per stock: mean 5y wealth change -30% of invested (SE 22) though 60% of stocks are helped (median +33%): the cost is the multibagger tail. (2) Where: no characteristic (size, trend, 12-1 momentum, RS vs Nifty/sector, vol, market trend) makes a plain stop pay on the mean; Large caps near neutral (-2%, SE 6); sectors where stops add: services, transport/telecom, textiles, banks, construction; hurt most: auto, machinery, IT, pharma, chemicals. Relative-to-Nifty/sector stops ~= absolute. Walk-forward selection by characteristic does not beat applying the buy-back stop everywhere (+0.4pp 3y, SE 2.4); picks unstable. Group company not in Prowess export. (3) Distribution, random 10-stock portfolios, 5y CAGR: no stop p1/p5/p50/p95/p99 = -10.5/-4.2/12.9/36.6/48.8; 20% stop to Nifty 0.7/3.7/12.5/23.3/29.9; with buy-back 1.0/4.3/14.4/28.7/37.1. Not normal: right-skewed, left tail cut by stops.
- Next: author review of the new section; possible extensions: real option quotes (NSE bhavcopy F&O archives) to replace modelled premiums; re-entry rules after stops; pledge history if XBRL filings can be collected.

## Previous milestone (v4.4, Dec 2026)

The independent review of v4.3 (`/mnt/project-files/reviews/review_v4_3.md`, also PR #3 as `paper/review_v4_3.md`) rated the modeller paper 8.0/10 and the retail note 7.0/10. The author approved all fixes. Status (pushed after each milestone):
- [x] Retail note rewritten (`paper/latex/retail.tex`, 5 pp, ~1,650 words). Changes:
  - The "treat it as a floor" claim is replaced by "right on average, wrong in timing".
  - The stop-loss table shows means next to medians, and the index's spread across start months.
  - Figures are re-drawn without jargon (`python -m ruin.v4.retail` writes `outputs/figures/retail_*.pdf` and `outputs/tables/v4/retail_numbers.csv`).
  - Added a one-page infographic (`outputs/figures/retail_infographic.pdf`).
  - Added the Nifty 50 comparison: the index itself halved within 10 years for 3.8% of start months, all bought just before 2008.
- [x] Zenodo-ready release: `CITATION.cff`, `.zenodo.json`, `RELEASE.md`. The author must pick a licence, check what derived data can be public, make the repo public and tag `v4.4.0`. The paper and title page carry a "DOI [to be added on release]" placeholder.
- [x] Table 7 note explains why its empirical rates differ from Table 2 (400-stock subsample).
- [x] AR-GARCH out of sample: `src/ruin/v4/forecast_ar.py`, step `python -m ruin.v4.run forecast_ar` (about 10 min on 4 cores; caches `data/processed/v4_forecast_ar_units.parquet`); table `v4_tab_forecast_ar` (Table 11). Single stocks: calibrates 70% losses (0.88). Portfolios: overstates 1-year halving 1.4–2.7×; timing correlation −0.15 to 0.06. It does not solve portfolio timing.
- [x] Abstract (188 words) and intro now say the 18–42% shortfall is in-sample, and that out of sample portfolio forecasts are close on average only because errors offset and miss timing.
- [x] Rebuilt (main 33 pp, Internet Appendix 9, retail 5); submission package and `/mnt/project-files/final_v5/` refreshed. Self-ratings in `paper/referee_pass_v4_4.md`: modeller 8.5, retail 8.3.

Next steps:
- Author: licence + Zenodo DOI (`RELEASE.md`).
- Author: check the PBFJ guide and submit (`paper/submission/README.md`).
- Author: post the retail note on SSRN; pitch a short version to Mint, Moneylife or Enterprising Investor.
- Research: a regime-switching forecaster for portfolio timing.

Earlier v4.3 work: zero-drift comparison and in-sample AR-GARCH (Section 6.3), OOS multipliers (Section 6.6), Internet Appendix, first retail note.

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
| v4.4 | Out-of-sample AR-GARCH, in-sample/OOS framing in abstract, Zenodo metadata, retail note rewritten (5 pp, plain figures, infographic, Nifty 50 comparison). | Same branch. `paper/referee_pass_v4_4.md`. |
| v4.3 | Zero-drift and AR-GARCH model comparison, OOS multipliers, Internet Appendix, retail-investor note. | Same branch. `paper/referee_pass_v4_3.md`. |
| v5 | Hedging backtest (Section `sec:hedges`), branch `claude/project-thread-4l1j7f`. | See top of this file. |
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
