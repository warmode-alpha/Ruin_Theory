# Simulated referee pass, v9 cross-market paper (2026-12-08)

Rubric: research-paper-orchestra `references/rubrics.md`. One round; revisions applied are listed.

| Axis | Score /10 | Note |
|---|---|---|
| Question and relevance | 8 | Clear practitioner question; one engine across markets. |
| Data and design | 6 | India survivorship-free; foreign survivor-only (calibrated on India, not removed). |
| Evidence and inference | 6 | Large, multi-statistic gaps; few independent 5y windows; no CIs on levels. |
| Honesty and scoping | 9 | Observational; mechanisms only as open questions; currency and survivorship caveats stated. |
| Writing and presentation | 8 | 5 figures, 7 generated tables, every number from code. |
| **Overall** | **7.0** | Descriptive cross-market contribution. Reaches ~8 with causal tests and survivorship-free foreign data. |

Revisions made in this pass: removed two unverified interpretive claims (China drawdown episode, ranking wording at 1y);
added WDI NPL numbers via the generator instead of typed text; tied every claim to a table or figure.

Requests that need NEW analyses (not done, surfaced to the author):
1. Block-bootstrap confidence intervals on ruin levels per market (needs per-start series; rerun v6 engine with Yahoo data).
2. Survivorship-free foreign data (CRSP for the US; Compustat Global / Refinitiv).
3. Portfolio-level ruin in USD.
4. Causal tests of the open questions (macro panel; Prowess fundamentals).

## Round 2 (2026-12-08, after implementing the round-1 asks)

Implemented: full rerun on fresh Yahoo data + Prowess (`src/ruin/v9/run_all.sh`); 95% circular block-bootstrap
intervals on every ruin level (block 60 months, 2,000 reps; Table `tab:ci`); paired India-minus-market intervals on
common start months (Table `tab:diff`, Fig. 6); survivorship sensitivity with break-even multiple k* (Table `tab:surv`);
portfolio ruin in USD (Table `tab:usd`); Lo-MacKinlay robust z for variance ratios (Table `tab:vr`).

| Axis | R1 | R2 | Note |
|---|---|---|---|
| Question and relevance | 8 | 8 | Unchanged. |
| Data and design | 6 | 7 | Survivorship bounded (k* >= 7.7 at 30 stocks); still not removed abroad. |
| Evidence and inference | 6 | 7.5 | Levels have wide CIs; paired 30-stock gap significant vs 5/6 (not Indonesia); 4/6 survivor-matched. VR z 4.6-7.7 India. |
| Honesty and scoping | 9 | 9 | USD result reported even though it weakens the headline (India inside foreign range in USD). |
| Writing and presentation | 8 | 8 | 6 figures, 12 generated tables. |
| **Overall** | **7.0** | **7.5** | Accepted (no axis fell). |

What still caps it below 8: no causal test (author reworking hypotheses), foreign survivorship only bounded,
Indonesia not distinguishable, single-stock differences not significant.
