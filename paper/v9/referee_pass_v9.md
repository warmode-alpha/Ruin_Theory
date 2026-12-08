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
