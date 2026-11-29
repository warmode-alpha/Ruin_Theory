---
name: research-paper-orchestra
description: Turn raw research materials (idea notes, experiment results, figures) into a rigorous, submission-ready research paper using a staged multi-agent workflow adapted from PaperOrchestra (Song et al., COLM 2026). Use when the user wants to plan, structure, write, cite, or refine a research paper or its methodology/results sections, or wants an empirical pipeline set up so its outputs feed cleanly into a paper.
---

# Research Paper Orchestra

A staged workflow for writing research papers that are **grounded in the data, honestly scoped, and properly cited**. Adapted from PaperOrchestra (Song, Song, Pfister, Yoon — Google Cloud AI Research, COLM 2026), which beat single-agent and AI-Scientist-v2 baselines by 50–68% on literature review and 14–38% on overall quality in human evaluation. The gains came from three things: (1) separating planning, literature, plotting, writing and refinement into distinct steps; (2) verifying every citation against a real database; (3) a refinement loop that only accepts edits that measurably improve the draft.

Full adapted prompts: `references/agent-prompts.md`. Scoring rubrics: `references/rubrics.md`.

## The five inputs (collect before writing anything)

| Symbol | File | What it holds |
|---|---|---|
| I | `paper/idea.md` | Research question, method, contributions, theory/equations. **No results.** |
| E | `paper/experimental_log.md` | Every number, table, setup detail, and observation. **The only source of truth for results.** |
| T | `paper/template.tex` | Target LaTeX template (journal/conference/working-paper). |
| G | `paper/guidelines.md` | Venue rules: page limit, mandatory sections, citation style, cutoff date. |
| F | `outputs/figures/` | Existing figures (optional; else generated in Step 2). |

If the project has code, **the pipeline should write `experimental_log.md` itself** (numbers copied by code, not by hand) so the paper can never drift from the results.

## Workflow

```
Step 1 Outline ──┬── Step 2 Plotting ──────┐
                 └── Step 3 Literature ────┴── Step 4 Section writing ── Step 5 Refinement (≤3 rounds)
```
Steps 2 and 3 are independent and can run in parallel (only spawn subagents if the user asks for them; otherwise do them sequentially yourself).

### Step 1 — Outline (JSON)
Produce `paper/outline.json` with three keys (schema in `references/agent-prompts.md`):
- `plotting_plan`: each figure's id, type (`plot`/`diagram`), data source (`idea.md`/`experimental_log.md`/`both`), objective, aspect ratio.
- `intro_related_work_plan`:
  - **Introduction = macro context (10–20 papers):** hook hypothesis, problem-gap hypothesis, 3–5 search directions (impact/urgency, surveys, foundational papers).
  - **Related Work = micro technical clusters (30–50 papers):** 2–4 methodology clusters, each with SOTA mission, *limitation hypothesis*, narrow limitation-search queries, and *the bridge* (how our work resolves that limitation).
  - Keep intro and related-work searches non-overlapping.
- `section_plan`: per section/subsection, content bullets that **point at specific source material** ("Derive Eq. 3 from idea.md", not "describe the model"), and **exhaustive citation hints** for every dataset, model, metric, estimator, software package and foundational method used. No orphan subsections (if X.1 exists, X.2 must).

**Claim scoping rule:** the problem gap and every claim must be scoped to what the experimental log actually tests. Do not over-generalise (e.g., "Indian equities 2005–2025, survivors only" ≠ "equity markets").

### Step 2 — Figures
- Follow the plotting plan; one consistent style; labelled axes with units; colour-blind-safe palette; save PNG (300 dpi) + PDF. Load the `dataviz` skill if available.
- Every figure must be regenerable from code + saved data. Never hand-edit a plotted number.
- Write captions as plain text, no "Figure X:" prefix, stating what the reader should conclude.
- Inspect each rendered image before using it; describe only what it actually shows.

### Step 3 — Literature review (verified citations only)
1. **Discover** candidates from the outline's search directions (web search).
2. **Verify** each candidate against a bibliographic API (Semantic Scholar, Crossref, or OpenAlex): fuzzy title match ratio ≥ 0.70, prefer exact year match, must have a retrievable abstract, must predate the cutoff date. Discard anything that fails.
3. **Deduplicate** by paper ID; build `paper/citation_map.json` (key, title, authors, year, venue, abstract, DOI) and `paper/references.bib`.
4. **Write Introduction + Related Work** citing **only** keys in `citation_map.json`; use ≥ 90% of the verified pool. Group works thematically ("Several studies [A,B,C] ..."), state trade-offs and gaps; avoid paper-by-paper summaries.
5. Never claim to beat a cited paper unless that paper is an evaluated baseline in the experimental log; otherwise frame it as concurrent/orthogonal/conceptual.
6. Known failure mode: foundational, "obvious" references get skipped. Explicitly check for them (e.g., the canonical source of each model/estimator/test used).
7. If the bibliographic API is unreachable, **tell the user** — do not cite from memory.

### Step 4 — Section writing
- Fill Abstract, Method, Data, Results, Discussion, Conclusion into the template, preserving already-written sections and the preamble.
- **Every number comes from `experimental_log.md`**, verbatim. Tables in booktabs (`\toprule/\midrule/\bottomrule`). Report uncertainty (SE / CI) where the log has it.
- Math only where supported by idea.md/log; define every symbol once.
- Include ablations/robustness and an honest "what works, what doesn't, why" analysis; limitations section with data limitations stated plainly.
- Use every figure in the plotting plan; reference each in text; all figures/tables before Conclusion unless in the Appendix.
- LaTeX hygiene: matched environments (`figure*` closes with `figure*`), no duplicate labels, escaped `& % $ # _ { } ~ ^ \`, only existing figure files. Compile and fix errors.

### Step 5 — Iterative refinement (simulated peer review)
Loop up to **3 rounds**:
1. Review the compiled draft with the reviewer rubric (`references/rubrics.md`): per-axis scores + strengths, weaknesses, questions.
2. Revise to address weaknesses and fold answers to questions into the text (no separate response letter). Log edits in `paper/worklog.json`.
3. Re-score. **Accept** the revision only if overall score rises, or ties with no sub-axis falling. Otherwise **revert** and stop.

Hard rules in refinement:
- Ignore reviewer requests for new experiments/data not in the log — do not fabricate results or promise future work to satisfy them. Instead, surface those requests to the user as possible additional analyses.
- Don't game the score: adding boilerplate limitation lists or citation padding is not an improvement.
- Preserve listed strengths; don't let polishing dilute technical specifics.

## Integrity rules (override everything else)
1. Results come only from the experimental log; no invented numbers, baselines, datasets or citations.
2. Weak, null, or negative results are reported honestly.
3. Every citation is verified and predates the cutoff.
4. Claims are scoped to the data actually analysed; data limitations (e.g., survivorship bias) are stated in Methods and Limitations.
5. The human author remains accountable — flag every judgement call to the user rather than deciding silently.

## Checklist before handing over a draft
- [ ] idea.md / experimental_log.md / guidelines.md exist and are current
- [ ] outline.json complete; every subsection has source pointers and citation hints
- [ ] all citations verified; ≥ 90% of pool cited; no unverified keys
- [ ] every number in the .tex traceable to the log (spot-check with grep)
- [ ] every figure regenerated from code, referenced in text, caption accurate
- [ ] compiles cleanly; no orphan subsections; anonymised if double-blind
- [ ] refinement worklog shows score history; no accepted regressions
- [ ] limitations and data caveats present
