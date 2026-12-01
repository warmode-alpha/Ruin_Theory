# CLAUDE.md

Start with `RESEARCH_CONTEXT.md`. It holds the goal, the audience (risk modellers), data decisions, the pipeline, results and open items.

Rules for this repository:

- **Never commit CMIE Prowess raw data.** It is licensed. `data/raw/` and `data/processed/` are git-ignored; keep them that way.
- **Do not type numbers in the paper by hand.** Every number comes from the pipeline outputs: `outputs/tables/**`, `paper/experimental_log*.md`.
- **Regenerate tables and figures** with `python -m ruin paper`, `python -m ruin.v4.tables` and `python -m ruin.v4.figures`. Then compile `paper/latex/main.tex`.
- **Run the tests** with `.venv/bin/python -m pytest -q`.
- **Working style:** keep replies concise. When fixing something, go ahead and list each change with its reasoning.
