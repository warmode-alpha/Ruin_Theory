# Data requests for the ruin paper (v4 → v5)

These four datasets were the only things we could not collect from the cloud session. Each `0N_*.md` file is a self-contained prompt for **Claude in Chrome**: upload or paste ONE file per browser session, let it finish, save the CSV, then start a new session for the next chunk.

| File | Dataset | Priority | Chunks (one browser session each) |
|---|---|---|---|
| `01_tbill_91d.md` | RBI 91-day T-bill cut-off yields, Aug 2005 – Dec 2011 | High, small | 1 |
| `02_index_membership.md` | Nifty 50 / Nifty 500 constituent changes, 2005 – 2026 | High | 4 (by year range) |
| `03_surveillance_asm_gsm.md` | NSE ASM / GSM / trade-for-trade stock lists, 2013 – 2026 | Medium | 4 (by year range) |
| `04_promoter_pledging.md` | Promoter pledged shares, quarterly, 2009 – 2026 | Lower, largest | 1 per year (try bulk download first) |

## Rules every prompt follows
- Output is a CSV with the exact header given, UTF-8, ISO dates (YYYY-MM-DD), one row per record, no merged cells.
- Every row carries `source_url`, so each number can be checked.
- Context limits: the browser session writes the CSV in code blocks of at most ~250 rows, says `CONTINUE?`, and keeps a one-line progress note (`DONE UP TO: …`). If a session runs out, start a new one with the same file and tell it the last `DONE UP TO` line.
- Never guess. Unknown cells stay empty; anything uncertain goes in the `note` column.

## Where to put the results
Save each CSV under the file name given in its prompt and upload it to the project (or drop it in `data/reference/` in the repo). Chunked outputs (e.g. `index_changes_2005_2010.csv`) can be uploaded as they are: the pipeline will concatenate files with the same prefix.
