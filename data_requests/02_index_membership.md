# Prompt: Nifty 50 and Nifty 500 constituent changes, 2005 – 2026 (4 sessions)

You are collecting data for an academic finance paper. Work in my browser and produce a CSV. Do not log in anywhere.

**Run ONE chunk per session.** Tell me which chunk you are doing:
- Chunk A: effective dates 2005-01-01 to 2010-12-31 → `index_changes_2005_2010.csv`
- Chunk B: 2011-01-01 to 2015-12-31 → `index_changes_2011_2015.csv`
- Chunk C: 2016-01-01 to 2020-12-31 → `index_changes_2016_2020.csv`
- Chunk D: 2021-01-01 to 2026-11-30 → `index_changes_2021_2026.csv`

**Goal.** Every stock added to or removed from **NIFTY 50** and **NIFTY 500** (also record NIFTY NEXT 50 / CNX NIFTY JUNIOR, NIFTY 100, NIFTY MIDCAP 150, NIFTY SMALLCAP 250 if they appear in the same announcement), with the effective date.

**Sources, in order of preference**
1. NSE Indices press releases: https://www.niftyindices.com → Resources → Press Releases (or "Index Changes / Replacement of scrips"). These include the semi-annual reviews (usually announced in Feb/Aug, effective end of March/September) and ad-hoc replacements (mergers, delistings, suspensions). The PDFs list "Exclusion" and "Inclusion" tables per index.
2. NSE circulars archive (https://www.nseindia.com → Resources → Exchange Communication → Circulars, department "NSE Indices" / "Index services") for older years (the index was called "S&P CNX Nifty" / "CNX 500" before 2015).
3. Only if 1–2 fail for a date: archived copies on web.archive.org of the same NSE pages.

**Fields.** Exactly this header:
```
index_name,effective_date,announcement_date,action,symbol,company_name,isin,reason,source_url,note
```
- `index_name`: e.g. `NIFTY 50`, `NIFTY 500` (use today's names; put the old name, e.g. `S&P CNX Nifty`, in `note`).
- `action`: `ADD` or `REMOVE`.
- `symbol`: NSE symbol as printed; `isin` if printed.
- `reason`: `semiannual_review`, `merger`, `delisting`, `suspension`, `other`.

**Also, once per chunk if available:** if a full constituent list (not only changes) is published as of a date in your range, save it separately as `index_constituents_<index>_<YYYYMMDD>.csv` with header `index_name,as_of_date,symbol,company_name,isin,source_url`.

**Output rules.** Work announcement by announcement in date order. Print the CSV in code blocks of at most 250 rows; after each block write `DONE UP TO: <last effective_date> <last source_url>` and `CONTINUE?`. Finish with a list of announcements you could not open. Never guess symbols or dates.
