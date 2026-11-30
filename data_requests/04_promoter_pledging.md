# Prompt: Promoter pledged shares, quarterly, 2009 – 2026 (1 session per year)

You are collecting data for an academic finance paper. Work in my browser and produce a CSV. Do not log in anywhere.

**Goal.** For each NSE-listed company and each quarter end from **2009-03-31 to 2026-09-30**: promoter holding (% of total shares) and promoter shares pledged/encumbered (% of promoter holding and % of total shares).

**Step 1 – look for a bulk download first (do this in the first session and report back before doing anything else).**
- NSE → Companies listed → Corporate filings → "Pledged data" (https://www.nseindia.com/companies-listing/corporate-filings-pledged-data): check whether it allows a date-range filter and a CSV download covering all companies. If yes, tell me the URL and the maximum date range per download, then download one quarter at a time.
- NSE → Corporate filings → "Shareholding pattern": check for a bulk quarterly download.
If a bulk route works, save one file per year: `promoter_pledge_<YYYY>.csv`.

**Step 2 – only if there is no bulk route.** Use the symbol chunk files in `pledging_symbol_chunks/` (I will upload one per session, ~200 symbols each). For each symbol, open its shareholding pattern history on NSE (or BSE, https://www.bseindia.com → company → Shareholding Pattern) and record the quarterly values. Save as `promoter_pledge_chunk_<NN>.csv`.

**Fields.** Exactly this header:
```
symbol,isin,quarter_end,promoter_holding_pct,promoter_pledged_pct_of_promoter,promoter_pledged_pct_of_total,source,source_url,note
```
- `quarter_end`: YYYY-MM-DD (31 Mar, 30 Jun, 30 Sep, 31 Dec).
- Percentages as numbers (e.g. 42.5), not text. If a filing reports only one of the two pledge percentages, fill that one and leave the other empty.
- `source`: `NSE_pledge`, `NSE_SHP`, `BSE_SHP`.

**Output rules.** Print the CSV in code blocks of at most 250 rows; after each block write `DONE UP TO: <symbol> <quarter_end>` and `CONTINUE?`. Skip symbols with no filings and list them at the end. Never guess.
