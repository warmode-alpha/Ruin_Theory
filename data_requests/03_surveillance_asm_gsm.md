# Prompt: NSE surveillance flags (ASM, GSM, trade-for-trade), 2013 – 2026 (4 sessions)

You are collecting data for an academic finance paper. Work in my browser and produce a CSV. Do not log in anywhere.

**Run ONE chunk per session:**
- Chunk A: 2013-01-01 to 2017-12-31 → `nse_surveillance_2013_2017.csv` (mainly trade-for-trade / BE-series moves and GSM, which started Feb 2017)
- Chunk B: 2018-01-01 to 2020-12-31 → `nse_surveillance_2018_2020.csv` (ASM started March 2018)
- Chunk C: 2021-01-01 to 2023-12-31 → `nse_surveillance_2021_2023.csv`
- Chunk D: 2024-01-01 to 2026-11-30 → `nse_surveillance_2024_2026.csv`

**Goal.** For every stock: when it was placed in, moved between stages of, and removed from **Additional Surveillance Measure (ASM, long-term and short-term, with stage)**, **Graded Surveillance Measure (GSM, with stage 0–VI)**, and the **trade-for-trade segment (series BE/BZ)**.

**Sources, in order of preference**
1. NSE → Regulations / Surveillance → "Additional Surveillance Measure (ASM)" and "Graded Surveillance Measure (GSM)" pages: use any "Archives" or "Historical" download (CSV/XLSX) by date.
2. NSE circulars archive (https://www.nseindia.com → Resources → Exchange Communication → Circulars), department "Surveillance": circulars titled "Additional Surveillance Measure", "Graded Surveillance Measure", "Review of Surveillance Measures", "Transfer of securities to trade-for-trade segment". Each circular has an annexure listing symbols with effective dates.
3. For trade-for-trade only: circulars titled "Change in series of securities" / "Transfer of scrips to Trade for Trade segment".

**Fields.** Exactly this header:
```
symbol,company_name,isin,measure,stage,event,effective_date,circular_no,circular_date,source_url,note
```
- `measure`: `ASM_LT`, `ASM_ST`, `GSM`, `T2T`.
- `stage`: e.g. `I`, `II`, `IV`, `0`; empty if none.
- `event`: `IN`, `OUT`, `STAGE_CHANGE`.

**Output rules.** Go circular by circular (or file by file) in date order. Print the CSV in code blocks of at most 250 rows; after each block write `DONE UP TO: <circular_date> <circular_no>` and `CONTINUE?`. If a bulk historical file exists, give me its URL first and summarise its columns instead of retyping it. Never guess.
