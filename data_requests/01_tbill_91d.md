# Prompt: RBI 91-day Treasury Bill yields, Aug 2005 – Dec 2011 (one session)

You are collecting data for an academic finance paper. Work in my browser and produce a CSV. Do not log in anywhere and do not download anything other than the CSV/Excel files named below.

**Goal.** The weekly 91-day Government of India Treasury Bill auction cut-off yield for every auction from **2005-08-01 to 2011-12-31** (about 330 auctions).

**Sources, in order of preference**
1. RBI Database on Indian Economy (https://dbie.rbi.org.in) → Financial Sector / Financial Markets → Government Securities Market → "91-Day Treasury Bills – Auctions" (or "Weekly Auctions of Treasury Bills"). Use the date filter and the Excel/CSV export if offered. If a CAPTCHA appears, stop and ask me to solve it.
2. RBI Handbook of Statistics on the Indian Economy (https://www.rbi.org.in → Publications → Handbook of Statistics) → table "Auctions of 91-Day Government of India Treasury Bills" (Excel download).
3. RBI Weekly Statistical Supplement archive → table "Auctions of Treasury Bills".

**Fields.** Save as `india_tbill_91d.csv` with exactly this header:
```
auction_date,cutoff_yield_pct,cutoff_price,notified_amount_cr,source,source_url,note
```
- `auction_date`: date of the auction (not issue date), YYYY-MM-DD.
- `cutoff_yield_pct`: implicit yield at cut-off price, in percent per year (e.g. 7.25). If only the price is shown, fill `cutoff_price` and leave the yield empty.
- `source`: `DBIE`, `Handbook` or `WSS`.

**Output rules.** Print the CSV in code blocks of at most 250 rows. After each block write `DONE UP TO: <last auction_date>` and `CONTINUE?`. At the end, report the row count and any weeks with no auction. Do not invent values.
