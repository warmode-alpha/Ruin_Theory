# Indian market reference data (official sources only)

Built 2026-12-01 for the "Research Paper - Ruin Theory" project. All files are UTF-8 CSV with ISO dates (YYYY-MM-DD).
Every row carries a `source_url`. Cells that could not be read from an official source are left empty and the
reason is in `note`.

| File | Rows | Coverage |
|---|---|---|
| india_tbill_91d.csv | 337 | RBI 91-day T-bill auctions, 2005-08-03 to 2011-12-28 |
| index_changes_2005_2010.csv | 368 | NIFTY 50 / NIFTY 500 adds and removes |
| index_changes_2011_2015.csv | 388 | " |
| index_changes_2016_2020.csv | 781 | " |
| index_changes_2021_2026.csv | 723 | " (to 2026-11-30) |
| index_constituents_nifty50_20261201.csv | 50 | current NIFTY 50 list |
| index_constituents_nifty500_20261201.csv | 501 | current NIFTY 500 list (official file has 501 lines) |
| nse_surveillance_2013_2017.csv … _2024_2026.csv | see below | NSE ASM (LT/ST), GSM, trade-for-trade moves |
| promoter_pledge_snapshot_20261201.csv | 1,559 | latest pledge record per company only (see Task 4) |

## Task 1 – RBI 91-day T-bill cut-offs (`india_tbill_91d.csv`)
* Primary source: one RBI auction-result press release per auction (rbi.org.in `BS_PressReleaseDisplay.aspx?prid=…`).
  Auction date, notified amount (₹ crore), cut-off price and cut-off yield are read from the release.
* 44 releases do not state the yield. For those, the "implicit yield at cut-off price" is taken from the RBI Handbook of
  Statistics table, but only when the Handbook row has the same cut-off price. The note names the Handbook edition.
* 2005-08-24 has no yield: the release omits it and no Handbook row matches its price (98.73). The cell is left empty.
* About 26 notes flag Handbook prices that differ from the release (e.g. the 2011 Handbook edition is 0.01 off for
  Oct 2010–Jun 2011). The release value is used.
* 2010-01-06: the release body says "2009" (an RBI typo). The release date is used, and the note says so.
* Bulk alternative: RBI Handbook XLS, one per edition, e.g.
  https://rbidocs.rbi.org.in/rdocs/Publications/DOCs/215T_HBS120911.xls. Columns: date of auction, date of issue,
  notified amount, bids received (number; competitive; non-competitive), bids accepted, devolvement, total issue,
  cut-off price, implicit yield at cut-off, amount outstanding. Each edition covers only about 1 year and has date typos,
  which is why the press releases were used as the primary source.

## Task 2 – NIFTY 50 / NIFTY 500 changes (`index_changes_*.csv`)
* Source: every niftyindices.com press release from 2005 to 2026 (`/Press_Release/ind_prsDDMMYYYY.pdf`), 444 PDFs read.
* `index_name` uses today's names. The name printed in the release (S&P CNX Nifty, CNX Nifty, S&P CNX 500, CNX 500)
  is given in `note`.
* `announcement_date` is the release date. If a later release re-announced or revised the same change, the row keeps
  the first announcement date and the later release's effective date and URL. The note gives the earlier URL and date
  (e.g. 2006-06 and 2009-10 effective-date revisions, and the 2020-03 Yes Bank removal brought forward).
* Releases before about 2010 do not print symbols, so `symbol` is empty there.
* ISINs are never printed in the releases. ISIN is filled only when the symbol is in NSE's current EQUITY_L.csv or
  NIFTY 500 list *and* the first characters of the company name match. Otherwise it is empty.
* Corporate-action releases (demerger "dummy" inclusions at zero price, and later exclusions of the spun-off entity)
  are included, with the reason in `reason`.
* `reason` = "periodic review" when the release says so. Otherwise it gives the release title.
* Constituent files: the official current lists from https://www.niftyindices.com/IndexConstituent/ind_nifty50list.csv and
  ind_nifty500list.csv (bulk route; columns: Company Name, Industry, Symbol, Series, ISIN Code). Only the current list
  is published. No historical full lists were found.

## Task 3 – NSE surveillance actions (`nse_surveillance_*.csv`)
* **No bulk history exists.** NSE publishes only the *current* ASM/GSM lists (nseindia.com/reports/asm, /reports/gsm).
  The history was rebuilt circular by circular. The circular list comes from NSE's official API
  `https://www.nseindia.com/api/circulars?fromDate=DD-MM-YYYY&toDate=DD-MM-YYYY`, which returns JSON with fields cirDate,
  circDisplayNo, circDepartment, sub, circFilelink and others. All 61,169 circulars from Jan 2013 to Nov 2026 were listed.
  7,203 had subjects about ASM, short-term ASM, GSM, trade-for-trade or price bands, and their attachments
  (zip/xlsx/xls/pdf) were downloaded and read. 5 attachments returned 404.
* Rows: 2013–17: 4,064 · 2018–20: 13,353 · 2021–23: 15,943 · 2024–26: 15,377 (48,737 in total), sorted by circular
  date and then circular number. Each row is one security in one entry or exit list of one circular.
* `measure`
  * ASM_LT: ASM from Mar 2018, called "Long-Term ASM" from 2019.
  * ASM_ST: short-term ASM.
  * GSM.
  * T2T: moves between the rolling segment (EQ/SM) and trade-for-trade (BE/ST).
  * Not included: ASM for IBC/ICA companies, ESM, and price-band-only changes. An ESM-driven EQ→BE move that NSE
    listed as a trade-for-trade shift *is* included as T2T.
* `event`
  * ENTRY: the security is shortlisted into, or moved to a (higher or lower) stage of, the measure. For T2T, it moved
    to trade-for-trade.
  * EXIT: the security is moved out of the measure, or back to the rolling segment.
  * Not included as events: "consolidated", "retained" and "continuing" status lists.
* `stage` comes from the annexure heading or its stage column. For GSM stage moves whose heading lost the stage
  numeral, it comes from the circular subject, with a note. Format is "Stage 1" to "Stage 6". It is blank for T2T and
  for ASM lists that state no stage.
* `effective_date` is the "w.e.f." date in the annexure heading, else the first w.e.f. date in the circular text that
  falls 0–60 days after the circular date. 36 rows have none.
* `isin` is as printed in the annexure when present. Otherwise it is matched by symbol and name to NSE's EQUITY_L.csv
  (noted), or left blank.
* About 980 GSM/ASM circulars from 2019–2024 are image-only PDFs. They were OCR'd with the built-in Windows OCR engine.
  * A row was kept only when the OCR'd ISIN passed the ISIN check digit (84 ISIN-like tokens were rejected).
  * Where OCR could not pair symbol and name with the ISIN, they were filled from EQUITY_L.csv by exact ISIN (noted).
  * 430 rows still have no symbol, because their ISIN is no longer in NSE's current list.
* `nse_surveillance_circulars_without_rows.csv` lists the 1,136 downloaded circulars that produced no rows, so gaps can
  be checked. Most are price-band circulars with no trade-for-trade list, framework or criteria updates, notices
  about a single company being re-listed, and NIL lists.

## Task 4 – Promoter pledging
* No bulk historical route exists. NSE's pledged-data API (`/api/corporate-pledgedata?index=equities`) returns only the
  **latest** record per company. Its date filters select by filing broadcast date, and earlier windows return nothing.
* Quarterly history exists only inside each company's shareholding-pattern XBRL filing (one file per company per
  quarter, from about 2016), with no bulk download. Following the instruction, the history task was stopped here.
* `promoter_pledge_snapshot_20261201.csv` saves the latest snapshot the API does give (1,559 companies; most for quarter
  ending 2026-09-30). It is not a time series.
  * Columns map as: percPromoterHolding → promoter_holding_pct, percPromoterShares → pledged % of promoter holding,
    percTotShares → pledged % of total shares.
  * The source has no symbol. Symbol and ISIN are filled only on an exact company-name match with NSE EQUITY_L.csv
    (1,472 of 1,559).
