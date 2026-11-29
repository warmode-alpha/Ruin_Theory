# CMIE Prowess export spec (survivorship-free sample)

Window: **2005-08-01 to 2026-11-27**, daily, NSE (fallback BSE where NSE missing).

## File 1 — Company master (one row per company)
| Field | Prowess name (approx.) |
|---|---|
| Prowess company code | Company code |
| Company name | Company name |
| NSE symbol | NSE symbol |
| BSE scrip code | BSE scrip code |
| ISIN | ISIN code |
| Listing date (NSE/BSE) | Date of listing |
| Delisting date | Date of delisting / suspension |
| Delisting reason | Listing status / reason (compulsory, liquidation, voluntary, merger) |
| Industry | NIC / Prowess industry group |

## File 2 — Daily prices (one row per company-day)
| Field | Prowess name (approx.) |
|---|---|
| Company code | Company code |
| Date | Date |
| Close price | Closing price (unadjusted) |
| **Adjusted close** | Adjusted closing price (splits, bonus, rights) |
| Shares traded | No. of shares traded |
| Traded value (₹) | Value of shares traded |
| Market cap (₹) | Market capitalisation |
| Exchange | NSE/BSE flag |

Optional: total-return index or dividend per share (for the Nifty reinvestment caveat).

## Universe — pick one
- **A (recommended): all NSE-listed equities**, including delisted/suspended. Our existing
  point-in-time CPI liquidity filter then defines eligibility at each start date.
- **B: the 300 delisted firms only** (`survivorship_delisted_in_window.csv`), merged into the
  current Nifty 500 sample. Smaller export, but still misses firms that shrank out of the
  index without delisting.

## Format
CSV or Prowess dx text, any number of batch files. Zip them; put in `data/raw/prowess/`.
