PROWESS DX EXPORT - Ruin_Theory survivorship-free sample
Export run: 2026-11-29 (Prowess batch id 132885, timestamp 20261129_200225)
Exported by the user in Prowess dx; packaged unmodified (no filtering, cleaning or row drops).
Format: Prowess dx pipe-delimited text (*_dat.txt) with field dictionary (*_map.txt). "NA" = missing.
Universe: Option A (all companies in the Prowess query), NOT the 300-firm fallback list.

STATUS: INCOMPLETE - FILE 2 (DAILY PRICES) IS NOT IN THIS EXPORT.

FILES
-----------------------------------------------------------------------------
File 1  Company master       132885_1_5_20261129_200225_dat.txt   (+ _map.txt)
        10,049 companies (one row each); 4,552 with an NSE symbol;
        3,949 with NSE listing overlapping 2005-08-01..2026-11-27.
File 2  Daily prices         MISSING - not exported.
File 3a Dividends            132885_1_125_20261129_200225_dat.txt (+ _map.txt)
        41,264 rows, 4,528 companies.
File 3b Nifty 50 TRI         nifty50_tri.csv  (source: NSE index download, not Prowess)
        5,287 trading days, 2005-08-01..2026-11-27. Columns: TotalReturnsIndex, NTR_Value.
Extra   Price adj. factors   132885_1_130_20261129_200225_dat.txt (+ _map.txt)
        7,045 rows, 2,800 companies (split/bonus/rights factors by exchange).
Extra   Mergers & acquis.    132885_1_220_20261129_200225_dat.txt (+ _map.txt)
        95,863 event rows, 5,143 companies (Acquisition of shares / Merger / Sale of asset).

FIELD MAPPING (requested -> Prowess indicator)
-----------------------------------------------------------------------------
Prowess company code     co_code (dividend_cocode / radjfact_cocode in other files)
Company name             company_name (+ short_name)
NSE symbol               nse_symbol
BSE scrip code           bse_scrip_code (+ bse_scrip_id, bse_listing_flag = BSE group)
ISIN                     isin_code_equity  (NA for 2,043 rows, mostly old BSE-only firms)
Listing date NSE / BSE   nse_listing_date, nse_first_traded_date / bse_listing_date, bse_first_traded_date
Delisting/suspension     nse_delist_date, nse_suspended_from_date, nse_suspended_to_date,
                         bse_delist_date, bse_suspended_from_date, bse_suspended_to_date
Delisting reason         NOT FOUND as a field. Substitutes: "[MERGED]" suffix in company_name
                         (694 firms) and the M&A event file (mr_info_full_name, event_name).
                         Compulsory/voluntary/liquidation is not distinguishable from this export.
Listing status           listed_on_bse_nse (Y=6,022, N=4,027)
Industry                 co_industry_gp_code, co_industry_name (Prowess industry);
                         nic_prod_code, nic_name (NIC)
Dividend per share       div_per_share, div_rate, div_type; ex-dates bse_exdiv_date, nse_exdiv_date
Adjustment factors       radj_exch, radjfact_date, radj_type (FV/XB/...), radj_factor
Closing price (unadj.)   MISSING
Adjusted close           MISSING (can be built from close x radj_factor once prices exist)
Shares traded / value    MISSING
Market cap               MISSING
Exchange flag            MISSING (prices)

COUNTS
-----------------------------------------------------------------------------
Companies (master):                 10,049
Price rows:                         0 (File 2 not exported)
Date range covered:                 prices none; Nifty TRI 2005-08-01..2026-11-27
Companies with NSE delisting date:  1,242 (639 within the window)
Companies with BSE delisting date:  4,004 (2,207 within the window)
Companies with NSE suspension date: 637
Fallback list check: 298 of 300 firms in survivorship_delisted_in_window.csv
  match an nse_symbol here (unmatched: CHEMPLAST, HEXAWARE - both later relisted).

TO COMPLETE
-----------------------------------------------------------------------------
Export daily prices for the same co_code set, 2005-08-01..2026-11-27, NSE and BSE:
closing price, adjusted closing price, no. of shares traded, value traded, market cap,
exchange. Split by company range if Prowess caps the batch size.
