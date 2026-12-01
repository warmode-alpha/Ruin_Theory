# Browser-collected public datasets

Put the CSVs produced by the prompts in `data_requests/` here, under the file names those prompts give
(`india_tbill_91d.csv`, `index_changes_*.csv`, `index_constituents_*.csv`, `nse_surveillance_*.csv`,
`promoter_pledge_*.csv`). Chunked files with the same prefix are concatenated automatically.

These are public RBI/NSE/BSE data, so they may be committed (unlike Prowess).

Check them with `python -m ruin.data.external`: it prints rows per dataset and every validation issue
(header, dates, enumerations, missing sources, duplicates). Loaders and point-in-time helpers are in
`src/ruin/data/external.py`. Once present, the T-bill series replaces the constant pre-2011 cash proxy
in the exit-rule study automatically.
