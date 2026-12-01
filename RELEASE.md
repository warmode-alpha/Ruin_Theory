# Releasing the code with a DOI (Zenodo)

The repository is prepared for a Zenodo software release: `CITATION.cff` and `.zenodo.json` carry the metadata. Only the author can do the steps below.

1. **Choose a licence** and add a `LICENSE` file. MIT or BSD-3 suits code. Then add `"license": "<id>"` to `.zenodo.json` and `license: <id>` to `CITATION.cff`.
2. **Check what is public.** `data/raw/` and `data/processed/` (CMIE Prowess, licensed) are git-ignored and must stay out of the repository. `outputs/tables/` holds aggregate statistics derived from Prowess. Check that the Prowess licence allows publishing derived aggregates. Look especially at the per-stock file `outputs/tables/empirical_pruin_by_stock.csv`, and remove it if in doubt.
3. **Make the repository public** on GitHub, or mirror it to a public repository. Zenodo archives only public repositories.
4. At https://zenodo.org, sign in with GitHub, open *GitHub* in the account menu, and switch the repository on.
5. Create a GitHub release with tag `v4.4.0` from the branch that holds the submitted version. Zenodo then archives it and mints a DOI.
6. Put the DOI in `CITATION.cff` (`doi:`), in the data-availability footnote of `paper/latex/main.tex` (search for `DOI`) and in the title-page declarations (`paper/submission/title_page.tex`). Then rebuild with `paper/latex/build.sh`.
