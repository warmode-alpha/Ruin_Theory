# Submission package

Target: **Pacific-Basin Finance Journal** (Elsevier). Why: its scope is Asia-Pacific capital markets, and it publishes empirical work on India. Journal of Risk is the closest fit by topic, but its author guidelines allow generative AI only for organising data, background research and editing, so it would need the editor's agreement first.

Rebuilt 26 December 2026 for the 25-page version of the paper (v12). The earlier 53-page version is `paper/latex/long_main.pdf`; do not submit it.

| File | Use |
|---|---|
| `manuscript_anonymised.pdf` | Main file for review: no author details, double-spaced, line numbers. Built by `paper/latex/manuscript_anon.tex` (`\def\ANON{1}` + `main.tex`). |
| `internet_appendix.pdf` | Internet Appendix (supplementary tables and figures, robustness, data details). Built by `paper/latex/internet_appendix.tex`; run `paper/latex/build.sh` to build all PDFs. Upload as supplementary material. |
| `title_page.pdf` / `.tex` | Separate title page with author, affiliation and the declarations (funding, competing interests, data availability, CRediT, generative AI). |
| `highlights.txt` | 5 highlights, each 85 characters or fewer (Elsevier format). |
| `cover_letter.pdf` / `.tex` | Cover letter to the editors. |
| `ssrn_working_paper.pdf` | Named working-paper version for SSRN (`paper/latex/main.pdf`). |
| `ssrn_abstract.txt` | Title, abstract, keywords, JEL codes and eJournal suggestions for the SSRN form. |

## Before you submit (only you can do these)
1. Fill in `[ADD EMAIL]` in `title_page.tex` and `cover_letter.tex`, then recompile (`pdflatex`).
2. Confirm the funding, competing-interest and "not under consideration elsewhere" statements, and add acknowledgements or delete them.
3. **Check the journal's current Guide for Authors on ScienceDirect.** It could not be fetched from this environment. The package follows Elsevier's usual requirements: separate title page, highlights, abstract of about 200 words, keywords, JEL codes and declarations. Check in particular:
   - the abstract word limit;
   - whether review is single- or double-anonymised;
   - the policy on generative AI.
4. **Generative AI.** This paper's code, analysis and much of its text were produced with Claude. Elsevier requires disclosure, and its policy may limit AI use beyond language editing. The declaration in `title_page.tex` describes the use honestly. Read the current policy, and make sure you have reviewed every result and every sentence yourself before submitting, because you are responsible for the content.
5. Run a Scopus or Web of Science search for the novelty claim ("to our knowledge, the first survivorship-free test of first-passage loss probabilities on individual stocks and small portfolios"). It rests on web searches so far.
6. Check the submission fee on the journal page (a third-party list gives US$220) and CMIE's licence terms for publishing derived tables.
7. Create the Zenodo release and replace the DOI placeholder in `main.tex` and `title_page.tex`.
8. Posting the SSRN version first is allowed under Elsevier's preprint policy. If you post it, mention it in the cover letter.
