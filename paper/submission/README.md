# Submission package

Target: **Pacific-Basin Finance Journal** (Elsevier). Why: its scope is Asia-Pacific capital markets, and it takes long empirical papers. The Financial Analysts Journal wants short practitioner pieces, so this paper would need cutting to about half its length for it. Journal of Risk and Journal of Risk Model Validation are alternatives that fit the risk-modeller framing.

| File | Use |
|---|---|
| `manuscript_anonymised.pdf` | Main file for review: no author details, double-spaced, line numbers. Built by `paper/latex/manuscript_anon.tex` (`\def\ANON{1}` + `main.tex`). |
| `internet_appendix.pdf` | Internet Appendix (surveillance, exit rules, robustness, data details, supplementary tables). Built by `paper/latex/internet_appendix.tex`; run `paper/latex/build.sh` to build all three PDFs. Upload as supplementary material. |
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
5. Posting the SSRN version first is allowed under Elsevier's preprint policy. If you post it, mention it in the cover letter.
