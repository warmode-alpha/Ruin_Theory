"""Verify candidate citations against OpenAlex (Crossref fallback for abstracts).

Rules (research-paper-orchestra skill, Step 3):
  * fuzzy title match ratio >= 0.70 (difflib SequenceMatcher on normalised titles),
    exact-year match preferred (score bonus), |year diff| <= 1 allowed;
  * published on or before the cutoff date;
  * a retrievable abstract (OpenAlex inverted index, else Crossref). Works that
    verify but have no abstract are kept only with flag `abstract=False` and
    reported, so the writer never describes a paper it cannot read;
  * dedupe by OpenAlex id.
Outputs: citation_map.json (key, title, authors, year, venue, doi, abstract, ...)
and references.bib. Unverified candidates go to unverified.csv and are not cited.
"""
from __future__ import annotations

import csv
import json
import re
import sys
import time
import unicodedata
from difflib import SequenceMatcher
from pathlib import Path

import requests

HERE = Path(__file__).parent
CUTOFF = "2026-11-29"
OA = "https://api.openalex.org/works"
CR = "https://api.crossref.org/works/"
UA = {"User-Agent": "ruin-theory-citation-check/0.1"}


def norm(t: str) -> str:
    t = unicodedata.normalize("NFKD", t or "").encode("ascii", "ignore").decode()
    return re.sub(r"[^a-z0-9 ]", "", t.lower()).strip()


def ratio(a, b):
    return SequenceMatcher(None, norm(a), norm(b)).ratio()


def get(url, params=None, tries=4):
    for i in range(tries):
        try:
            r = requests.get(url, params=params, headers=UA, timeout=30)
            if r.status_code == 200:
                return r.json()
            if r.status_code in (429, 500, 502, 503):
                time.sleep(2 * (i + 1))
                continue
            return None
        except requests.RequestException:
            time.sleep(2 * (i + 1))
    return None


def abstract_from_index(idx):
    if not idx:
        return ""
    pos = [(p, w) for w, ps in idx.items() for p in ps]
    return " ".join(w for _, w in sorted(pos))


def crossref_abstract(doi):
    if not doi:
        return ""
    js = get(CR + doi.replace("https://doi.org/", ""))
    a = (js or {}).get("message", {}).get("abstract", "")
    return re.sub(r"<[^>]+>", "", a or "").strip()


def search(title, year):
    sel = "id,doi,title,publication_year,publication_date,authorships,primary_location,biblio,abstract_inverted_index,cited_by_count,type"
    best = None
    for params in ({"filter": f"title.search:{norm(title)}", "per_page": 10, "select": sel},
                   {"search": title, "per_page": 10, "select": sel}):
        js = get(OA, params)
        for w in (js or {}).get("results", []):
            s = ratio(title, w.get("title") or "")
            y = w.get("publication_year") or 0
            if year and abs(y - int(year)) > 1:
                continue
            score = s + (0.05 if year and y == int(year) else 0) + min(w.get("cited_by_count", 0), 5000) / 1e6
            if best is None or score > best[0]:
                best = (score, s, w)
        if best and best[1] >= 0.9:
            break
        time.sleep(0.2)
    return best


def tex_escape(x):
    return re.sub(r"(?<!\\)([&%#_])", r"\\\1", str(x))


def bibtex(key, e):
    t = e["title"].rstrip("*").strip()
    if t.isupper():                      # OpenAlex sometimes stores titles in capitals
        small = {"a", "an", "and", "the", "of", "in", "on", "for", "to", "with", "under", "some"}
        ws = t.lower().split()
        t = " ".join(w.capitalize() if i == 0 or ws[i - 1].endswith(":") or w not in small else w
                     for i, w in enumerate(ws))
    e = {**e, "title": t}
    e = {k: (tex_escape(v) if k in ("title", "venue") and v else v) for k, v in e.items()}
    e["authors"] = [tex_escape(a) for a in e["authors"]]
    a = " and ".join(e["authors"]) or "Anonymous"
    f = {"title": "{{" + e["title"] + "}}", "author": a, "year": str(e["year"])}   # {{}} keeps case
    if e.get("venue"):
        f["journal"] = e["venue"]
    for k in ("volume", "number", "pages"):
        if e.get(k):
            f[k] = e[k]
    if e.get("doi"):
        f["doi"] = e["doi"].replace("https://doi.org/", "")
    kind = "article" if e.get("venue") else "misc"
    body = ",\n".join(f"  {k} = {{{v}}}" if k != "title" else f"  {k} = {v}" for k, v in f.items())
    return f"@{kind}{{{key},\n{body}\n}}\n"


def main(path=HERE / "candidates.csv"):
    rows = list(csv.DictReader(open(path)))
    cmap, bad, seen = {}, [], set()
    for r in rows:
        res = search(r["title"], r["year"])
        if not res or res[1] < 0.70:
            bad.append({**r, "reason": "no match >= 0.70" if res else "no result",
                        "best": res[2].get("title") if res else ""})
            print("UNVERIFIED", r["key_hint"], "|", res[2].get("title") if res else None, flush=True)
            continue
        _, s, w = res
        if w["id"] in seen:
            continue
        if (w.get("publication_date") or "9999") > CUTOFF:
            bad.append({**r, "reason": "after cutoff", "best": w["title"]})
            continue
        seen.add(w["id"])
        abst = abstract_from_index(w.get("abstract_inverted_index")) or crossref_abstract(w.get("doi"))
        b = w.get("biblio") or {}
        pages = "--".join(x for x in [b.get("first_page"), b.get("last_page")] if x)
        src = ((w.get("primary_location") or {}).get("source") or {})
        e = {"key": r["key_hint"], "title": w["title"], "year": w["publication_year"],
             "authors": [x["author"]["display_name"] for x in w.get("authorships", [])],
             "venue": src.get("display_name", ""), "volume": b.get("volume"), "number": b.get("issue"),
             "pages": pages, "doi": w.get("doi"), "openalex": w["id"], "match_ratio": round(s, 3),
             "abstract": abst, "has_abstract": bool(abst), "cited_by": w.get("cited_by_count"),
             "cluster": r["cluster"], "purpose": r["purpose"]}
        cmap[r["key_hint"]] = e
        print(f"OK {r['key_hint']:20s} r={s:.2f} abs={'Y' if abst else 'N'} | {w['title'][:70]}", flush=True)
        time.sleep(0.15)
    (HERE / "citation_map.json").write_text(json.dumps(cmap, indent=1, ensure_ascii=False))
    (HERE / "references.bib").write_text("".join(bibtex(k, e) for k, e in cmap.items()))
    with open(HERE / "unverified.csv", "w", newline="") as f:
        if bad:
            wtr = csv.DictWriter(f, fieldnames=list(bad[0].keys()))
            wtr.writeheader(); wtr.writerows(bad)
    print(f"\nverified {len(cmap)} / {len(rows)}; with abstract {sum(e['has_abstract'] for e in cmap.values())}")


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "candidates.csv")
