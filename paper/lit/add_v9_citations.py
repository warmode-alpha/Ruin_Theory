"""v9 citations, verified 2026-12-08 against OpenAlex through the web fetch tool (the cloud proxy blocks
api.openalex.org for scripts). Title match exact, year exact. `abstract=False` marks works OpenAlex holds
without an abstract: cited only for what the title states. Volume/pages deliberately omitted (not verified)."""
import json
from pathlib import Path

HERE = Path(__file__).parent
NEW = [
    ("bekaert1997", "Emerging equity market volatility", ["Geert Bekaert", "Campbell R. Harvey"], 1997,
     "Journal of Financial Economics", "10.1016/s0304-405x(96)00889-6", "W3123289511", False),
    ("harvey1995", "Predictable Risk and Returns in Emerging Markets", ["Campbell R. Harvey"], 1995,
     "Review of Financial Studies", "10.1093/rfs/8.3.773", "W3022360661", True),
    ("morck2000", "The information content of stock markets: why do emerging markets have synchronous stock price movements?",
     ["Randall Morck", "Bernard Yeung", "Wayne Yu"], 2000, "Journal of Financial Economics",
     "10.1016/s0304-405x(00)00071-4", "W3122075419", False),
    ("jorion1999", "Global Stock Markets in the Twentieth Century", ["Philippe Jorion", "William N. Goetzmann"], 1999,
     "Journal of Finance", "10.1111/0022-1082.00133", "W2087934366", True),
    ("fama1988", "Permanent and Temporary Components of Stock Prices", ["Eugene F. Fama", "Kenneth R. French"], 1988,
     "Journal of Political Economy", "10.1086/261535", "W2038621549", True),
    ("hou2005", "Market Frictions, Price Delay, and the Cross-Section of Expected Returns",
     ["Kewei Hou", "Tobias J. Moskowitz"], 2005, "Review of Financial Studies", "10.1093/rfs/hhi023", "W3123842350", True),
    ("griffin2010", "Do Market Efficiency Measures Yield Correct Inferences? A Comparison of Developed and Emerging Markets",
     ["John M. Griffin", "Patrick J. Kelly", "Federico Nardari"], 2010, "Review of Financial Studies",
     "10.1093/rfs/hhq044", "W2048059991", True),
    ("bekaert2007", "Liquidity and Expected Returns: Lessons from Emerging Markets",
     ["Geert Bekaert", "Campbell R. Harvey", "Christian Lundblad"], 2007, "Review of Financial Studies",
     "10.1093/rfs/hhm030", "W3121238223", True),
    ("ince2006", "Individual Equity Return Data from Thomson Datastream: Handle with Care!",
     ["Ozgur S. Ince", "R. Burt Porter"], 2006, "Journal of Financial Research",
     "10.1111/j.1475-6803.2006.00189.x", "W3125720591", True),
    ("kaminsky2008", "Short-Run Pain, Long-Run Gain: Financial Liberalization and Stock Market Cycles",
     ["Graciela Kaminsky", "Sergio Schmukler"], 2008, "Review of Finance", "10.1093/rof/rfn002", "W1965024216", True),
    ("rouwenhorst1999", "Local Return Factors and Turnover in Emerging Stock Markets", ["K. Geert Rouwenhorst"], 1999,
     "Journal of Finance", "10.1111/0022-1082.00151", "W3121295248", True),
    ("kunsch1989", "The Jackknife and the Bootstrap for General Stationary Observations", ["Hans R. K{\\\"u}nsch"], 1989,
     "Annals of Statistics", "10.1214/aos/1176347265", "W2047694274", True),
]


def main():
    cm = json.load(open(HERE / "citation_map.json"))
    bib = (HERE / "references.bib").read_text()
    for k, t, a, y, v, doi, oa, ab in NEW:
        cm[k] = {"key": k, "title": t, "year": y, "authors": a, "venue": v, "doi": "https://doi.org/" + doi,
                 "openalex": "https://openalex.org/" + oa, "match_ratio": 1.0, "abstract": ab, "added": "v9"}
        if "@article{" + k + "," not in bib:
            bib += ("@article{%s,\n  title = {{%s}},\n  author = {%s},\n  year = {%d},\n  journal = {%s},\n"
                    "  doi = {%s}\n}\n") % (k, t, " and ".join(a), y, v, doi)
    json.dump(cm, open(HERE / "citation_map.json", "w"), indent=1, ensure_ascii=False)
    (HERE / "references.bib").write_text(bib)


if __name__ == "__main__":
    main()
