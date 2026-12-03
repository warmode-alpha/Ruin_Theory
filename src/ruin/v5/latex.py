"""Post-processing of generated LaTeX tables: cap the width at the text width, set the font size, and replace
the column header with a two-level header where the plain one is too wide."""
from __future__ import annotations

from ..config import PROJECT_ROOT, load_config


def fit(name: str, size: str | None = None, header: str | None = None) -> None:
    cfg = load_config()
    p = PROJECT_ROOT / cfg.outputs["tables_dir"] / "paper" / f"{name}.tex"
    t = p.read_text()
    lines = t.split("\n")
    if size:
        for i, ln in enumerate(lines[:4]):
            if ln in (r"\small", r"\footnotesize", r"\scriptsize"):
                lines[i] = size
    if header:
        i = lines.index(r"\toprule")
        lines[i + 1] = header
    t = "\n".join(lines)
    # threeparttable must hold the tabular directly, so the box goes around the whole threeparttable
    t = t.replace(r"\begin{adjustbox}{max width=\textwidth}" + "\n", "").replace("\n" + r"\end{adjustbox}", "")
    t = t.replace(r"\begin{threeparttable}", r"\begin{adjustbox}{max width=\textwidth}" + "\n" + r"\begin{threeparttable}", 1)
    t = t.replace(r"\end{threeparttable}", r"\end{threeparttable}" + "\n" + r"\end{adjustbox}", 1)
    p.write_text(t)
