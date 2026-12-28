"""Build the Emerald (JEAS) submission files from main.tex.

Outputs in submission/:
  manuscript_anonymous.docx  anonymised manuscript; tables and figures replaced by
                             "[Table I about here]" / "[Figure 1 about here]" markers,
                             figure captions listed at the end
  tables.docx                all tables, numbered in Roman numerals, one per page
  figure1.tif, figure2.tif   figures at 300 dpi (plus the original PDFs)
  title_page.docx            title, author details and declarations (not anonymised)
Run from paper_jeas/: python make_submission.py   (needs pandoc and pdftoppm)
"""
from __future__ import annotations

import re
import shutil
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE / "submission"
OUT.mkdir(exist_ok=True)
ROMAN = ["I", "II", "III", "IV", "V", "VI", "VII", "VIII"]

src = (HERE / "main.tex").read_text(encoding="utf-8")
preamble, body = src.split(r"\begin{document}", 1)
body = body.split(r"\end{document}", 1)[0]
title = " ".join(re.search(r"\\title\{(.*?)\}\s*\\ifanonymous", src, re.S).group(1).split())

# Preamble without the author switch; the title is kept, the author left empty.
start = preamble.index(r"\newif\ifanonymous")
end = preamble.index(r"\date{}")
clean_preamble = preamble[:start] + "\\title{" + title + "}\n\\author{}\n" + preamble[end:]


def strip_custom_properties(docx: Path) -> None:
    """Remove docProps/custom.xml entries (pandoc stores metadata such as the local
    bibliography path there, which can identify the author)."""
    import zipfile
    tmp = docx.with_suffix(".tmp.docx")
    with zipfile.ZipFile(docx) as zin, zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as zout:
        for item in zin.infolist():
            data = zin.read(item.filename)
            if item.filename == "docProps/custom.xml":
                data = re.sub(rb"<property .*?</property>", b"", data, flags=re.S)
            zout.writestr(item, data)
    tmp.replace(docx)


def pandoc(tex: str, out: Path, citeproc: bool = True) -> None:
    tmp = OUT / f"_{out.stem}.tex"
    tmp.write_text(tex, encoding="utf-8")
    cmd = ["pandoc", str(tmp), "-o", str(out)]
    if citeproc:
        cmd += ["--citeproc", "--bibliography", str(HERE / "references.bib")]
    r = subprocess.run(cmd, cwd=HERE, capture_output=True, text=True)
    if r.returncode != 0:
        raise SystemExit(f"pandoc failed for {out.name}:\n{r.stderr}")
    if r.stderr.strip():
        print(f"pandoc messages for {out.name}:\n{r.stderr}")
    tmp.unlink()
    strip_custom_properties(out)


def refs_to_text(tex: str, labels: list[str], figs: list[str]) -> str:
    tex = tex.replace(r"Equation~\eqref{eq:coverage}", "Equation (2)")
    tex = tex.replace(r"Equation~\eqref{eq:exposure}", "Equation (1)")
    for i, lab in enumerate(labels):
        tex = tex.replace(r"Table~\ref{" + lab + "}", f"Table {ROMAN[i]}")
    for i, lab in enumerate(figs, start=1):
        tex = tex.replace(r"Figure~\ref{" + lab + "}", f"Figure {i}")
    sections = {"sec:intro": "1", "sec:lit": "2", "sec:data": "3", "sec:method": "4",
                "sec:results": "5", "sec:discussion": "6", "sec:conclusion": "7"}
    for lab, num in sections.items():
        tex = tex.replace(r"Section~\ref{" + lab + "}", f"Section {num}")
    return tex


tables = re.findall(r"\\begin\{table\}.*?\\end\{table\}", body, re.S)
labels = [re.search(r"\\label\{([^}]+)\}", t).group(1) for t in tables]
figures = re.findall(r"\\begin\{figure\}.*?\\end\{figure\}", body, re.S)
fig_labels = [re.search(r"\\label\{([^}]+)\}", f).group(1) for f in figures]

# ---- tables -------------------------------------------------------------------------------
table_docs = []
for i, t in enumerate(tables):
    t = re.sub(r"\\caption\{", r"\\caption{Table " + ROMAN[i] + ". ", t, count=1)
    t = t.replace(r"\begin{minipage}{0.95\textwidth}", "").replace(r"\end{minipage}", "")
    t = re.sub(r"\\cmidrule\([^)]*\)\{[^}]*\}", "", t)
    table_docs.append(refs_to_text(t, labels, fig_labels))
pandoc(clean_preamble + "\\begin{document}\n" + "\n\\newpage\n".join(table_docs) + "\n\\end{document}\n",
       OUT / "tables.docx", citeproc=False)

# ---- figures ------------------------------------------------------------------------------
captions = []
for i, f in enumerate(figures, start=1):
    name = re.search(r"\\includegraphics\[[^\]]*\]\{([^}]+)\}", f).group(1)
    pdf = HERE / "figures" / name
    shutil.copy(pdf, OUT / f"figure{i}.pdf")
    subprocess.run(["pdftoppm", "-r", "300", "-tiff", "-tiffcompression", "lzw", "-singlefile",
                    str(pdf), str(OUT / f"figure{i}")], check=True)
    cap = re.search(r"\\caption\{(.*)\}\s*\\label", f, re.S).group(1)
    captions.append(f"Figure {i}. " + " ".join(cap.split()))

# ---- anonymised manuscript ----------------------------------------------------------------
manuscript = body
for i, t in enumerate(tables):
    manuscript = manuscript.replace(t, f"\n\n[Table {ROMAN[i]} about here]\n\n")
for i, f in enumerate(figures, start=1):
    manuscript = manuscript.replace(f, f"\n\n[Figure {i} about here]\n\n")
manuscript = refs_to_text(manuscript, labels, fig_labels)
manuscript = re.sub(r"\\section\*\{Declarations\}.*?(?=\\bibliographystyle)", "", manuscript, flags=re.S)
manuscript = manuscript.replace(r"\bibliographystyle{agsm}", "")
manuscript = manuscript.replace(r"\bibliography{references}",
                                "\\section*{References}\n\n\\section*{Figure captions}\n"
                                + "\n\n".join(captions) + "\n")
pandoc(clean_preamble + "\\begin{document}\n" + manuscript + "\n\\end{document}\n",
       OUT / "manuscript_anonymous.docx")

# ---- title page ---------------------------------------------------------------------------
decl = re.search(r"\\section\*\{Declarations\}(.*?)\\bibliographystyle", body, re.S).group(1)
decl = decl.replace(r"Section~\ref{sec:data}", "Section 3 of the manuscript")
title_tex = (clean_preamble + "\\begin{document}\n\\maketitle\n"
             "Quang-Vinh Dang\\\\\nBritish University Vietnam, Hung Yen, Vietnam\\\\\n"
             "Email: vinh.dq4@buv.edu.vn\\\\\nORCID: 0000-0002-3877-8024\n\n"
             "\\paragraph{Corresponding author.} Quang-Vinh Dang (vinh.dq4@buv.edu.vn).\n"
             + decl + "\n\\end{document}\n")
pandoc(title_tex, OUT / "title_page.docx", citeproc=False)

print("written:", sorted(p.name for p in OUT.iterdir()))
