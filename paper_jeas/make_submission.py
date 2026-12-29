"""Build the Emerald (JEAS) submission files from main.tex.

Outputs in submission/:
  manuscript_anonymous.docx  anonymised manuscript; tables and figures replaced by
                             "[Table I about here]" / "[Figure 1 about here]" markers,
                             figure captions listed at the end
  tables.docx                all tables, numbered in Roman numerals, one per page
  figure1.tif, ...           figures at 300 dpi (plus the original PDFs)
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
body = re.sub(r"\\input\{(tables/[^}]+)\}", lambda m: (HERE / f"{m.group(1)}.tex").read_text(encoding="utf-8"), body)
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
    cmd = ["pandoc", str(tmp), "-o", str(out)] + (["--number-sections"] if citeproc else [])
    if citeproc:
        cmd += ["--citeproc", "--bibliography", str(HERE / "references.bib"),
                "--csl", str(HERE / "emerald-harvard.csl")]
    r = subprocess.run(cmd, cwd=HERE, capture_output=True, text=True)
    if r.returncode != 0:
        raise SystemExit(f"pandoc failed for {out.name}:\n{r.stderr}")
    if r.stderr.strip():
        print(f"pandoc messages for {out.name}:\n{r.stderr}")
    tmp.unlink()
    strip_custom_properties(out)


GREEK = {r"\epsilon": "ε", r"\alpha": "α", r"\tau": "τ", r"\delta": "δ", r"\Delta": "Δ", r"\pi": "π", r"\geq": "≥", r"\leq": "≤",
         r"\le": "≤", r"\times": "×", r"\in": "∈", r"\ln": "ln", r"\max": "max", r"\min": "min", r"\circ": "°",
         r"\lfloor": "⌊", r"\rfloor": "⌋", r"\{": "{", r"\}": "}", r"\%": "%"}


def simple_math(tex: str) -> str:
    """Turn short inline formulas into ordinary text (italic letters, sub/superscripts) so that they
    survive any Word converter. Displayed equations and formulas with sums stay as Word equations."""
    def conv(m):
        t = m.group(1)
        if any(x in t for x in (r"\sum", r"\frac", r"\tfrac")):
            return m.group(0)
        t = t.replace(r"^{\circ}", "°").replace(r"\bar s", "s\u0304").replace(r"\bar y", "y\u0304").replace("^*", "*")
        t = re.sub(r"\\text\{([^}]*)\}", r"@\1@", t)
        for k in sorted(GREEK, key=len, reverse=True):
            t = t.replace(k, GREEK[k] if GREEK[k] not in "{}" else {"{": "\x01", "}": "\x02"}[GREEK[k]])
        if "\\" in t:
            return m.group(0)
        t = t.replace("-", "\u2212")
        out, i = "", 0
        while i < len(t):
            c = t[i]
            if c in "_^":
                j = t.index("}", i) + 1 if t[i + 1] == "{" else i + 2
                arg = t[i + 1:j].strip("{}")
                out += (r"\textsubscript{" if c == "_" else r"\textsuperscript{") + r"\emph{" + arg + "}}"
                i = j; continue
            if c == "@":
                j = t.index("@", i + 1); out += t[i + 1:j]; i = j + 1; continue
            if c.isalpha() and not t.startswith(("ln", "max", "min"), i):
                n = i + 1
                while n < len(t) and t[n] == "\u0304": n += 1
                out += r"\emph{" + t[i:n] + "}"; i = n; continue
            if t.startswith(("ln", "max", "min"), i):
                w = "ln" if t.startswith("ln", i) else t[i:i + 3]; out += w; i += len(w); continue
            if c in "=<>≥≤∈": out = out.rstrip() + f" {c} "; i += 1; continue
            out += c; i += 1
        return re.sub(r" {2,}", " ", out).replace("\x01", r"\{").replace("\x02", r"\}").strip()
    parts = re.split(r"(\\begin\{equation\}.*?\\end\{equation\})", tex, flags=re.S)
    return "".join(p if p.startswith(r"\begin{equation}") else re.sub(r"(?<!\\)\$([^$]+)\$", conv, p) for p in parts)


def style_tables(docx_path: Path) -> None:
    """Full-width tables with a wide first column, small type and rules."""
    import docx
    from docx.enum.section import WD_ORIENT
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn
    from docx.shared import Cm, Pt
    d = docx.Document(docx_path)
    for sec in d.sections:
        sec.orientation = WD_ORIENT.LANDSCAPE
        sec.page_width, sec.page_height = Cm(29.7), Cm(21.0)
        sec.left_margin = sec.right_margin = Cm(2)
    for tb in d.tables:
        n = len(tb.columns); first = 8.4; rest = (25.0 - first) / (n - 1)
        tb.autofit = False
        pr = tb._tbl.tblPr
        for el in pr.findall(qn("w:tblW")): pr.remove(el)
        w = OxmlElement("w:tblW"); w.set(qn("w:w"), str(int(25 * 567))); w.set(qn("w:type"), "dxa"); pr.append(w)
        b = OxmlElement("w:tblBorders")
        for side in ("top", "bottom"):
            e = OxmlElement(f"w:{side}"); e.set(qn("w:val"), "single"); e.set(qn("w:sz"), "8"); b.append(e)
        pr.append(b)
        for j, g in enumerate(tb._tbl.tblGrid.findall(qn("w:gridCol"))):
            g.set(qn("w:w"), str(int((first if j == 0 else rest) * 567)))
        for tc in tb._tbl.iter(qn("w:tc")):
            tp = tc.get_or_add_tcPr()
            for el in tp.findall(qn("w:tcW")): tp.remove(el)
        for r in tb.rows:
            for c in r.cells:
                for p in c.paragraphs:
                    p.paragraph_format.space_before = p.paragraph_format.space_after = Pt(1)
                    for run in p.runs: run.font.size = Pt(9.5)
    for p in d.paragraphs:
        if re.match(r"Table (II|III|IV)\.", p.text):
            p.paragraph_format.page_break_before = True
    d.save(docx_path)


def refs_to_text(tex: str, labels: list[str], figs: list[str]) -> str:
    tex = tex.replace(r"Equation~\eqref{eq:coverage}", "Equation (2)")
    tex = tex.replace(r"Equation~\eqref{eq:exposure}", "Equation (1)")
    tex = tex.replace(r"Section~\ref{sec:yields}", "Section 4.3")
    tex = tex.replace(r"Tables~\ref{tab:country} and \ref{tab:people}", "Tables I and II")
    for i, lab in enumerate(labels):
        tex = tex.replace(r"Table~\ref{" + lab + "}", f"Table {ROMAN[i]}")
    for i, lab in enumerate(figs, start=1):
        tex = tex.replace(r"Figure~\ref{" + lab + "}", f"Figure {i}")
    sections = {"sec:intro": "1", "sec:lit": "2", "sec:data": "3", "sec:method": "4",
                "sec:results": "5", "sec:discussion": "6", "sec:conclusion": "7"}
    for lab, num in sections.items():
        tex = tex.replace(r"Section~\ref{" + lab + "}", f"Section {num}")
    return simple_math(tex.replace(r"\paragraph{", r"\paragraph*{"))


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
style_tables(OUT / "tables.docx")

# ---- figures ------------------------------------------------------------------------------
captions = []
for i, f in enumerate(figures, start=1):
    name = re.search(r"\\includegraphics\[[^\]]*\]\{([^}]+)\}", f).group(1)
    pdf = HERE / "figures" / name
    shutil.copy(pdf, OUT / f"figure{i}.pdf")
    subprocess.run(["pdftoppm", "-r", "300", "-tiff", "-tiffcompression", "lzw", "-singlefile",
                    str(pdf), str(OUT / f"figure{i}")], check=True)
    cap = re.search(r"\\caption\{(.*)\}\s*\\label", f, re.S).group(1)
    captions.append(simple_math(f"Figure {i}. " + " ".join(cap.split())))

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
                                "\\section*{Figure captions}\n" + "\n\n".join(captions) + "\n\n\\section*{References}\n")
for n, lab in enumerate(["eq:exposure", "eq:coverage"], start=1):   # visible equation numbers in Word
    a = manuscript.index(r"\label{" + lab + "}"); b = manuscript.index(r"\end{equation}", a)
    manuscript = manuscript[:b].rstrip() + rf"\qquad ({n})" + "\n" + manuscript[b:]
    manuscript = manuscript.replace(r"\label{" + lab + "}", "")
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

shutil.copy(HERE / "supplement.pdf", OUT / "supplementary_material.pdf")
subprocess.run(["pandoc", str(HERE / "cover_letter.md"), "-o", str(OUT / "cover_letter.docx")], check=True)
print("written:", sorted(p.name for p in OUT.iterdir()))
