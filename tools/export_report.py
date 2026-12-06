"""Export a Markdown report to .docx (python-docx) and .pdf (LaTeX, MiKTeX) — no pandoc needed.

Supported Markdown (what the project documents use): ``#``-``###`` headings, paragraphs, ``-`` and
``1.`` lists, pipe tables, images ``![caption](path)``, fenced code blocks, ``**bold**``,
``*italic*``, ``` `code` ``` and ``[text](url)`` links, ``$...$`` and ``$$...$$`` maths (kept as
LaTeX in the PDF, as plain text in Word). Mermaid blocks are replaced by a figure when
``docs/figures/<name>.png`` is given in a comment ``<!-- figure: path | caption -->`` just before.

    python tools/export_report.py docs/final_report.md      # -> docs/final_report.docx + .pdf
"""

from __future__ import annotations

import argparse
import re
import shutil
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path


# --------------------------------------------------------------------------
# Tiny Markdown block parser
# --------------------------------------------------------------------------
@dataclass
class Block:
    kind: str                      # heading | para | ul | ol | table | image | code | math | hr | figure
    text: str = ""
    level: int = 0
    items: list = field(default_factory=list)
    rows: list = field(default_factory=list)
    path: str = ""
    lang: str = ""


def parse(md: str) -> list[Block]:
    lines = md.splitlines()
    out: list[Block] = []
    i = 0
    pending_fig = None
    while i < len(lines):
        ln = lines[i]
        s = ln.strip()
        m = re.match(r"<!--\s*figure:\s*(.+?)\s*\|\s*(.+?)\s*-->", s)
        if m:
            pending_fig = (m.group(1), m.group(2))
            i += 1
            continue
        if s.startswith("<!--"):
            while i < len(lines) and "-->" not in lines[i]:
                i += 1
            i += 1
            continue
        if s.startswith("```"):
            lang = s[3:].strip()
            j = i + 1
            while j < len(lines) and not lines[j].strip().startswith("```"):
                j += 1
            body = "\n".join(lines[i + 1:j])
            if lang == "mermaid":
                if pending_fig:
                    out.append(Block("image", text=pending_fig[1], path=pending_fig[0]))
            else:
                out.append(Block("code", text=body, lang=lang))
            pending_fig = None
            i = j + 1
            continue
        if s.startswith("$$"):
            j = i
            body = s[2:]
            if body.endswith("$$") and len(body) > 2:
                out.append(Block("math", text=body[:-2].strip()))
                i += 1
                continue
            j = i + 1
            while j < len(lines) and "$$" not in lines[j]:
                body += "\n" + lines[j]
                j += 1
            body += "\n" + lines[j].replace("$$", "") if j < len(lines) else ""
            out.append(Block("math", text=body.strip()))
            i = j + 1
            continue
        m = re.match(r"^(#{1,4})\s+(.*)", s)
        if m:
            out.append(Block("heading", text=m.group(2).strip(), level=len(m.group(1))))
            i += 1
            continue
        if re.match(r"^(-{3,}|\*{3,})$", s):
            out.append(Block("hr"))
            i += 1
            continue
        m = re.match(r"^!\[(.*?)\]\((.*?)\)", s)
        if m:
            out.append(Block("image", text=m.group(1), path=m.group(2)))
            i += 1
            continue
        if s.startswith("|"):
            rows = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                cells = [c.strip() for c in lines[i].strip().strip("|").split("|")]
                if not all(re.match(r"^:?-{2,}:?$", c) for c in cells if c):
                    rows.append(cells)
                i += 1
            out.append(Block("table", rows=rows))
            continue
        if re.match(r"^[-*]\s+", s) or re.match(r"^\d+\.\s+", s):
            kind = "ol" if re.match(r"^\d+\.\s+", s) else "ul"
            items = []
            while i < len(lines) and lines[i].strip():
                t = lines[i]
                m2 = re.match(r"^\s*(?:[-*]|\d+\.)\s+(.*)", t)
                if m2 and (len(t) - len(t.lstrip())) < 2:
                    items.append(m2.group(1))
                elif items:
                    nested = re.match(r"^\s+[-*]\s", t)
                    items[-1] += " " + (t.strip().lstrip("-* ").strip() if nested else t.strip())
                i += 1
            out.append(Block(kind, items=items))
            continue
        if not s:
            i += 1
            continue
        para = [s]
        i += 1
        while i < len(lines) and lines[i].strip() and not re.match(r"^(#|\||!\[|```|[-*]\s|\d+\.\s|\$\$|<!--)",
                                                                     lines[i].strip()):
            para.append(lines[i].strip())
            i += 1
        out.append(Block("para", text=" ".join(para)))
    return out


INLINE = re.compile(r"(\*\*.+?\*\*|`[^`]+`|\[[^\]]+\]\([^)]+\)|\$[^$]+\$|(?<![*\w])\*[^*\s][^*]*?\*(?!\*))")


def tokens(text: str):
    """Split inline Markdown into (kind, text, extra) tokens."""
    pos = 0
    for m in INLINE.finditer(text):
        if m.start() > pos:
            yield "t", text[pos:m.start()], ""
        t = m.group(0)
        if t.startswith("**"):
            yield "b", t[2:-2], ""
        elif t.startswith("`"):
            yield "c", t[1:-1], ""
        elif t.startswith("["):
            mm = re.match(r"\[([^\]]+)\]\(([^)]+)\)", t)
            yield "a", mm.group(1), mm.group(2)
        elif t.startswith("$"):
            yield "m", t[1:-1], ""
        else:
            yield "i", t[1:-1], ""
        pos = m.end()
    if pos < len(text):
        yield "t", text[pos:], ""


# --------------------------------------------------------------------------
# Word
# --------------------------------------------------------------------------
def to_docx(blocks: list[Block], base: Path, out: Path, title: str) -> Path:
    from docx import Document
    from docx.enum.text import WD_ALIGN_PARAGRAPH
    from docx.oxml.ns import qn
    from docx.shared import Cm, Pt, RGBColor

    doc = Document()
    st = doc.styles["Normal"]
    st.font.name, st.font.size = "Calibri", Pt(10.5)
    for sec in doc.sections:
        sec.left_margin = sec.right_margin = Cm(2.2)
        sec.top_margin = sec.bottom_margin = Cm(2.0)

    def runs(p, text):
        for k, t, extra in tokens(text):
            if k == "a" and extra.startswith(("http://", "https://")):
                t = f"{t} ({extra})" if t != extra else t
            if k == "a":
                runs(p, t)
                continue
            r = p.add_run(t if k != "m" else latex_to_plain(t))
            r.bold = k == "b"
            r.italic = k in ("i", "m")
            if k == "c":
                r.font.name = "Consolas"
                r.font.size = Pt(9.5)
                r.font.color.rgb = RGBColor(0x33, 0x33, 0x99)

    first_h1 = True
    for b in blocks:
        if b.kind == "heading":
            if b.level == 1 and first_h1:
                h = doc.add_heading(strip_md(b.text), 0)
                first_h1 = False
            else:
                h = doc.add_heading(strip_md(b.text), min(b.level, 3))
        elif b.kind == "para":
            runs(doc.add_paragraph(), b.text)
        elif b.kind in ("ul", "ol"):
            for it in b.items:
                runs(doc.add_paragraph(style="List Bullet" if b.kind == "ul" else "List Number"), it)
        elif b.kind == "table":
            if not b.rows:
                continue
            ncol = max(len(r) for r in b.rows)
            t = doc.add_table(rows=len(b.rows), cols=ncol)
            t.style = "Light Grid Accent 1"
            for i, row in enumerate(b.rows):
                for j in range(ncol):
                    cell = t.cell(i, j)
                    cell.text = ""
                    p = cell.paragraphs[0]
                    runs(p, row[j] if j < len(row) else "")
                    for r in p.runs:
                        r.font.size = Pt(9)
                        if i == 0:
                            r.bold = True
            doc.add_paragraph()
        elif b.kind == "image":
            p = (base / b.path).resolve()
            if p.exists():
                doc.add_picture(str(p), width=Cm(15.5))
                doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
                c = doc.add_paragraph()
                c.alignment = WD_ALIGN_PARAGRAPH.CENTER
                r = c.add_run(strip_md(b.text))
                r.italic, r.font.size = True, Pt(9)
        elif b.kind == "code":
            p = doc.add_paragraph()
            r = p.add_run(b.text)
            r.font.name, r.font.size = "Consolas", Pt(8.5)
            p.paragraph_format.left_indent = Cm(0.5)
        elif b.kind == "math":
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            r = p.add_run(latex_to_plain(b.text))
            r.italic = True
        elif b.kind == "hr":
            doc.add_paragraph()
    doc.core_properties.title = title
    doc.core_properties.author = "Othman SALAHI"
    _ = qn
    doc.save(out)
    return out


def strip_md(s: str) -> str:
    return "".join(t if k != "m" else latex_to_plain(t) for k, t, _ in tokens(s))


def latex_to_plain(s: str) -> str:
    rep = {r"\times": "×", r"\cdot": "·", r"\ge": "≥", r"\le": "≤", r"\geq": "≥", r"\leq": "≤", r"\to": "→",
           r"\rightarrow": "→", r"\approx": "≈", r"\Delta": "Δ", r"\sum": "Σ", r"\text": "", r"\,": " ",
           r"\;": " ", r"\max": "max", r"\min": "min", r"\bigl": "", r"\bigr": "", r"\mathrm": "", r"\%": "%",
           r"\quad": "   ", r"\qquad": "    ", r"\ ": " ", r"\sigma": "σ", r"\mu": "μ"}
    for k in sorted(rep, key=len, reverse=True):
        s = s.replace(k, rep[k])
    s = re.sub(r"\\frac\{([^{}]*)\}\{([^{}]*)\}", r"(\1) / (\2)", s)
    return s.replace("{", "").replace("}", "").replace("\\", "")


# --------------------------------------------------------------------------
# LaTeX
# --------------------------------------------------------------------------
TEX_ESC = {"\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "$": r"\$", "#": r"\#", "_": r"\_",
           "{": r"\{", "}": r"\}", "~": r"\textasciitilde{}", "^": r"\textasciicircum{}"}
UNI = {"→": r"$\rightarrow$", "←": r"$\leftarrow$", "≥": r"$\geq$", "≤": r"$\leq$", "×": r"$\times$",
       "≈": r"$\approx$", "−": "-", "–": "--", "—": "---", "±": r"$\pm$", "·": r"$\cdot$", "²": r"$^2$",
       "≳": r"$\gtrsim$", "…": r"\ldots{}", "✔": "", "✘": "", "Δ": r"$\Delta$", "σ": r"$\sigma$",
       "µ": r"$\mu$", "°": r"$^\circ$", "↔": r"$\leftrightarrow$", "⇒": r"$\Rightarrow$", "×": r"$\times$"}


def esc(s: str) -> str:
    s = "".join(TEX_ESC.get(c, c) for c in s)
    for k, v in UNI.items():
        s = s.replace(k, v)
    return re.sub(r'"([^"]*)"', r"``\1''", s)       # straight quotes -> TeX quotes


def tex_inline(text: str) -> str:
    out = []
    for k, t, extra in tokens(text):
        if k == "t":
            out.append(esc(t))
        elif k == "b":
            out.append(r"\textbf{" + tex_inline(t) + "}")
        elif k == "i":
            out.append(r"\emph{" + tex_inline(t) + "}")
        elif k == "c":
            out.append(r"\texttt{" + esc(t).replace("--", "-{}-") + "}")
        elif k == "m":
            out.append("$" + t + "$")
        elif k == "a":
            if extra.startswith(("http://", "https://")):
                out.append(r"\href{" + extra.replace("%", r"\%").replace("#", r"\#") + "}{" + tex_inline(t) + "}")
            else:
                out.append(tex_inline(t))
    return "".join(out)


def to_tex(blocks: list[Block], base: Path, title: str, subtitle: str) -> str:
    body = []
    first_h1 = True
    front = True                # paragraphs between the title and the first section go on the title page
    extra = []
    for b in blocks:
        if front and b.kind == "para":
            if strip_md(b.text) != subtitle:
                extra.append(tex_inline(b.text))
            continue
        if b.kind == "heading" and b.level > 1:
            front = False
        if b.kind == "heading":
            if b.level == 1 and first_h1:
                first_h1 = False
                continue
            cmd = {1: "section", 2: "section", 3: "subsection", 4: "subsubsection"}[b.level]
            text = tex_inline(re.sub(r'^[0-9]+(?:[.][0-9]+)*[.]?[ ]+', '', b.text))
            if re.match(r"^[0-9]", b.text):         # numbered in the Markdown -> same number in LaTeX
                body.append(f"\\{cmd}{{{text}}}")
            else:                                   # Abstract, appendices: unnumbered, still in the contents
                body.append(f"\\{cmd}*{{{text}}}\\addcontentsline{{toc}}{{{cmd}}}{{{text}}}")
        elif b.kind == "para":
            body.append(tex_inline(b.text) + "\n")
        elif b.kind in ("ul", "ol"):
            env = "itemize" if b.kind == "ul" else "enumerate"
            body.append(f"\\begin{{{env}}}[leftmargin=*,itemsep=1pt]")
            body += [r"\item " + tex_inline(it) for it in b.items]
            body.append(f"\\end{{{env}}}")
        elif b.kind == "table" and b.rows:
            ncol = max(len(r) for r in b.rows)
            rag = r">{\raggedright\arraybackslash}"
            first = rag + (r"p{0.2\linewidth}" if ncol >= 5 else "X")
            spec = first + (rag + "X") * (ncol - 1)
            body.append(r"\begin{center}\small\begin{tabularx}{\linewidth}{" + spec + r"}\toprule")
            for i, r in enumerate(b.rows):
                cells = [tex_inline(r[j]) if j < len(r) else "" for j in range(ncol)]
                if i == 0:
                    cells = [r"\textbf{" + c + "}" for c in cells]
                body.append(" & ".join(cells) + r" \\" + (r" \midrule" if i == 0 else ""))
            body.append(r"\bottomrule\end{tabularx}\end{center}")
        elif b.kind == "image":
            p = (base / b.path).resolve()
            if p.exists():
                body.append(r"\begin{figure}[H]\centering\includegraphics[width=0.95\linewidth,height=0.42\textheight,"
                            r"keepaspectratio]{" + p.as_posix() + r"}\caption{" + tex_inline(b.text) + r"}\end{figure}")
        elif b.kind == "code":
            body.append(r"\begin{lstlisting}" + "\n" + b.text + "\n" + r"\end{lstlisting}")
        elif b.kind == "math":
            body.append(r"\[" + b.text + r"\]")
        elif b.kind == "hr":
            body.append(r"\medskip")
    return r"""\documentclass[11pt,a4paper]{article}
\usepackage[utf8]{inputenc}\usepackage[T1]{fontenc}\usepackage{lmodern}
\usepackage[margin=2.2cm]{geometry}\usepackage{graphicx}\usepackage{float}\usepackage{booktabs}
\usepackage{tabularx}\usepackage{array}\usepackage{enumitem}\usepackage{amsmath,amssymb}\usepackage{xcolor}
\usepackage{listings}\usepackage[hidelinks]{hyperref}\usepackage{caption}
\lstset{basicstyle=\ttfamily\footnotesize,breaklines=true,frame=single,backgroundcolor=\color{gray!8},
  columns=fullflexible,literate={é}{{\'e}}1 {è}{{\`e}}1 {à}{{\`a}}1 {→}{{$\rightarrow$}}1 {≥}{{$\geq$}}1}
\setlength{\parskip}{4pt}\setlength{\parindent}{0pt}
\title{""" + esc(title) + r"""}
\author{""" + esc(subtitle) + "".join(r"\\[10pt]\normalsize " + e for e in extra) + r"""}
\date{""" + ("" if extra else r"\today") + r"""}
\begin{document}
\maketitle
\thispagestyle{empty}
\newpage
\tableofcontents
\newpage
""" + "\n".join(body) + "\n\\end{document}\n"


def build(md_path: Path, pdf: bool = True, docx: bool = True) -> list[Path]:
    md = md_path.read_text(encoding="utf-8")
    blocks = parse(md)
    h1 = next((b.text for b in blocks if b.kind == "heading" and b.level == 1), md_path.stem)
    sub = next((b.text for b in blocks if b.kind == "para"), "")
    sub = strip_md(sub) if len(sub) < 160 else "Othman SALAHI"
    base = md_path.parent
    outs = []
    if docx:
        outs.append(to_docx(blocks, base, md_path.with_suffix(".docx"), strip_md(h1)))
    if pdf:
        tex = md_path.with_suffix(".tex")
        tex.write_text(to_tex(blocks, base, strip_md(h1), sub), encoding="utf-8")
        exe = shutil.which("pdflatex")
        if exe is None:
            print("pdflatex not found: .tex written only", file=sys.stderr)
        else:
            for _ in range(2):          # second pass for the table of contents
                r = subprocess.run([exe, "-interaction=nonstopmode", "-halt-on-error", tex.name], cwd=base,
                                   capture_output=True, text=True, encoding="utf-8", errors="replace")
            if r.returncode != 0:
                print(r.stdout[-3000:], file=sys.stderr)
                raise SystemExit("pdflatex failed")
            for ext in (".aux", ".log", ".out", ".toc"):
                tex.with_suffix(ext).unlink(missing_ok=True)
            outs.append(tex.with_suffix(".pdf"))
    return outs


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("markdown", type=Path)
    ap.add_argument("--no-pdf", action="store_true")
    ap.add_argument("--no-docx", action="store_true")
    a = ap.parse_args(argv)
    for p in build(a.markdown.resolve(), pdf=not a.no_pdf, docx=not a.no_docx):
        print(p)


if __name__ == "__main__":
    main()
