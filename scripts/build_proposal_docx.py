"""Build the research proposal Word file from docs/proposal/*.md.

Usage: .venv/bin/python -I scripts/build_proposal_docx.py
Output: docs/proposal/Research_Proposal_See_Show_Say.docx (gitignored)
"""
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

ROOT = Path(__file__).resolve().parents[1]
PDIR = ROOT / "docs" / "proposal"
OUT = PDIR / "Research_Proposal_See_Show_Say.docx"
FIG = PDIR / "figure1_pipeline.png"


def draw_figure():
    fig, ax = plt.subplots(figsize=(10, 3.6), dpi=200)
    ax.set_xlim(0, 10); ax.set_ylim(0, 3.6); ax.axis("off")
    boxes = [
        (0.1, "Photo\n(phone or\ndermoscopy)\n+ 4 questions", "#E8E8E8"),
        (2.1, "SEE\nopen foundation\nclassifier\n+ abstention", "#CFE2F3"),
        (4.1, "SHOW\nconcept checker\n+ image-dependence\ncheck", "#D9EAD3"),
        (6.1, "SAY\nopen LLM + retrieval\n+ claim checker", "#FFF2CC"),
        (8.1, "Result card\naction level, signs,\nhow sure, chat", "#F4CCCC"),
    ]
    for x, text, col in boxes:
        ax.add_patch(FancyBboxPatch((x, 1.2), 1.75, 1.6, boxstyle="round,pad=0.05",
                                    fc=col, ec="#333333", lw=1))
        ax.text(x + 0.875, 2.0, text, ha="center", va="center", fontsize=8.5)
    for x in (1.9, 3.9, 5.9, 7.9):
        ax.annotate("", xy=(x + 0.18, 2.0), xytext=(x - 0.02, 2.0),
                    arrowprops=dict(arrowstyle="->", lw=1.4))
    ax.text(5.0, 0.75, "Evidence card: probabilities, abstain flag, verified concepts, patient answers",
            ha="center", fontsize=8.5, style="italic")
    ax.text(5.0, 0.3, "Safety rules: never says 'harmless'; red flags raise the action level; 'not sure' means see a doctor",
            ha="center", fontsize=8.5)
    ax.text(5.0, 3.3, "Figure 1. The See, Show, Say assistant", ha="center", fontsize=10, weight="bold")
    fig.savefig(FIG, bbox_inches="tight"); plt.close(fig)


def add_runs(par, text):
    # **bold**, *italic*, `code`
    for part in re.split(r"(\*\*[^*]+\*\*|\*[^*]+\*|`[^`]+`)", text):
        if not part:
            continue
        if part.startswith("**"):
            r = par.add_run(part[2:-2]); r.bold = True
        elif part.startswith("*") and len(part) > 2:
            r = par.add_run(part[1:-1]); r.italic = True
        elif part.startswith("`"):
            r = par.add_run(part[1:-1]); r.font.name = "Consolas"
        else:
            par.add_run(part)


def shade(cell, hexcol):
    tcPr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear"); shd.set(qn("w:color"), "auto"); shd.set(qn("w:fill"), hexcol)
    tcPr.append(shd)


def add_table(doc, rows):
    rows = [r for r in rows if not re.match(r"^\|\s*-", r)]
    cells = [[c.strip() for c in r.strip().strip("|").split("|")] for r in rows]
    ncol = max(len(r) for r in cells)
    t = doc.add_table(rows=len(cells), cols=ncol)
    t.style = "Table Grid"; t.alignment = WD_TABLE_ALIGNMENT.CENTER
    for i, r in enumerate(cells):
        for j in range(ncol):
            cell = t.cell(i, j); cell.text = ""
            p = cell.paragraphs[0]
            add_runs(p, r[j] if j < len(r) else "")
            for run in p.runs:
                run.font.size = Pt(9)
                if i == 0:
                    run.bold = True
            if i == 0:
                shade(cell, "D9E2F3")
    doc.add_paragraph()


def render_md(doc, md, figure_hook=True):
    lines = md.splitlines()
    i = 0
    while i < len(lines):
        ln = lines[i]
        if ln.startswith("|"):
            block = []
            while i < len(lines) and lines[i].startswith("|"):
                block.append(lines[i]); i += 1
            add_table(doc, block); continue
        if ln.startswith("# "):
            pass  # title handled separately
        elif ln.startswith("## "):
            doc.add_heading(ln[3:], level=1)
        elif ln.startswith("#### "):
            doc.add_heading(ln[5:], level=3)
        elif ln.startswith("### "):
            doc.add_heading(ln[4:], level=2)
        elif re.match(r"^\s*- \[ \] ", ln):
            p = doc.add_paragraph(style="List Bullet"); add_runs(p, "☐ " + ln.split("] ", 1)[1])
        elif re.match(r"^\s*- ", ln):
            lvl = (len(ln) - len(ln.lstrip())) // 2
            p = doc.add_paragraph(style="List Bullet 2" if lvl else "List Bullet")
            add_runs(p, ln.strip()[2:])
        elif re.match(r"^\s*\d+\. ", ln):
            lvl = (len(ln) - len(ln.lstrip())) // 2
            p = doc.add_paragraph(style="List Number 2" if lvl else "List Number")
            add_runs(p, re.sub(r"^\s*\d+\. ", "", ln))
        elif ln.strip():
            p = doc.add_paragraph(); add_runs(p, ln.strip())
            if figure_hook and ln.startswith("Figure 1 shows the pipeline"):
                doc.add_picture(str(FIG), width=Cm(16))
                doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
        i += 1


def main():
    draw_figure()
    doc = Document()
    sec = doc.sections[0]
    sec.page_height, sec.page_width = Cm(29.7), Cm(21.0)
    for m in ("left_margin", "right_margin", "top_margin", "bottom_margin"):
        setattr(sec, m, Cm(2.3))
    st = doc.styles["Normal"]; st.font.name = "Calibri"; st.font.size = Pt(11)
    st.paragraph_format.space_after = Pt(5); st.paragraph_format.line_spacing = 1.15
    for h, sz in (("Heading 1", 15), ("Heading 2", 12.5)):
        doc.styles[h].font.size = Pt(sz); doc.styles[h].font.color.rgb = RGBColor(0x1F, 0x3A, 0x68)

    md = (PDIR / "proposal_final.md").read_text()
    title = md.splitlines()[0][2:]
    p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run(title); r.bold = True; r.font.size = Pt(20); r.font.color.rgb = RGBColor(0x1F, 0x3A, 0x68)
    p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run("Research proposal toward a Q1 journal paper\nSkin lesion AI: classifier, concept checker and grounded chatbot\n"
                  "Plabon Kumar Saha · Final version, 21 December 2026"); r.font.size = Pt(11)
    p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run("Contents: 1 Summary · 2 Background · 3 Shortcomings · 4 Aims and hypotheses · 5 Data · "
                  "6 Methods · 7 Release · 8 Contributions · 9 Timeline · 10 Risks · 11 Course of action · "
                  "References · Appendix: three rounds of simulated Q1 review")
    r.italic = True; r.font.size = Pt(9.5)
    doc.add_page_break()

    body = "\n".join(md.splitlines()[2:])
    render_md(doc, body)

    doc.add_page_break()
    doc.add_heading("Appendix. Simulated Q1 review: three rounds and responses", level=1)
    log = (PDIR / "review_log.md").read_text()
    log = "\n".join(l for l in log.splitlines() if not l.startswith("# "))
    log = log.replace("\n### ", "\n#### ").replace("\n## ", "\n### ")
    render_md(doc, log, figure_hook=False)

    doc.save(OUT)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
