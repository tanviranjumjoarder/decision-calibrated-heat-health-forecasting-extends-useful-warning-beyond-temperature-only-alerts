"""Render F4_MANUSCRIPT.md to a journal-submission-quality .docx (no pandoc needed).

Formatting follows common Q1-journal submission conventions:
A4, 2.5 cm margins, Times New Roman throughout (no theme-blue headings),
centred title block, justified 1.5-spaced body, bold black numbered headings,
smaller hanging-indent references, styled tables with shaded header rows,
distinct caption style, and centred page numbers in the footer.

Run: python build_manuscript_docx.py
"""
import re, os
from docx import Document
from docx.shared import Pt, Cm, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "F4_MANUSCRIPT.md")
OUT = os.path.join(HERE, "F4_manuscript.docx")
RESULTS = os.path.join(HERE, "results")

BLACK = RGBColor(0, 0, 0)
FONT = "Times New Roman"

doc = Document()

# ---------- page setup: A4, 2.5 cm margins ----------
for section in doc.sections:
    section.page_width = Cm(21.0)
    section.page_height = Cm(29.7)
    section.top_margin = section.bottom_margin = Cm(2.5)
    section.left_margin = section.right_margin = Cm(2.5)

# ---------- base + heading styles (kill theme blue/Calibri) ----------
def style_font(st, size, bold=False, italic=False):
    st.font.name = FONT
    st.font.size = Pt(size)
    st.font.bold = bold
    st.font.italic = italic
    st.font.color.rgb = BLACK
    rpr = st.element.get_or_add_rPr()
    rf = rpr.find(qn("w:rFonts"))
    if rf is None:
        rf = OxmlElement("w:rFonts"); rpr.append(rf)
    for attr in ("w:ascii", "w:hAnsi", "w:cs", "w:eastAsia"):
        rf.set(qn(attr), FONT)
    # theme fonts override explicit fonts, so strip them
    for attr in ("w:asciiTheme", "w:hAnsiTheme", "w:cstheme", "w:eastAsiaTheme"):
        if rf.get(qn(attr)) is not None:
            del rf.attrib[qn(attr)]

normal = doc.styles["Normal"]
style_font(normal, 11)
normal.paragraph_format.line_spacing = 1.5
normal.paragraph_format.space_after = Pt(6)

title_st = doc.styles["Title"]
style_font(title_st, 16, bold=True)
title_st.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER
title_st.paragraph_format.space_after = Pt(14)
title_st.paragraph_format.line_spacing = 1.2
ppr = title_st.element.get_or_add_pPr()
for el in ppr.findall(qn("w:pBdr")):
    ppr.remove(el)

h1 = doc.styles["Heading 1"]
style_font(h1, 13, bold=True)
h1.paragraph_format.space_before = Pt(16)
h1.paragraph_format.space_after = Pt(8)
h1.paragraph_format.keep_with_next = True

h2 = doc.styles["Heading 2"]
style_font(h2, 11.5, bold=True)
h2.paragraph_format.space_before = Pt(12)
h2.paragraph_format.space_after = Pt(6)
h2.paragraph_format.keep_with_next = True

# ---------- footer page number ----------
footer_par = doc.sections[0].footer.paragraphs[0]
footer_par.alignment = WD_ALIGN_PARAGRAPH.CENTER
run = footer_par.add_run()
for el_name, attrs, text in (
    ("w:fldChar", {"w:fldCharType": "begin"}, None),
    ("w:instrText", {"xml:space": "preserve"}, " PAGE "),
    ("w:fldChar", {"w:fldCharType": "end"}, None),
):
    el = OxmlElement(el_name)
    for k, v in attrs.items():
        el.set(qn(k), v)
    if text:
        el.text = text
    run._r.append(el)
run.font.name = FONT
run.font.size = Pt(9)

# ---------- markdown mini-renderer ----------
INLINE = re.compile(r"(\*\*.+?\*\*|\*.+?\*|`.+?`)")

def add_runs(par, text, size=None):
    text = text.replace("\\|", "|")
    for chunk in INLINE.split(text):
        if not chunk:
            continue
        if chunk.startswith("**") and chunk.endswith("**"):
            r = par.add_run(chunk[2:-2]); r.bold = True
        elif chunk.startswith("`") and chunk.endswith("`"):
            r = par.add_run(chunk[1:-1]); r.font.name = "Consolas"; r.font.size = Pt(9.5)
        elif chunk.startswith("*") and chunk.endswith("*") and len(chunk) > 2:
            r = par.add_run(chunk[1:-1]); r.italic = True
        else:
            r = par.add_run(chunk)
        if size and r.font.name != "Consolas":
            r.font.size = Pt(size)

def shade(cell, hex_fill):
    tcpr = cell._tc.get_or_add_tcPr()
    sh = OxmlElement("w:shd")
    sh.set(qn("w:val"), "clear"); sh.set(qn("w:fill"), hex_fill)
    tcpr.append(sh)

def add_table(rows):
    header = [c.strip() for c in rows[0].strip().strip("|").split("|")]
    body = [[c.strip() for c in r.strip().strip("|").split("|")] for r in rows[2:]]
    t = doc.add_table(rows=1, cols=len(header))
    t.style = "Table Grid"
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    for j, h in enumerate(header):
        cell = t.rows[0].cells[j]
        cell.paragraphs[0].text = ""
        add_runs(cell.paragraphs[0], h, size=9.5)
        for r in cell.paragraphs[0].runs:
            r.bold = True
        cell.paragraphs[0].paragraph_format.line_spacing = 1.0
        cell.paragraphs[0].paragraph_format.space_after = Pt(2)
        shade(cell, "E8E8E8")
    for br in body:
        cells = t.add_row().cells
        for j, val in enumerate(br):
            if j < len(cells):
                p = cells[j].paragraphs[0]
                p.text = ""
                add_runs(p, val, size=9.5)
                p.paragraph_format.line_spacing = 1.0
                p.paragraph_format.space_after = Pt(2)
    doc.add_paragraph()

FRONT_MATTER = ("**Authors:**", "**Affiliations:**", "**Corresponding author:**", "**Running title:**")

lines = open(SRC, encoding="utf-8").read().splitlines()
in_references = False
i = 0
while i < len(lines):
    line = lines[i].rstrip()
    if not line.strip() or line.strip() == "---":
        i += 1; continue
    if line.lstrip().startswith("|"):
        block = []
        while i < len(lines) and lines[i].lstrip().startswith("|"):
            block.append(lines[i]); i += 1
        if len(block) >= 2:
            add_table(block)
        continue
    if line.startswith("### "):
        doc.add_heading(line[4:].strip(), level=2)
    elif line.startswith("## "):
        htext = line[3:].strip()
        in_references = htext.lower().startswith("references")
        doc.add_heading(htext, level=1)
    elif line.startswith("# "):
        p = doc.add_paragraph(style="Title")
        add_runs(p, line[2:].strip())
    else:
        p = doc.add_paragraph()
        if line.startswith(FRONT_MATTER):
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            add_runs(p, line)
        elif line.startswith("• "):
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT
            p.paragraph_format.left_indent = Cm(0.6)
            p.paragraph_format.space_after = Pt(3)
            add_runs(p, line)
        elif line.startswith("**Figure") or line.startswith("**Graphical abstract") or line.startswith("**Table"):
            mm = re.search(r"`(fig_[A-Za-z0-9_]+\.png)`", line)
            is_fig = line.startswith("**Figure") or line.startswith("**Graphical abstract")
            img = os.path.join(RESULTS, mm.group(1)) if (mm and is_fig) else None
            if img and os.path.exists(img):
                # embed the figure image, then its caption beneath
                p.alignment = WD_ALIGN_PARAGRAPH.CENTER
                p.paragraph_format.space_before = Pt(10)
                p.paragraph_format.keep_with_next = True
                try:
                    p.add_run().add_picture(img, width=Cm(15))
                except Exception:
                    add_runs(p, line, size=10); i += 1; continue
                cap = doc.add_paragraph()
                cap.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
                cap.paragraph_format.space_before = Pt(3)
                cap.paragraph_format.space_after = Pt(10)
                cap.paragraph_format.line_spacing = 1.15
                add_runs(cap, line, size=10)
            else:
                p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
                p.paragraph_format.space_before = Pt(6)
                p.paragraph_format.line_spacing = 1.15
                add_runs(p, line, size=10)
        elif in_references and re.match(r"^\d+\. ", line):
            p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
            p.paragraph_format.left_indent = Cm(0.75)
            p.paragraph_format.first_line_indent = Cm(-0.75)
            p.paragraph_format.line_spacing = 1.15
            p.paragraph_format.space_after = Pt(3)
            add_runs(p, line, size=10)
        else:
            p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
            add_runs(p, line)
    i += 1

doc.core_properties.title = "Decision-calibrated heat-health forecasting extends useful warning beyond temperature-only alerts"

try:
    doc.save(OUT)
except PermissionError:
    OUT = os.path.join(HERE, "F4_manuscript_new.docx")
    doc.save(OUT)
    print("NOTE: F4_manuscript.docx was locked (open in Word); saved to F4_manuscript_new.docx instead.")
wc = sum(len(p.text.split()) for p in doc.paragraphs)
print(f"wrote {OUT}")
print(f"paragraphs: {len(doc.paragraphs)} | tables: {len(doc.tables)} | approx body words: {wc}")
