"""Build the revised manuscript (.docx) from manuscript_src.txt.

Produces two files in manuscript/out/ (run: python manuscript/build_docx.py; needs python-docx,
latex2mathml, lxml and Office's mathml2omml.xsl, path in MML2OMML_XSL):
  Manuscript_Revised_SFTR-D-26-05615_marked.docx  (revised text highlighted in yellow)
  Manuscript_Revised_SFTR-D-26-05615_clean.docx
Equations are native Word (OMML) equations converted from LaTeX via MathML using Word's own
mathml2omml.xsl; line numbers are continuous; citations are numbered in order of first use. Appendix A (additional
analyses) follows the Declarations; its tables and figures are numbered A1, A2, ...
"""
import copy, os, re, sys
from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_COLOR_INDEX, WD_TAB_ALIGNMENT, WD_BREAK
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Pt, Cm, RGBColor
from latex2mathml.converter import convert as tex2mml
from lxml import etree
from refs import REFS

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "out")
os.makedirs(ROOT, exist_ok=True)
ORIG = os.path.join(HERE, "template.docx")  # styles and page setup only
FIG = os.path.join(os.path.dirname(HERE), "figures_revision")
# Microsoft's MathML-to-OMML stylesheet ships with Office and is not redistributed here.
XSL_PATH = os.environ.get("MML2OMML_XSL", "/Applications/Microsoft Word.app/Contents/Resources/mathml2omml.xsl")
XSL = etree.XSLT(etree.parse(XSL_PATH))
SRC = open(os.path.join(HERE, "manuscript_src.txt"), encoding="utf-8").read()

# ---------------------------------------------------------------- citations
order = []
def _cite(m):
    keys = [k.strip() for k in m.group(1).split(",")]
    nums = []
    for k in keys:
        if k not in REFS:
            sys.exit(f"unknown reference key: {k}")
        if k not in order:
            order.append(k)
        nums.append(order.index(k) + 1)
    nums = sorted(set(nums)); parts = []; i = 0
    while i < len(nums):
        j = i
        while j + 1 < len(nums) and nums[j + 1] == nums[j] + 1:
            j += 1
        parts.append(f"{nums[i]}" if j == i else (f"{nums[i]}, {nums[j]}" if j == i + 1 else f"{nums[i]}–{nums[j]}"))
        i = j + 1
    return "[" + ", ".join(parts) + "]"

SRC = re.sub(r"\{([a-z0-9_,\s]+)\}", lambda m: _cite(m) if all(k.strip() in REFS for k in m.group(1).split(",")) else m.group(0), SRC)
unused = [k for k in REFS if k not in order]
if unused:
    print("note: references in database but not cited:", unused)


# ---------------------------------------------------------------- helpers
DELIM = re.compile(r"\\(left|right)(\\[a-zA-Z]+|\\\{|\\\}|[()\[\]|.])")


def wrap_fences(tex):
    """Wrap the content of every \\left ... \\right pair in braces so that Word's MathML-to-OMML
    stylesheet does not turn the first operator inside the fence into a separator character."""
    out, pos = [], 0
    for m in DELIM.finditer(tex):
        out.append(tex[pos:m.start()])
        out.append(m.group(0) + " {" if m.group(1) == "left" else "} " + m.group(0))
        pos = m.end()
    out.append(tex[pos:])
    return "".join(out)


def omml(tex):
    mml = tex2mml(wrap_fences(tex), display="block")
    om = XSL(etree.fromstring(mml.encode("utf-8")))
    return etree.fromstring(etree.tostring(om.getroot()))


def set_highlight(run, on):
    if on:
        run.font.highlight_color = WD_COLOR_INDEX.YELLOW


SUBS = {"p_t": ("p", "t"), "c_k": ("c", "k"), "s_w": ("s", "w")}
TOKEN = re.compile(r"(\[\[[^\]]+\]\]|\*\*[^*]+\*\*|\*[^*]+\*|\bp_t\b|\bc_k\b|\bs_w\b)")


def add_text(par, text, hl=False, size=None, bold=False, italic=False):
    for tok in TOKEN.split(text):
        if not tok:
            continue
        if tok.startswith("[[") and tok.endswith("]]"):  # placeholder: highlighted in both versions
            add_text(par, tok[2:-2], True, size, bold, italic); continue
        if tok.startswith("**") and tok.endswith("**"):
            add_text(par, tok[2:-2], hl, size, True, italic); continue
        if tok.startswith("*") and tok.endswith("*") and len(tok) > 2:
            add_text(par, tok[1:-1], hl, size, bold, True); continue
        if tok in SUBS:
            b, s = SUBS[tok]
            r = par.add_run(b); r.italic = True; r.bold = bold; set_highlight(r, hl)
            if size: r.font.size = size
            r = par.add_run(s); r.italic = True; r.bold = bold; r.font.subscript = True; set_highlight(r, hl)
            if size: r.font.size = size
            continue
        r = par.add_run(tok); r.bold = bold; r.italic = italic; set_highlight(r, hl)
        if size: r.font.size = size


def fmt(par, before=0, after=6, line=1.5, align=None, keep=False):
    pf = par.paragraph_format
    pf.space_before = Pt(before); pf.space_after = Pt(after); pf.line_spacing = line
    if align is not None: par.alignment = align
    if keep: pf.keep_with_next = True


def no_line_numbers(par):
    pPr = par._p.get_or_add_pPr(); el = OxmlElement("w:suppressLineNumbers"); pPr.append(el)


def shade_cell(cell, hexcol):
    tcPr = cell._tc.get_or_add_tcPr(); sh = OxmlElement("w:shd")
    sh.set(qn("w:val"), "clear"); sh.set(qn("w:color"), "auto"); sh.set(qn("w:fill"), hexcol); tcPr.append(sh)


def cell_borders(table):
    tbl = table._tbl; tblPr = tbl.tblPr
    b = OxmlElement("w:tblBorders")
    for edge, val in (("top", "single"), ("bottom", "single"), ("insideH", "single"), ("left", "nil"), ("right", "nil"), ("insideV", "nil")):
        e = OxmlElement(f"w:{edge}"); e.set(qn("w:val"), val)
        if val != "nil":
            e.set(qn("w:sz"), "4"); e.set(qn("w:space"), "0"); e.set(qn("w:color"), "808080")
        b.append(e)
    tblPr.append(b)


# ---------------------------------------------------------------- build
def build(marked, src=None, name=None, prefix=""):
    src = SRC if src is None else src
    doc = Document(ORIG)
    body = doc.element.body
    sect = body[-1]
    for el in list(body)[:-1]:
        body.remove(el)
    # continuous line numbering
    if sect.find(qn("w:lnNumType")) is None:
        ln = OxmlElement("w:lnNumType"); ln.set(qn("w:countBy"), "1"); ln.set(qn("w:restart"), "continuous"); ln.set(qn("w:distance"), "283")
        pgMar = sect.find(qn("w:pgMar")); pgMar.addnext(ln)
    st = doc.styles["Normal"]; st.font.name = "Times New Roman"; st.font.size = Pt(11)
    st.element.rPr.rFonts.set(qn("w:eastAsia"), "Times New Roman")
    for h, sz in (("Heading 1", 13), ("Heading 2", 11.5)):
        s = doc.styles[h]; s.font.name = "Times New Roman"; s.font.size = Pt(sz); s.font.bold = True
        s.font.color.rgb = RGBColor(0, 0, 0); s.font.italic = False
        rf = s.element.rPr.rFonts; rf.set(qn("w:ascii"), "Times New Roman"); rf.set(qn("w:hAnsi"), "Times New Roman")
        rf.set(qn("w:eastAsia"), "Times New Roman"); rf.set(qn("w:cs"), "Times New Roman")
        for a in ("w:asciiTheme", "w:hAnsiTheme", "w:eastAsiaTheme", "w:cstheme"):
            if rf.get(qn(a)) is not None: del rf.attrib[qn(a)]
    text_w = Cm(21.0 - 2 * 2.5)
    fig_n = tab_n = 0
    lines = src.split("\n"); i = 0
    in_refs = False

    def para(text, hl, **kw):
        p = doc.add_paragraph(); add_text(p, text, hl); fmt(p, **kw); return p

    while i < len(lines):
        L = lines[i].rstrip(); i += 1
        if not L.strip():
            continue
        hl = marked
        if L.startswith("= "):
            L = L[2:]; hl = False
        if L.startswith("TITLE: "):
            p = doc.add_paragraph(); add_text(p, L[7:], hl, size=Pt(16), bold=True); fmt(p, after=12, line=1.15, align=WD_ALIGN_PARAGRAPH.CENTER)
            continue
        if L.startswith("# "):
            t = L[2:]
            p = doc.add_paragraph(style="Heading 1"); add_text(p, t, False); fmt(p, before=12, after=6, line=1.15, keep=True)
            if t.startswith("Appendix"):   # appendix tables and figures are numbered A1, A2, ...
                main_counts = (fig_n, tab_n); prefix, fig_n, tab_n = "A", 0, 0
            if t == "References": in_refs = True
            if t == "Abstract": pass
            continue
        if L.startswith("## "):
            p = doc.add_paragraph(style="Heading 2"); add_text(p, L[3:], False); fmt(p, before=8, after=4, line=1.15, keep=True)
            continue
        if L.startswith("EQ: "):
            tex, num = [x.strip() for x in L[4:].split("||")]
            # borderless 1x3 table: display equation alone in the middle cell, number on the right
            t = doc.add_table(rows=1, cols=3); t.autofit = False
            tb = OxmlElement("w:tblBorders")
            for edge in ("top", "left", "bottom", "right", "insideH", "insideV"):
                e = OxmlElement(f"w:{edge}"); e.set(qn("w:val"), "nil"); tb.append(e)
            t._tbl.tblPr.append(tb)
            lay = OxmlElement("w:tblLayout"); lay.set(qn("w:type"), "fixed"); t._tbl.tblPr.append(lay)
            for ci, w in enumerate((Cm(1.4), Cm(13.2), Cm(1.4))):
                t.columns[ci].width = w; t.cell(0, ci).width = w
                vA = OxmlElement("w:vAlign"); vA.set(qn("w:val"), "center"); t.cell(0, ci)._tc.get_or_add_tcPr().append(vA)
            pm = t.cell(0, 1).paragraphs[0]; fmt(pm, before=3, after=3, line=1.0, align=WD_ALIGN_PARAGRAPH.CENTER)
            pm._p.append(omml(tex))
            pn = t.cell(0, 2).paragraphs[0]; fmt(pn, before=3, after=3, line=1.0, align=WD_ALIGN_PARAGRAPH.RIGHT)
            r = pn.add_run(f"({num})"); set_highlight(r, hl)
            continue
        if L.startswith("FIG: "):
            fn, cap = [x.strip() for x in L[5:].split("||", 1)]
            fig_n += 1
            p = doc.add_paragraph(); fmt(p, before=6, after=2, line=1.0, align=WD_ALIGN_PARAGRAPH.CENTER, keep=True)
            p.add_run().add_picture(os.path.join(FIG, fn), width=Cm(16))
            no_line_numbers(p)
            c = doc.add_paragraph(); fmt(c, after=10, line=1.15)
            r = c.add_run(f"Fig. {prefix}{fig_n}. "); r.bold = True; set_highlight(r, hl); r.font.size = Pt(10)
            add_text(c, cap, hl, size=Pt(10))
            continue
        if L.startswith("TABCAP: "):
            tab_n += 1
            cap = re.sub(r"^Table [SA]?\d+\.\s*", "", L[8:])
            c = doc.add_paragraph(); fmt(c, before=8, after=3, line=1.15, keep=True)
            r = c.add_run(f"Table {prefix}{tab_n}. "); r.bold = True; set_highlight(r, hl); r.font.size = Pt(10)
            add_text(c, cap, hl, size=Pt(10))
            rows = []
            while i < len(lines) and lines[i].startswith("|"):
                rows.append([x.strip() for x in lines[i].strip().strip("|").split("|")]); i += 1
            nc = len(rows[0])
            t = doc.add_table(rows=len(rows), cols=nc); cell_borders(t); t.autofit = True
            trPr = t.rows[0]._tr.get_or_add_trPr(); th = OxmlElement("w:tblHeader"); th.set(qn("w:val"), "true"); trPr.append(th)
            for ri, row in enumerate(rows):
                for ci in range(nc):
                    cell = t.cell(ri, ci); cell.text = ""
                    cp = cell.paragraphs[0]; fmt(cp, after=0, line=1.0)
                    add_text(cp, row[ci] if ci < len(row) else "", hl, size=Pt(8), bold=(ri == 0))
                    if ri == 0: shade_cell(cell, "EDEDED")
            # column widths proportional to content (16 cm total), fixed layout
            nat = []
            for ci in range(nc):
                body = [len(r[ci]) for r in rows[1:] if ci < len(r)] or [0]
                head = max(len(w) for w in rows[0][ci].split()) if rows[0][ci] else 4
                nat.append(max(min(max(body), 30), head) * 0.165 + 0.45)
            if sum(nat) > 16:   # shrink only the wide (wrappable) columns
                narrow = sum(w for w in nat if w <= 2.6); wide = sum(w for w in nat if w > 2.6)
                f = max((16 - narrow) / wide, 0.3) if wide else 1
                nat = [w if w <= 2.6 else w * f for w in nat]
            wts = nat; tot = sum(wts); t.autofit = False
            lay = OxmlElement("w:tblLayout"); lay.set(qn("w:type"), "fixed"); t._tbl.tblPr.append(lay)
            for ci in range(nc):
                w = Cm(16 * wts[ci] / tot)
                t.columns[ci].width = w
                for ri in range(len(rows)):
                    t.cell(ri, ci).width = w
            continue
        if L.startswith("TABNOTE: "):
            p = doc.add_paragraph(); add_text(p, L[9:], hl, size=Pt(8.5)); fmt(p, before=2, after=10, line=1.0)
            continue
        if L.startswith("HIGHLIGHT: "):
            p = doc.add_paragraph(); add_text(p, L[11:], True); fmt(p)
            continue
        if L == "REFERENCES":
            for n, k in enumerate(order, 1):
                p = doc.add_paragraph(); add_text(p, f"{n}. {REFS[k]}", marked); fmt(p, after=3, line=1.15)
                p.paragraph_format.left_indent = Cm(0.75); p.paragraph_format.first_line_indent = Cm(-0.75)
            continue
        if L.startswith("- "):   # bullet list (numId 4 of the template)
            p = para(L[2:], hl, after=3, align=WD_ALIGN_PARAGRAPH.JUSTIFY)
            numPr = p._p.get_or_add_pPr().get_or_add_numPr()
            numPr.get_or_add_ilvl().val = 0; numPr.get_or_add_numId().val = 4
            continue
        if re.match(r"^\d+\. ", L):
            p = para(L, hl); p.paragraph_format.left_indent = Cm(0.6); continue
        if L.startswith("**") and L.endswith("**"):
            p = doc.add_paragraph(); add_text(p, L, False); fmt(p, before=8, after=2, keep=True); continue
        p = para(L, hl, align=WD_ALIGN_PARAGRAPH.JUSTIFY)
        # graphical abstract right after the keywords
        if L.startswith("**Keywords:**") and not prefix:
            g = doc.add_paragraph(); add_text(g, "Graphical abstract", False, bold=True); fmt(g, before=8, after=2, keep=True)
            gp = doc.add_paragraph(); fmt(gp, after=8, line=1.0, align=WD_ALIGN_PARAGRAPH.CENTER)
            gp.add_run().add_picture(os.path.join(FIG, "graphical_abstract.png"), width=Cm(16)); no_line_numbers(gp)
    title = next(l[7:] for l in src.split("\n") if l.startswith("TITLE: "))
    cp = doc.core_properties; cp.title = title; cp.author = ""; cp.last_modified_by = ""; cp.comments = ""; cp.subject = ""; cp.keywords = ""
    name = name or ("Manuscript_Revised_SFTR-D-26-05615_" + ("marked" if marked else "clean") + ".docx")
    out = os.path.join(ROOT, name); doc.save(out)
    if prefix == "A":
        return out, f"{main_counts[0]} + {fig_n} appendix", f"{main_counts[1]} + {tab_n} appendix"
    return out, fig_n, tab_n


for m in (True, False):
    order.clear() if False else None
    out, nf, nt = build(m)
    print("wrote", out, f"({nf} figures, {nt} tables, {len(order)} references)")
