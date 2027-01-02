"""Small python-docx helpers shared by make_arch_doc.py and make_functional_doc.py.

Everything is Times New Roman (the college templates use it). The templates have no Heading or
Table Grid styles of their own, so headings are formatted paragraphs (with an outline level, so Word's
navigation pane still lists them) and table borders are set directly.
"""

from __future__ import annotations

from pathlib import Path

from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

FONT = "Times New Roman"
PENDING = "[PENDING – run notebooks/colab_run.ipynb]"
ROOT = Path(__file__).resolve().parents[3]
FIG = ROOT / "docs" / "review1" / "figures"


def _font(run, size=12, bold=None, italic=None, colour=None):
    run.font.name = FONT
    run._element.get_or_add_rPr().get_or_add_rFonts().set(qn("w:eastAsia"), FONT)
    run.font.size = Pt(size)
    if bold is not None:
        run.bold = bold
    if italic is not None:
        run.italic = italic
    if colour:
        run.font.color.rgb = RGBColor.from_string(colour)
    return run


def clear_body_after(doc, keep: int):
    """Delete every body paragraph and table after the first ``keep`` paragraphs (keeps sectPr)."""
    body = doc.element.body
    kept = [p._element for p in doc.paragraphs[:keep]]
    for child in list(body):
        if child.tag == qn("w:sectPr") or child in kept:
            continue
        body.remove(child)


def heading(doc, text, level=1):
    size = {1: 14, 2: 12, 3: 12}[level]
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(12 if level == 1 else 8)
    p.paragraph_format.space_after = Pt(4)
    p.paragraph_format.keep_with_next = True
    _font(p.add_run(text), size, bold=True, italic=(level == 3))
    ppr = p._p.get_or_add_pPr()
    ol = OxmlElement("w:outlineLvl")
    ol.set(qn("w:val"), str(level - 1))
    ppr.append(ol)
    return p


def para(doc, text="", size=12, bold=False, italic=False, align=None, after=6, style=None):
    """A paragraph. ``text`` may contain **bold** spans."""
    p = doc.add_paragraph(style=style)
    p.paragraph_format.space_after = Pt(after)
    p.paragraph_format.line_spacing = 1.15
    if align == "center":
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    elif align == "justify":
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    parts = text.split("**")
    for i, part in enumerate(parts):
        if part:
            _font(p.add_run(part), size, bold=bold or (i % 2 == 1), italic=italic)
    return p


def bullets(doc, items, size=12):
    for it in items:
        p = para(doc, "", size=size, after=2, style="List Paragraph")
        p.paragraph_format.left_indent = Cm(0.9)
        p.paragraph_format.first_line_indent = Cm(-0.5)
        parts = ("•\t" + it).split("**")
        for i, part in enumerate(parts):
            if part:
                _font(p.add_run(part), size, bold=(i % 2 == 1))
        p.paragraph_format.tab_stops.add_tab_stop(Cm(0.9))


def numbered(doc, items, size=12):
    for n, it in enumerate(items, 1):
        p = para(doc, "", size=size, after=2, style="List Paragraph")
        p.paragraph_format.left_indent = Cm(0.9)
        p.paragraph_format.first_line_indent = Cm(-0.6)
        parts = (f"{n}.\t" + it).split("**")
        for i, part in enumerate(parts):
            if part:
                _font(p.add_run(part), size, bold=(i % 2 == 1))
        p.paragraph_format.tab_stops.add_tab_stop(Cm(0.9))


def _borders(table):
    tbl_pr = table._tbl.tblPr
    b = OxmlElement("w:tblBorders")
    for edge in ("top", "left", "bottom", "right", "insideH", "insideV"):
        e = OxmlElement(f"w:{edge}")
        e.set(qn("w:val"), "single")
        e.set(qn("w:sz"), "4")
        e.set(qn("w:space"), "0")
        e.set(qn("w:color"), "808080")
        b.append(e)
    tbl_pr.append(b)


def _shade(cell, fill):
    tc_pr = cell._tc.get_or_add_tcPr()
    s = OxmlElement("w:shd")
    s.set(qn("w:val"), "clear")
    s.set(qn("w:color"), "auto")
    s.set(qn("w:fill"), fill)
    tc_pr.append(s)


def table(doc, header, rows, widths=None, size=10, highlight_rows=(), caption=None):
    """A bordered table with a shaded header row. Cell text may contain **bold** spans."""
    if caption:
        cp = para(doc, caption, size=11, bold=True, after=3)
        cp.paragraph_format.keep_with_next = True
    t = doc.add_table(rows=1, cols=len(header))
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    _borders(t)
    for c, h in zip(t.rows[0].cells, header):
        c.text = ""
        _font(c.paragraphs[0].add_run(h), size, bold=True)
        _shade(c, "D9E1F2")
    for r_i, row in enumerate(rows):
        cells = t.add_row().cells
        for c, v in zip(cells, row):
            c.text = ""
            parts = str(v).split("**")
            for i, part in enumerate(parts):
                if part:
                    _font(c.paragraphs[0].add_run(part), size, bold=(i % 2 == 1))
            if r_i in highlight_rows:
                _shade(c, "E2EFDA")
    for row in t.rows:                     # never split a row across pages
        cs = OxmlElement("w:cantSplit")
        row._tr.get_or_add_trPr().append(cs)
    if len(t.rows) <= 15:                  # keep short tables on one page
        for row in t.rows[:-1]:
            for c in row.cells:
                for p in c.paragraphs:
                    p.paragraph_format.keep_with_next = True
    # repeat header row on each page
    trpr = t.rows[0]._tr.get_or_add_trPr()
    h = OxmlElement("w:tblHeader")
    h.set(qn("w:val"), "true")
    trpr.append(h)
    if widths:
        for row in t.rows:
            for c, w in zip(row.cells, widths):
                c.width = Cm(w)
    doc.add_paragraph().paragraph_format.space_after = Pt(2)
    return t


def figure(doc, name, caption, width_cm=16.0):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.keep_with_next = True
    path = Path(name) if Path(name).is_absolute() else FIG / name   # figures/ or any file, e.g. results/
    p.add_run().add_picture(str(path), width=Cm(width_cm))
    c = para(doc, caption, size=10, italic=True, align="center", after=8)
    return c


def page_numbers(doc, left_text):
    """Footer: left text, right 'Page N'."""
    sec = doc.sections[0]
    fp = sec.footer.paragraphs[0]
    fp.text = ""
    _font(fp.add_run(left_text + "\tPage "), 9, colour="595959")
    run = fp.add_run()
    for tag, val in (("begin", None), (None, "PAGE"), ("end", None)):
        if tag:
            e = OxmlElement("w:fldChar")
            e.set(qn("w:fldCharType"), tag)
        else:
            e = OxmlElement("w:instrText")
            e.set(qn("xml:space"), "preserve")
            e.text = val
        run._r.append(e)
    _font(run, 9, colour="595959")
    width = sec.page_width - sec.left_margin - sec.right_margin
    fp.paragraph_format.tab_stops.add_tab_stop(width, alignment=2)  # right


def title_block(doc, lines):
    """Lines under the template title: (text, size, bold)."""
    for text, size, bold in lines:
        p = para(doc, text, size=size, bold=bold, align="center", after=2)
    doc.paragraphs[-1].paragraph_format.space_after = Pt(12)
