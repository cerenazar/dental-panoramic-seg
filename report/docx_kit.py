"""Small python-docx helpers for the report: Turkish A4 layout, OMML equations, tables, numbered citations."""
from __future__ import annotations

import re
from pathlib import Path

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

M = "http://schemas.openxmlformats.org/officeDocument/2006/math"
FONT = "Times New Roman"


# --- equations: tiny OMML builders, each returns an XML string -------------------------------------
def t(s, plain=False):
    s = s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    sty = '<m:rPr><m:sty m:val="p"/></m:rPr>' if plain else ""
    return (f'<m:r>{sty}<w:rPr><w:rFonts w:ascii="Cambria Math" w:hAnsi="Cambria Math"/></w:rPr>'
            f'<m:t xml:space="preserve">{s}</m:t></m:r>')
def frac(a, b): return f"<m:f><m:num>{a}</m:num><m:den>{b}</m:den></m:f>"
def sub(a, b): return f"<m:sSub><m:e>{a}</m:e><m:sub>{b}</m:sub></m:sSub>"
def sup(a, b): return f"<m:sSup><m:e>{a}</m:e><m:sup>{b}</m:sup></m:sSup>"
def par(a): return f"<m:d><m:e>{a}</m:e></m:d>"
def total(idx, body):
    return (f'<m:nary><m:naryPr><m:chr m:val="∑"/><m:limLoc m:val="undOvr"/><m:supHide m:val="1"/></m:naryPr>'
            f"<m:sub>{idx}</m:sub><m:sup/><m:e>{body}</m:e></m:nary>")


class Report:
    def __init__(self, refs: dict[str, str]):
        self.doc, self.refs, self.cited = Document(), refs, []
        self.n = {"Şekil": 0, "Çizelge": 0, "eq": 0}
        d = self.doc
        s = d.sections[0]
        s.page_width, s.page_height = Cm(21), Cm(29.7)
        s.left_margin = s.right_margin = s.top_margin = s.bottom_margin = Cm(2.5)
        for name, size, before, after in (("Normal", 11.5, 0, 6), ("Heading 1", 15, 18, 8), ("Heading 2", 12.5, 12, 5),
                                          ("Title", 20, 0, 10), ("Caption", 10, 4, 12)):
            st = d.styles[name]
            st.font.name, st.font.size, st.font.color.rgb = FONT, Pt(size), RGBColor(0x19, 0x19, 0x19)
            rf = st.element.get_or_add_rPr().get_or_add_rFonts()
            for a in list(rf.attrib):
                if "Theme" in a or "theme" in a:
                    del rf.attrib[a]
            for a in ("w:ascii", "w:hAnsi", "w:cs", "w:eastAsia"):
                rf.set(qn(a), FONT)
            st.paragraph_format.space_before, st.paragraph_format.space_after = Pt(before), Pt(after)
        d.styles["Normal"].paragraph_format.line_spacing = 1.15
        d.styles["Caption"].font.bold = False
        lang = OxmlElement("w:lang"); lang.set(qn("w:val"), "tr-TR")
        d.styles["Normal"].element.get_or_add_rPr().append(lang)
        pb = d.styles["Title"].element.pPr.find(qn("w:pBdr"))
        if pb is not None:
            d.styles["Title"].element.pPr.remove(pb)
        self._page_number(s.footer.paragraphs[0])

    def _page_number(self, p):
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        for kind, text in (("begin", None), (None, "PAGE"), ("end", None)):
            r = p.add_run()._r
            el = OxmlElement("w:fldChar" if kind else "w:instrText")
            if kind: el.set(qn("w:fldCharType"), kind)
            else: el.text = text
            r.append(el)

    def _cite(self, m):
        nums = []
        for k in m.group(1).split(","):
            k = k.strip().lstrip("@")
            if k not in self.refs: raise KeyError(k)
            if k not in self.cited: self.cited.append(k)
            nums.append(self.cited.index(k) + 1)
        return "[" + ", ".join(map(str, sorted(nums))) + "]"

    def rich(self, p, text, size=None):
        text = re.sub(r"\[(@[^\]]+)\]", self._cite, text)
        for part in re.split(r"(\*\*.+?\*\*|_[^_\s][^_]*_(?!\w)|`.+?`)", text):
            if not part: continue
            if part.startswith("**"): r = p.add_run(part[2:-2]); r.bold = True
            elif part.startswith("`"): r = p.add_run(part[1:-1]); r.font.name = "Courier New"; r.font.size = Pt(10)
            elif part.startswith("_") and part.endswith("_"): r = p.add_run(part[1:-1]); r.italic = True
            else: r = p.add_run(part)
            if size: r.font.size = Pt(size)
        return p

    def h1(self, s): self.doc.add_heading(s, 1)
    def h2(self, s): self.doc.add_heading(s, 2)
    def p(self, s, align=WD_ALIGN_PARAGRAPH.JUSTIFY):
        p = self.rich(self.doc.add_paragraph(), s); p.alignment = align; return p
    def bullets(self, items, style="List Bullet"):
        for i in items: self.rich(self.doc.add_paragraph(style=style), i).paragraph_format.space_after = Pt(3)

    def eq(self, body: str):
        """Centred equation with a right-aligned number, laid out with tab stops."""
        self.n["eq"] += 1
        p = self.doc.add_paragraph(); p.paragraph_format.space_after = Pt(8)
        p.paragraph_format.tab_stops.add_tab_stop(Cm(8), 1); p.paragraph_format.tab_stops.add_tab_stop(Cm(16), 2)
        p.add_run("\t")
        p._p.append(parse_xml(f'<m:oMath xmlns:m="{M}" xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">{body}</m:oMath>'))
        p.add_run(f"\t({self.n['eq']})")

    def _caption(self, kind, text):
        self.n[kind] += 1
        p = self.doc.add_paragraph(style="Caption"); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.add_run(f"{kind} {self.n[kind]}. ").bold = True
        self.rich(p, text); return p

    def figure(self, path: Path, caption: str, width_cm=15.5):
        p = self.doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.keep_with_next = True; p.paragraph_format.space_after = Pt(2)
        p.add_run().add_picture(str(path), width=Cm(width_cm))
        plain = re.sub(r"\[@[^\]]+\]|[*`]", "", caption)
        p._p.xpath(".//wp:docPr")[0].set("descr", plain)
        self._caption("Şekil", caption)

    def table(self, caption, header, rows, widths_cm, bold_rows=(), left_cols=(0,), size=9.5):
        c = self._caption("Çizelge", caption); c.paragraph_format.keep_with_next = True; c.paragraph_format.space_after = Pt(3)
        tb = self.doc.add_table(rows=0, cols=len(header)); tb.alignment = WD_TABLE_ALIGNMENT.CENTER; tb.autofit = False
        for col, w in zip(tb.columns, widths_cm): col.width = Cm(w)
        for i, row in enumerate([header, *rows]):
            tr = tb.add_row()
            cant = OxmlElement("w:cantSplit"); tr._tr.get_or_add_trPr().append(cant)
            if i == 0: tr._tr.trPr.append(OxmlElement("w:tblHeader"))
            for j, (cell, val) in enumerate(zip(tr.cells, row)):
                cell.width = Cm(widths_cm[j]); p = cell.paragraphs[0]
                p.paragraph_format.space_after = p.paragraph_format.space_before = Pt(2); p.paragraph_format.line_spacing = 1
                p.alignment = WD_ALIGN_PARAGRAPH.LEFT if j in left_cols else WD_ALIGN_PARAGRAPH.CENTER
                p.paragraph_format.keep_with_next = i < len(rows)
                self.rich(p, f"**{val}**" if (i == 0 or i - 1 in bold_rows) and val else str(val), size)
                edges = {"top": 8, "bottom": 6} if i == 0 else ({"bottom": 8} if i == len(rows) else {})
                b = OxmlElement("w:tcBorders")
                for e, sz in edges.items():
                    x = OxmlElement(f"w:{e}")
                    for k, v in (("val", "single"), ("sz", str(sz)), ("color", "444444")): x.set(qn(f"w:{k}"), v)
                    b.append(x)
                cell._tc.get_or_add_tcPr().append(b)
        self.doc.add_paragraph().paragraph_format.space_after = Pt(2)

    def references(self):
        for i, k in enumerate(self.cited, 1):
            p = self.rich(self.doc.add_paragraph(), f"[{i}]\t{self.refs[k]}")
            p.paragraph_format.left_indent, p.paragraph_format.first_line_indent = Cm(1), Cm(-1)
            p.paragraph_format.space_after = Pt(4)
        unused = set(self.refs) - set(self.cited)
        if unused: print("uncited references dropped:", unused)
