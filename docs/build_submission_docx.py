"""Build ACI-formatted Word files from the doc's Markdown export.

ACI formatting (Author Instructions, Jan 2024): Times New Roman 12 pt, double-spaced,
1-inch margins; AMA references with superscript citation numbers.
Added for reviewers: page numbers and continuous line numbers in the manuscript.
[RUN] placeholders are highlighted yellow so none can be missed before submission.
"""
import re
import subprocess
from pathlib import Path

from docx import Document
from docx.enum.text import WD_COLOR_INDEX, WD_LINE_SPACING
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt

HERE = Path(__file__).parent
SRC, OUT = HERE / "src", HERE / "out"
OUT.mkdir(exist_ok=True)
FIG1 = Path("/home/claude/results/figure1_architecture.png")

SUP = str.maketrans("⁰¹²³⁴⁵⁶⁷⁸⁹⁻", "0123456789–")
SUP_RUN = re.compile(r"[⁰¹²³⁴⁵⁶⁷⁸⁹⁻]+(?:,[⁰¹²³⁴⁵⁶⁷⁸⁹⁻]+)*")


def prep_manuscript(md: str) -> str:
    md = re.sub(r"^Anonymized manuscript for double-blind review.*\n", "", md, flags=re.M)
    md = re.sub(r"^&#91;image: Figure 1\..*$", f"![]({FIG1})", md, flags=re.M)
    # MCQ options on separate lines (in case an export joins them)
    md = re.sub(r" (?=[b-d]\. [A-Z])", "\n\n", md)
    return md


def superscripts(md: str) -> str:
    return SUP_RUN.sub(lambda m: "^" + m.group(0).translate(SUP) + "^", md)


def reference_docx() -> Path:
    ref = OUT / "_reference.docx"
    subprocess.run(["pandoc", "-o", str(ref), "--print-default-data-file", "reference.docx"], check=True)
    return ref


def set_font(style, size=12, bold=None, italic=None):
    style.font.name = "Times New Roman"
    style.font.size = Pt(size)
    style.font.color.rgb = None
    rpr = style.element.get_or_add_rPr()
    rfonts = rpr.find(qn("w:rFonts"))
    if rfonts is None:
        rfonts = OxmlElement("w:rFonts")
        rpr.append(rfonts)
    for a in ("w:ascii", "w:hAnsi", "w:cs", "w:eastAsia"):
        rfonts.set(qn(a), "Times New Roman")
    for a in ("w:asciiTheme", "w:hAnsiTheme", "w:cstheme", "w:eastAsiaTheme"):
        if rfonts.get(qn(a)) is not None:
            del rfonts.attrib[qn(a)]
    if bold is not None:
        style.font.bold = bold
    if italic is not None:
        style.font.italic = italic


def page_number_footer(section):
    p = section.footer.paragraphs[0]
    p.alignment = 1
    for kind, text in (("begin", None), (None, "PAGE"), ("end", None)):
        r = p.add_run()
        if kind:
            fc = OxmlElement("w:fldChar")
            fc.set(qn("w:fldCharType"), kind)
            r._r.append(fc)
        else:
            it = OxmlElement("w:instrText")
            it.set(qn("xml:space"), "preserve")
            it.text = text
            r._r.append(it)
        r.font.name, r.font.size = "Times New Roman", Pt(12)


def line_numbers(section):
    ln = OxmlElement("w:lnNumType")
    ln.set(qn("w:countBy"), "1")
    ln.set(qn("w:restart"), "continuous")
    ln.set(qn("w:distance"), "360")
    section._sectPr.append(ln)


def format_docx(path: Path, numbered_lines: bool, highlight: bool = True):
    doc = Document(path)
    for s in doc.sections:
        s.page_width, s.page_height = Inches(8.5), Inches(11)
        for side in ("left_margin", "right_margin", "top_margin", "bottom_margin"):
            setattr(s, side, Inches(1))
        page_number_footer(s)
        if numbered_lines:
            line_numbers(s)
    st = {x.name.lower(): x for x in doc.styles if x.name}
    for name in ("Normal", "Body Text", "First Paragraph", "Compact", "Block Text", "Bibliography",
                 "Abstract", "Date", "Author", "Subtitle", "Caption", "Image Caption", "Table Caption"):
        if name.lower() in st:
            set_font(st[name.lower()], 12)
            pf = st[name.lower()].paragraph_format
            pf.line_spacing_rule = WD_LINE_SPACING.DOUBLE
            pf.space_before, pf.space_after = Pt(0), Pt(0)
            pf.first_line_indent = None
    for name, size in (("Title", 14), ("Heading 1", 14), ("Heading 2", 12), ("Heading 3", 12)):
        if name.lower() in st:
            set_font(st[name.lower()], size, bold=True, italic=(name == "Heading 3"))
            pf = st[name.lower()].paragraph_format
            pf.line_spacing_rule = WD_LINE_SPACING.DOUBLE
            pf.space_before, pf.space_after = Pt(12), Pt(0)
            pf.keep_with_next = True
    if "block text" in st:
        st["block text"].paragraph_format.left_indent = Inches(0.4)
    # tables: single-spaced 10 pt so wide tables stay legible; header row bold; borders
    for t in doc.tables:
        tblPr = t._tbl.tblPr
        borders = OxmlElement("w:tblBorders")
        for edge in ("top", "bottom", "insideH"):
            e = OxmlElement(f"w:{edge}")
            e.set(qn("w:val"), "single")
            e.set(qn("w:sz"), "4")
            e.set(qn("w:color"), "000000")
            borders.append(e)
        tblPr.append(borders)
        for ri, row in enumerate(t.rows):
            for cell in row.cells:
                for p in cell.paragraphs:
                    p.paragraph_format.line_spacing_rule = WD_LINE_SPACING.SINGLE
                    p.paragraph_format.space_after = Pt(2)
                    for r in p.runs:
                        r.font.name, r.font.size = "Times New Roman", Pt(10)
                        if ri == 0:
                            r.font.bold = True
    # captions stay on the page of their table or figure
    for p in doc.paragraphs:
        if re.match(r"(Table|Figure) \d+\.", p.text):
            p.paragraph_format.keep_with_next = True
    # column widths proportional to content (first column never cramped)
    from docx.shared import Emu
    total = Inches(6.5)
    for t in doc.tables:
        ncol = len(t.columns)
        need = []
        for j in range(ncol):
            texts = [t.cell(i, j).text for i in range(len(t.rows))]
            longest_word = max((len(w) for x in texts for w in x.split()), default=4)
            need.append(max(longest_word + 1, min(max(len(x) for x in texts), 38) * 0.55, 7))
        need[0] = max(need[0], 14 if ncol > 4 else need[0])
        tblW = t._tbl.tblPr.find(qn("w:tblW"))
        if tblW is not None:
            tblW.set(qn("w:type"), "dxa"); tblW.set(qn("w:w"), str(int(total / 635)))
        grid = t._tbl.tblGrid.findall(qn("w:gridCol"))
        for j, n in enumerate(need):
            w = Emu(int(total * n / sum(need)))
            if j < len(grid):
                grid[j].set(qn("w:w"), str(int(w / 635)))
            for i in range(len(t.rows)):
                t.cell(i, j).width = w
        trPr = t.rows[0]._tr.get_or_add_trPr()
        hdr = OxmlElement("w:tblHeader"); hdr.set(qn("w:val"), "true"); trPr.append(hdr)
        layout = OxmlElement("w:tblLayout"); layout.set(qn("w:type"), "fixed")
        t._tbl.tblPr.append(layout)
    # highlight placeholders and notes to resolve before submission
    def mark(paragraphs):
        for p in paragraphs:
            if ("[RUN" in p.text or "[To " in p.text or ("XXX" in p.text and "[" in p.text)
                    or "(not read in full)" in p.text or "confirm against" in p.text or "Entries marked" in p.text):
                for r in p.runs:
                    r.font.highlight_color = WD_COLOR_INDEX.YELLOW
    if highlight:
        mark(doc.paragraphs)
        for t in doc.tables:
            for row in t.rows:
                for cell in row.cells:
                    mark(cell.paragraphs)
    # images: fit page width
    for shape in doc.inline_shapes:
        ratio = shape.height / shape.width
        shape.width = Inches(6.5)
        shape.height = int(Inches(6.5) * ratio)
    # schema order of table properties, margin attributes, numbering ids (strict-validator clean)
    ORDER = ["tblStyle", "tblpPr", "tblOverlap", "bidiVisual", "tblStyleRowBandSize", "tblStyleColBandSize", "tblW",
             "jc", "tblCellSpacing", "tblInd", "tblBorders", "shd", "tblLayout", "tblCellMar", "tblLook",
             "tblCaption", "tblDescription"]
    for t in doc.tables:
        pr = t._tbl.tblPr
        kids = list(pr)
        kids.sort(key=lambda e: ORDER.index(e.tag.split("}")[1]) if e.tag.split("}")[1] in ORDER else 99)
        for k in kids:
            pr.remove(k)
        for k in kids:
            pr.append(k)
    for sct in doc.sections:
        sct.header_distance, sct.footer_distance, sct.gutter = Inches(0.5), Inches(0.5), Inches(0)
    numbering = doc.part.numbering_part.element if doc.part._rels and any(
        r.reltype.endswith("/numbering") for r in doc.part.rels.values()) else None
    if numbering is not None:
        for el in numbering.iter(qn("w:nsid")):
            v = el.get(qn("w:val"))
            el.set(qn("w:val"), v.rjust(8, "0")[-8:])
    doc.save(path)


def build(md_text: str, name: str, numbered: bool, highlight: bool = True):
    src = OUT / f"_{name}.md"
    src.write_text(md_text)
    out = OUT / f"{name}.docx"
    subprocess.run(["pandoc", str(src), "-f", "markdown+superscript-tex_math_dollars", "-o", str(out),
                    "--reference-doc", str(REF)], check=True)
    format_docx(out, numbered, highlight)
    src.unlink()
    return out


REF = reference_docx()
ms = superscripts(prep_manuscript((SRC / "manuscript.md").read_text()))
print(build(ms, "ACI_Final_Manuscript", numbered=True))
print(build((SRC / "title_page.md").read_text(), "ACI_Title_Page", numbered=False))
print(build((SRC / "cover_letter.md").read_text(), "ACI_Cover_Letter", numbered=False))
if (SRC / "audit_report.md").exists():
    print(build((SRC / "audit_report.md").read_text(), "ACI_Final_Audit_Report", numbered=False, highlight=False))
REF.unlink()
