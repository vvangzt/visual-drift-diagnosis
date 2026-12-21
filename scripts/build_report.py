# -*- coding: utf-8 -*-
"""Build the VisionDrift stage-1 proposal document (DOCX)."""
import os
from docx import Document
from docx.shared import Pt, Cm, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_LINE_SPACING, WD_TAB_ALIGNMENT
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_ALIGN_VERTICAL
from docx.enum.text import WD_BREAK
from docx.oxml.ns import qn
from docx.oxml import OxmlElement

OUT_DIR = r"D:\视觉大作业\VisionDrift\docs"
OUT_DOCX = os.path.join(OUT_DIR, "VisionDrift_节点1选题报告_文档版.docx")
FIG_ARCH = os.path.join(OUT_DIR, "architecture.png")
os.makedirs(OUT_DIR, exist_ok=True)

NAVY = RGBColor(0x1F, 0x3A, 0x5F)
DARK = RGBColor(0x1A, 0x1A, 0x1A)
GRAY = RGBColor(0x55, 0x5F, 0x68)
LIGHT_GRAY = RGBColor(0x7A, 0x85, 0x8F)

doc = Document()

# ---------- global styles ----------
styles = doc.styles
normal = styles["Normal"]
normal.font.name = "Times New Roman"
normal.font.size = Pt(12)
normal.font.color.rgb = DARK
normal._element.get_or_add_rPr().rFonts.set(qn("w:eastAsia"), "宋体")
normal.paragraph_format.line_spacing = 1.5
normal.paragraph_format.space_before = Pt(0)
normal.paragraph_format.space_after = Pt(0)

body_style = styles.add_style("BodyCN", 1)
body_style.base_style = normal
body_style.font.name = "Times New Roman"
body_style.font.size = Pt(12)
body_style.font.color.rgb = DARK
body_style._element.get_or_add_rPr().rFonts.set(qn("w:eastAsia"), "宋体")
body_style.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
body_style.paragraph_format.first_line_indent = Cm(0.74)
body_style.paragraph_format.line_spacing = 1.5
body_style.paragraph_format.space_before = Pt(0)
body_style.paragraph_format.space_after = Pt(0)

body_noindent = styles.add_style("BodyNoIndent", 1)
body_noindent.base_style = body_style
body_noindent.paragraph_format.first_line_indent = Cm(0)

caption_style = styles.add_style("CaptionCN", 1)
caption_style.base_style = normal
caption_style.font.name = "Times New Roman"
caption_style.font.size = Pt(10.5)
caption_style.font.color.rgb = DARK
caption_style._element.get_or_add_rPr().rFonts.set(qn("w:eastAsia"), "宋体")
caption_style.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER
caption_style.paragraph_format.line_spacing = 1.15
caption_style.paragraph_format.space_before = Pt(3)
caption_style.paragraph_format.space_after = Pt(3)

table_style = styles.add_style("TableText", 1)
table_style.base_style = normal
table_style.font.name = "Times New Roman"
table_style.font.size = Pt(9.5)
table_style.font.color.rgb = DARK
table_style._element.get_or_add_rPr().rFonts.set(qn("w:eastAsia"), "宋体")
table_style.paragraph_format.line_spacing = 1.1
table_style.paragraph_format.space_before = Pt(0)
table_style.paragraph_format.space_after = Pt(0)
table_style.paragraph_format.first_line_indent = Cm(0)

for name, size, before, after, align in [
    ("Heading 1", 16, 12, 6, WD_ALIGN_PARAGRAPH.CENTER),
    ("Heading 2", 15, 10, 4, WD_ALIGN_PARAGRAPH.LEFT),
    ("Heading 3", 14, 8, 3, WD_ALIGN_PARAGRAPH.LEFT),
]:
    st = styles[name]
    st.font.name = "Times New Roman"
    st.font.size = Pt(size)
    st.font.bold = True
    st.font.color.rgb = DARK
    st._element.get_or_add_rPr().rFonts.set(qn("w:eastAsia"), "黑体")
    st.paragraph_format.alignment = align
    st.paragraph_format.space_before = Pt(before)
    st.paragraph_format.space_after = Pt(after)
    st.paragraph_format.line_spacing = 1.5
    st.paragraph_format.keep_with_next = True

# ---------- page setup ----------
cover_section = doc.sections[0]
cover_section.page_width = Cm(21)
cover_section.page_height = Cm(29.7)
cover_section.top_margin = Cm(0)
cover_section.bottom_margin = Cm(0)
cover_section.left_margin = Cm(0)
cover_section.right_margin = Cm(0)

# ---------- helpers ----------
def set_cell_margins(cell, top=40, bottom=40, left=100, right=100):
    tcPr = cell._tc.get_or_add_tcPr()
    tcMar = tcPr.first_child_found_in("w:tcMar")
    if tcMar is None:
        tcMar = OxmlElement("w:tcMar")
        tcPr.append(tcMar)
    for tag, val in (("top", top), ("bottom", bottom), ("left", left), ("right", right)):
        node = tcMar.find(qn("w:" + tag))
        if node is None:
            node = OxmlElement("w:" + tag)
            tcMar.append(node)
        node.set(qn("w:w"), str(val))
        node.set(qn("w:type"), "dxa")

def set_cell_border(cell, **kwargs):
    tc = cell._tc
    tcPr = tc.get_or_add_tcPr()
    tcBorders = tcPr.first_child_found_in("w:tcBorders")
    if tcBorders is None:
        tcBorders = OxmlElement("w:tcBorders")
        tcPr.append(tcBorders)
    for edge in ("top", "left", "bottom", "right", "insideH", "insideV"):
        if edge in kwargs:
            edge_data = kwargs.get(edge)
            tag = "w:{}".format(edge)
            element = tcBorders.find(qn(tag))
            if element is None:
                element = OxmlElement(tag)
                tcBorders.append(element)
            for key in ["sz", "val", "color", "space", "shadow"]:
                if key in edge_data:
                    element.set(qn("w:{}".format(key)), str(edge_data[key]))

def shade_cell(cell, fill):
    tcPr = cell._tc.get_or_add_tcPr()
    shd = tcPr.find(qn("w:shd"))
    if shd is None:
        shd = OxmlElement("w:shd")
        tcPr.append(shd)
    shd.set(qn("w:fill"), fill)
    shd.set(qn("w:val"), "clear")

def set_row_cant_split(row):
    trPr = row._tr.get_or_add_trPr()
    cantSplit = OxmlElement("w:cantSplit")
    trPr.append(cantSplit)

def set_table_header(row):
    trPr = row._tr.get_or_add_trPr()
    tblHeader = OxmlElement("w:tblHeader")
    trPr.append(tblHeader)

def set_table_width(table, width_cm):
    tblPr = table._tbl.tblPr
    tblW = tblPr.find(qn("w:tblW"))
    if tblW is None:
        tblW = OxmlElement("w:tblW")
        tblPr.append(tblW)
    tblW.set(qn("w:w"), str(int(Cm(width_cm).twips)))
    tblW.set(qn("w:type"), "dxa")
    layout = tblPr.find(qn("w:tblLayout"))
    if layout is None:
        layout = OxmlElement("w:tblLayout")
        tblPr.append(layout)
    layout.set(qn("w:type"), "fixed")

def set_table_borders(table):
    tblPr = table._tbl.tblPr
    borders = tblPr.find(qn("w:tblBorders"))
    if borders is None:
        borders = OxmlElement("w:tblBorders")
        tblPr.append(borders)
    for edge in ("top", "bottom"):
        el = OxmlElement("w:" + edge)
        el.set(qn("w:val"), "single")
        el.set(qn("w:sz"), "12")
        el.set(qn("w:space"), "0")
        el.set(qn("w:color"), "000000")
        borders.append(el)
    for edge in ("left", "right", "insideH", "insideV"):
        el = OxmlElement("w:" + edge)
        el.set(qn("w:val"), "none")
        el.set(qn("w:sz"), "0")
        el.set(qn("w:space"), "0")
        el.set(qn("w:color"), "auto")
        borders.append(el)

def body(text, indent=True, bold_prefix=None):
    p = doc.add_paragraph(style="BodyCN" if indent else "BodyNoIndent")
    if bold_prefix:
        r = p.add_run(bold_prefix)
        r.bold = True
        r.font.name = "Times New Roman"
        r.font.size = Pt(12)
        r._element.get_or_add_rPr().rFonts.set(qn("w:eastAsia"), "宋体")
    r = p.add_run(text)
    r.font.name = "Times New Roman"
    r.font.size = Pt(12)
    r._element.get_or_add_rPr().rFonts.set(qn("w:eastAsia"), "宋体")
    return p

def bullet(text, prefix="（1）"):
    p = doc.add_paragraph(style="BodyNoIndent")
    p.paragraph_format.left_indent = Cm(0.74)
    p.paragraph_format.first_line_indent = Cm(0)
    r = p.add_run(prefix + text)
    r.font.name = "Times New Roman"
    r.font.size = Pt(12)
    r._element.get_or_add_rPr().rFonts.set(qn("w:eastAsia"), "宋体")
    return p

def h1(text, page_break=True):
    p = doc.add_heading(text, level=1)
    if page_break:
        p.paragraph_format.page_break_before = True
    return p

def h2(text):
    return doc.add_heading(text, level=2)

def h3(text):
    return doc.add_heading(text, level=3)

def caption(text, above=True):
    p = doc.add_paragraph(style="CaptionCN")
    p.paragraph_format.keep_with_next = above
    r = p.add_run(text)
    r.font.name = "Times New Roman"
    r.font.size = Pt(10.5)
    r._element.get_or_add_rPr().rFonts.set(qn("w:eastAsia"), "宋体")
    return p

def keep_table_together(table):
    """Keep short tables on one page by chaining rows with keep-with-next."""
    rows = table.rows
    for idx, row in enumerate(rows):
        if idx == len(rows) - 1:
            continue
        for cell in row.cells:
            for p in cell.paragraphs:
                p.paragraph_format.keep_with_next = True

def add_table(headers, rows, widths, caption_text=None):
    if caption_text:
        caption(caption_text, above=True)
    table = doc.add_table(rows=1, cols=len(headers))
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = False
    table.allow_autofit = False
    set_table_width(table, sum(widths))
    set_table_borders(table)
    header_row = table.rows[0]
    set_table_header(header_row)
    set_row_cant_split(header_row)
    for i, h in enumerate(headers):
        cell = header_row.cells[i]
        cell.width = Cm(widths[i])
        shade_cell(cell, "EDF1F5")
        set_cell_margins(cell, 50, 50, 80, 80)
        p = cell.paragraphs[0]
        p.style = "TableText"
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        r = p.add_run(h)
        r.bold = True
        r.font.name = "Times New Roman"
        r.font.size = Pt(9.5)
        r._element.get_or_add_rPr().rFonts.set(qn("w:eastAsia"), "宋体")
        set_cell_border(cell, bottom={"val": "single", "sz": 8, "color": "000000", "space": 0})
        cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
    for row_data in rows:
        row = table.add_row()
        set_row_cant_split(row)
        for i, val in enumerate(row_data):
            cell = row.cells[i]
            cell.width = Cm(widths[i])
            set_cell_margins(cell, 45, 45, 80, 80)
            p = cell.paragraphs[0]
            p.style = "TableText"
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT if i != 0 else WD_ALIGN_PARAGRAPH.CENTER
            r = p.add_run(str(val))
            r.font.name = "Times New Roman"
            r.font.size = Pt(9.5)
            r._element.get_or_add_rPr().rFonts.set(qn("w:eastAsia"), "宋体")
            cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
    # table bottom border is set at table level
    keep_table_together(table)
    return table

def add_figure(path, width_cm, caption_text):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(4)
    p.paragraph_format.space_after = Pt(2)
    p.add_run().add_picture(path, width=Cm(width_cm))
    caption(caption_text, above=False)

def add_formula(formula, number):
    p = doc.add_paragraph(style="BodyNoIndent")
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(3)
    p.paragraph_format.space_after = Pt(3)
    p.paragraph_format.tab_stops.add_tab_stop(Cm(15.5), WD_TAB_ALIGNMENT.RIGHT)
    r = p.add_run(formula)
    r.font.name = "Cambria Math"
    r.font.size = Pt(11)
    r._element.get_or_add_rPr().rFonts.set(qn("w:eastAsia"), "宋体")
    r2 = p.add_run("\t(" + number + ")")
    r2.font.name = "Times New Roman"
    r2.font.size = Pt(10.5)
    return p

def add_callout(title, text):
    table = doc.add_table(rows=1, cols=1)
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = False
    table.allow_autofit = False
    set_table_width(table, 15.5)
    cell = table.cell(0, 0)
    cell.width = Cm(15.5)
    shade_cell(cell, "F4F7FB")
    set_cell_margins(cell, 120, 120, 160, 160)
    # remove borders
    tcPr = cell._tc.get_or_add_tcPr()
    tcBorders = OxmlElement("w:tcBorders")
    for edge in ("top", "left", "bottom", "right"):
        el = OxmlElement("w:" + edge)
        el.set(qn("w:val"), "none")
        tcBorders.append(el)
    tcPr.append(tcBorders)
    p = cell.paragraphs[0]
    p.style = "BodyNoIndent"
    r = p.add_run(title)
    r.bold = True
    r.font.name = "Times New Roman"
    r.font.size = Pt(11)
    r.font.color.rgb = NAVY
    r._element.get_or_add_rPr().rFonts.set(qn("w:eastAsia"), "黑体")
    p2 = cell.add_paragraph(style="BodyNoIndent")
    r2 = p2.add_run(text)
    r2.font.name = "Times New Roman"
    r2.font.size = Pt(10.5)
    r2._element.get_or_add_rPr().rFonts.set(qn("w:eastAsia"), "宋体")
    p2.paragraph_format.space_before = Pt(4)
    return table

def add_field(paragraph, instr, placeholder="1"):
    run = paragraph.add_run()
    fldChar = OxmlElement("w:fldChar")
    fldChar.set(qn("w:fldCharType"), "begin")
    instrText = OxmlElement("w:instrText")
    instrText.set(qn("xml:space"), "preserve")
    instrText.text = instr
    fldChar2 = OxmlElement("w:fldChar")
    fldChar2.set(qn("w:fldCharType"), "separate")
    t = OxmlElement("w:t")
    t.text = placeholder
    fldChar3 = OxmlElement("w:fldChar")
    fldChar3.set(qn("w:fldCharType"), "end")
    run._r.append(fldChar)
    run._r.append(instrText)
    run._r.append(fldChar2)
    run._r.append(t)
    run._r.append(fldChar3)

def set_section_page_start(section, start=1):
    sectPr = section._sectPr
    pgNumType = sectPr.find(qn("w:pgNumType"))
    if pgNumType is None:
        pgNumType = OxmlElement("w:pgNumType")
        sectPr.append(pgNumType)
    pgNumType.set(qn("w:start"), str(start))

def add_header_footer(section):
    section.header.is_linked_to_previous = False
    section.footer.is_linked_to_previous = False
    hp = section.header.paragraphs[0]
    hp.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = hp.add_run("VisionDrift · 节点 1 选题报告")
    r.font.name = "Times New Roman"
    r.font.size = Pt(9)
    r.font.color.rgb = GRAY
    r._element.get_or_add_rPr().rFonts.set(qn("w:eastAsia"), "宋体")
    pPr = hp._p.get_or_add_pPr()
    pBdr = OxmlElement("w:pBdr")
    bottom = OxmlElement("w:bottom")
    bottom.set(qn("w:val"), "single")
    bottom.set(qn("w:sz"), "4")
    bottom.set(qn("w:space"), "1")
    bottom.set(qn("w:color"), "BFBFBF")
    pBdr.append(bottom)
    pPr.append(pBdr)
    fp = section.footer.paragraphs[0]
    fp.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r1 = fp.add_run("第 ")
    r1.font.name = "Times New Roman"
    r1.font.size = Pt(9)
    r1.font.color.rgb = GRAY
    add_field(fp, "PAGE \\* arabic \\* MERGEFORMAT", "1")
    r3 = fp.add_run(" 页")
    r3.font.name = "Times New Roman"
    r3.font.size = Pt(9)
    r3.font.color.rgb = GRAY

def add_toc():
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.page_break_before = True
    p.paragraph_format.space_before = Pt(6)
    p.paragraph_format.space_after = Pt(12)
    r = p.add_run("目　录")
    r.font.name = "Times New Roman"
    r.font.size = Pt(16)
    r.bold = True
    r.font.color.rgb = DARK
    r._element.get_or_add_rPr().rFonts.set(qn("w:eastAsia"), "黑体")
    p2 = doc.add_paragraph()
    p2.paragraph_format.first_line_indent = Cm(0)
    run = p2.add_run()
    fldChar = OxmlElement("w:fldChar")
    fldChar.set(qn("w:fldCharType"), "begin")
    instrText = OxmlElement("w:instrText")
    instrText.set(qn("xml:space"), "preserve")
    instrText.text = 'TOC \\o "1-1" \\h \\z \\u'
    fldChar2 = OxmlElement("w:fldChar")
    fldChar2.set(qn("w:fldCharType"), "separate")
    t = OxmlElement("w:t")
    t.text = "右键此处 → 更新域，生成目录"
    fldChar3 = OxmlElement("w:fldChar")
    fldChar3.set(qn("w:fldCharType"), "end")
    run._r.append(fldChar)
    run._r.append(instrText)
    run._r.append(fldChar2)
    run._r.append(t)
    run._r.append(fldChar3)
    note = doc.add_paragraph()
    note.paragraph_format.first_line_indent = Cm(0)
    note.paragraph_format.space_before = Pt(8)
    nr = note.add_run("提示：在 Word 中右键目录 → “更新域” → “更新整个目录”，即可刷新页码。")
    nr.font.name = "Times New Roman"
    nr.font.size = Pt(9)
    nr.italic = True
    nr.font.color.rgb = LIGHT_GRAY
    nr._element.get_or_add_rPr().rFonts.set(qn("w:eastAsia"), "宋体")
    note.add_run().add_break(WD_BREAK.PAGE)

# ---------- cover ----------
cover_table = doc.add_table(rows=1, cols=1)
cover_table.alignment = WD_TABLE_ALIGNMENT.CENTER
cover_table.autofit = False
cover_table.allow_autofit = False
cover_table._tbl.tblPr.append(OxmlElement("w:tblLayout"))
cover_table._tbl.tblPr[-1].set(qn("w:type"), "fixed")
set_table_width(cover_table, 21.0)
cover_row = cover_table.rows[0]
cover_row.height = Cm(29.6)
cover_row._tr.get_or_add_trPr().append(OxmlElement("w:trHeight"))
cover_row._tr.get_or_add_trPr()[-1].set(qn("w:val"), str(int(Cm(29.6).twips)))
cover_row._tr.get_or_add_trPr()[-1].set(qn("w:hRule"), "exact")
cover_cell = cover_table.cell(0, 0)
cover_cell.width = Cm(21.0)
set_cell_margins(cover_cell, 0, 0, 1701, 1417)
tcPr = cover_cell._tc.get_or_add_tcPr()
tcBorders = OxmlElement("w:tcBorders")
for edge in ("top", "left", "bottom", "right"):
    el = OxmlElement("w:" + edge)
    el.set(qn("w:val"), "none")
    tcBorders.append(el)
tcPr.append(tcBorders)

def cover_para(text, size, bold=False, color=DARK, font_cn="宋体", font_en="Times New Roman", space_before=0, space_after=0, italic=False):
    p = cover_cell.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(space_before)
    p.paragraph_format.space_after = Pt(space_after)
    p.paragraph_format.line_spacing = 1.2
    r = p.add_run(text)
    r.bold = bold
    r.italic = italic
    r.font.name = font_en
    r.font.size = Pt(size)
    r.font.color.rgb = color
    r._element.get_or_add_rPr().rFonts.set(qn("w:eastAsia"), font_cn)
    return p

cover_cell.paragraphs[0].paragraph_format.space_before = Cm(3.1)
cover_para("计算机视觉 2026 课程项目", 16, bold=True, color=NAVY, font_cn="黑体", space_after=6)
cover_para("节点 1 选题报告（文档版）", 12, color=GRAY, space_after=30)
cover_para("VisionDrift", 30, bold=True, color=NAVY, font_cn="黑体", space_after=8)
cover_para("面向真实部署漂移的视觉表征失效诊断与预算约束自适应", 17, bold=True, font_cn="黑体", space_after=6)
cover_para("Diagnosing Visual Representation Failure under Deployment Shift and Budget-Constrained Adaptation", 10.5, color=GRAY, italic=True, space_after=40)

meta_rows = [
    ("项目类型", "课程期末项目 · 选题 Proposal"),
    ("课程名称", "计算机视觉"),
    ("团队", "【成员A】 【成员B】 【成员C】"),
    ("日期", "2026 年 10 月"),
    ("版本", "v1.0（文档版）"),
]
meta_table = cover_cell.add_table(rows=len(meta_rows), cols=2)
meta_table.alignment = WD_TABLE_ALIGNMENT.CENTER
meta_table.autofit = False
meta_table.allow_autofit = False
set_table_width(meta_table, 12.0)
for i, (label, value) in enumerate(meta_rows):
    row = meta_table.rows[i]
    set_row_cant_split(row)
    c0, c1 = row.cells
    c0.width = Cm(3.6)
    c1.width = Cm(8.4)
    for c in (c0, c1):
        set_cell_margins(c, 45, 45, 60, 60)
        tcPr = c._tc.get_or_add_tcPr()
        tcBorders = OxmlElement("w:tcBorders")
        for edge in ("top", "left", "right"):
            el = OxmlElement("w:" + edge)
            el.set(qn("w:val"), "none")
            tcBorders.append(el)
        bottom = OxmlElement("w:bottom")
        bottom.set(qn("w:val"), "single" if c is c1 else "none")
        bottom.set(qn("w:sz"), "4")
        bottom.set(qn("w:space"), "0")
        bottom.set(qn("w:color"), "808080")
        tcBorders.append(bottom)
        tcPr.append(tcBorders)
    p0 = c0.paragraphs[0]
    p0.alignment = WD_ALIGN_PARAGRAPH.LEFT
    r0 = p0.add_run(label + "：")
    r0.font.name = "Times New Roman"
    r0.font.size = Pt(12)
    r0.font.color.rgb = DARK
    r0._element.get_or_add_rPr().rFonts.set(qn("w:eastAsia"), "宋体")
    p1 = c1.paragraphs[0]
    p1.alignment = WD_ALIGN_PARAGRAPH.LEFT
    r1 = p1.add_run(value)
    r1.font.name = "Times New Roman"
    r1.font.size = Pt(12)
    r1.font.color.rgb = DARK
    r1._element.get_or_add_rPr().rFonts.set(qn("w:eastAsia"), "宋体")

cover_cell.add_paragraph().paragraph_format.space_before = Pt(30)
cover_para("计算机视觉课程项目 · 2026 秋季", 9.5, color=LIGHT_GRAY, space_after=0)

# ---------- body section ----------
body_section = doc.add_section(WD_SECTION.NEW_PAGE)
body_section.page_width = Cm(21)
body_section.page_height = Cm(29.7)
body_section.top_margin = Cm(2.54)
body_section.bottom_margin = Cm(2.54)
body_section.left_margin = Cm(3.0)
body_section.right_margin = Cm(2.5)
body_section.header_distance = Cm(1.5)
body_section.footer_distance = Cm(1.75)
set_section_page_start(body_section, 1)
add_header_footer(body_section)

# ---------- abstract ----------
doc.add_heading("摘　要", level=1)
body("计算机视觉模型在实验室基准上取得高精度，并不意味着它能在真实部署中持续可靠。摄像头位置、光照、背景、天气和拍摄对象分布一旦变化，模型可能在没有任何报错的情况下“安静地坏掉”。现有部署监控大多只报告准确率、损失或置信度的下降，却无法回答三个关键问题：视觉表征究竟怎样退化、模型注意力是否从目标转移到背景捷径、在极少标注预算下应该优先标注哪些样本。")
body("针对上述问题，本文提出 VisionDrift：一个面向真实部署漂移的视觉表征失效诊断与预算约束自适应框架。该方法以冻结的 DINOv2 视觉特征为基础，首先用窗口 MMD/能量距离与 ADWIN 检测数据流漂移；随后从两个互补的视觉维度诊断失效机理：一是类条件表征几何，包括类条件 MMD、类原型位移、协方差漂移和类间重叠；二是注意力对齐，包括 Grad-CAM/Attention Rollout、前景注意力占比、注意力熵、质心漂移以及遮挡/背景替换 sanity check。在此基础上，框架比较 ATC、温度缩放、kNN 特征距离和混合估计器在无标签条件下的性能估计误差，并用切片感知的主动采样与 Linear Probe/BN/LoRA 适配，在 1%–5% 标注预算下恢复目标域精度，同时监测源域保持能力。")
body("项目以 TerraIncognita 相机陷阱数据为主实验，以 iWildCam 子集为真实流式扩展，以 PACS 作为 MVP 快速验证，以 CIFAR-10-C/ImageNet-C 作为受控压力测试。预期产出包括可复现的代码仓库、交互式诊断 Dashboard、系统性的实验与消融结果，以及一份可答辩的报告。该选题的计算机视觉核心不是“调用 DINOv2 提特征”，而是量化视觉表征在部署漂移下的几何退化与注意力失效，并据此设计数据高效的修复策略；数据科学与大数据技术专业的相关性则体现在流式统计、无标签性能估计、预算约束采样和可视化决策。")
p = doc.add_paragraph(style="BodyNoIndent")
r = p.add_run("关键词：")
r.bold = True
r.font.name = "Times New Roman"
r.font.size = Pt(12)
r._element.get_or_add_rPr().rFonts.set(qn("w:eastAsia"), "黑体")
r2 = p.add_run("视觉表征诊断；域漂移；注意力可解释性；主动学习；数据高效适配")
r2.font.name = "Times New Roman"
r2.font.size = Pt(12)
r2._element.get_or_add_rPr().rFonts.set(qn("w:eastAsia"), "宋体")

# ---------- TOC ----------
add_toc()

# ---------- Chapter 1 ----------
h1("第一章 选题背景与意义", page_break=False)
h2("1.1 选题背景")
body("计算机视觉模型的部署环境通常是开放的：相机可能被移到新的位置，光照会从白天变成夜间，背景会从草地变成雪地，拍摄对象的分布也会随季节、地点和时间变化。这些变化在学术基准中往往被固定下来，却在真实系统中持续发生。模型在源域验证集上的精度可能很高，但到了新场景会出现明显的性能下降，而且这种下降通常不会触发任何异常日志。")
body("更棘手的是，现有监控手段大多停留在“结果层”：看准确率、损失、置信度或人工抽检。它们能告诉团队“模型变差了”，却不能告诉团队“视觉表征怎么坏的、模型在看哪里、应该标注哪些样本”。在没有诊断信息的情况下，团队只能大规模重新标注或盲目重训，成本高、周期长，而且很难判断修复是否真正解决了问题。")
body("基础模型的发展为这个问题提供了新的切入点。DINOv2 等自监督视觉模型提供了强通用特征，使得我们可以在不重新训练主干网络的情况下，对源域和目标域的视觉表征做几何分析；Grad-CAM、Attention Rollout 等可解释性工具使得我们可以观察模型注意力是否发生偏移；主动学习与参数高效微调则使得“用极少标注修复模型”成为可能。将这三条线索接起来，就形成了一个从“发现漂移”到“诊断失效”再到“预算约束修复”的闭环。")
body("本项目的数据与算力条件也支持这一路线：团队可使用 32GB GPU，足以运行 DINOv2 ViT-S/14 与 ViT-B/14 的冻结特征提取、Linear Probe、LoRA 以及 GroundingDINO/SAM 的子集分析；TerraIncognita 与 iWildCam 子集提供了真实相机陷阱场景，PACS 与 CIFAR-10-C 则提供了快速、可控的实验环境。")

h2("1.2 选题意义")
body("从学术角度看，本项目试图把三个通常被分开研究的问题放进同一个闭环：分布漂移检测、视觉表征可解释性、预算约束下的主动适配。现有工作往往只报告“检测到了漂移”或“主动学习比随机采样好”，但很少把“表征几何怎么变”“注意力是否错位”“应该标注哪些视觉切片”连成一条可验证的证据链。VisionDrift 的核心贡献，是用类条件表征几何和注意力对齐指标解释失效机理，并用这些诊断信号指导样本选择。")
body("从应用角度看，相机陷阱、安防监控、边缘视觉等场景都面临“部署后漂移 + 标注昂贵”的组合问题。一个可解释的诊断系统可以帮助团队判断：是整体光照变化导致表征平移，还是背景捷径导致注意力错位；是需要补充夜间样本，还是需要重新校准分类边界。相比“盲目重训”，这种诊断驱动的修复更省标注、更容易解释，也更适合在真实系统中落地。")
body("从专业匹配角度看，本项目同时覆盖计算机视觉与数据科学与大数据技术的核心能力。计算机视觉侧包括视觉表征、域漂移、注意力可解释性和参数高效适配；数据科学侧包括流式窗口统计、分布检验、无标签性能估计、预算约束采样、实验设计与可视化。项目不依赖大规模集群，而是用 Parquet/DuckDB/FAISS 管理嵌入与切片统计，体现“单机可复现的大数据 pipeline”思路。")

h2("1.3 与往年题目的区别")
body("往年题目中已经出现过低光照图像增强、CLIP 跨场景少样本异常检测、YOLO 交通锥改进、3D Gaussian Splatting、视觉 SLAM、VLM-guided 3D 场景理解、视频生成世界模型评测等方向。VisionDrift 与它们的区别不是“换一个数据集再跑一个模型”，而是把问题从“模型侧精度改进”转向“部署后的视觉表征失效诊断与数据高效修复”。")
add_table(
    ["往年方向", "典型做法", "VisionDrift 的差异"],
    [
        ["CLIP 跨场景异常检测", "离线检测异常样本，强调零/少样本适配", "面向部署后的数据流，强调漂移定位、注意力诊断和预算约束修复"],
        ["低光照图像增强", "提升图像可见性，评价 PSNR/SSIM", "不改进图像本身，而是诊断视觉表征和注意力在漂移下的失效"],
        ["YOLO 检测改进", "改结构、改损失、刷 mAP", "不训练新检测器，研究分类表征的几何退化与切片级修复"],
        ["3DGS / SLAM / VLM 3D", "三维重建、定位或场景理解", "二维图像分类的部署漂移诊断，任务与评价体系不同"],
        ["视频生成世界模型评测", "评测生成模型的世界建模能力", "评测判别式视觉模型的失效机理，不涉及生成"],
    ],
    [3.2, 5.6, 6.7],
    "表 1-1  VisionDrift 与往年题目的差异",
)
body("因此，本项目的“创新性”应理解为课程项目层面的新问题设定、新组合与新交付：新问题设定是从“精度下降”转向“视觉失效诊断”；新组合是把表征几何、注意力对齐、无标签估计和切片感知采样接成闭环；新交付是一个可交互的诊断 Dashboard，而不是单一模型或单一指标。")

# ---------- Chapter 2 ----------
h1("第二章 问题定义与研究问题")
h2("2.1 问题定义")
body("设源域有标注数据集为 D_S（N_S 个带标签样本），目标域为无标注图像流 X_T（T 张图像），已部署分类器为 f，允许的标注预算为 B。VisionDrift 的目标不是简单地在目标域上再训练一个模型，而是同时输出以下五类结果：")
bullet("漂移告警时间点 τ：在流式数据中尽早发现分布变化；", "（1）")
bullet("受影响视觉切片 S：例如“夜间红外”“雨雾遮挡”“新背景”等可解释的图像簇；", "（2）")
bullet("无标签性能估计 â：在目标域没有标签时估计当前模型的准确率；", "（3）")
bullet("待标注样本集合 Q：在预算 B 内优先选择最能恢复性能的样本；", "（4）")
bullet("修复后的模型 f′：在目标域恢复精度，同时尽量保持源域能力。", "（5）")
body("问题假设包括：任务是单标签图像分类；漂移主要是协变量漂移（输入分布变化，条件分布相对稳定）；目标域标签延迟或缺失；源域有充足标注；标注预算远小于目标域规模。为控制课程项目范围，本项目不把检测、分割、视频流、实时边缘部署、开放集识别作为主任务，而是把它们放在附录中作为可选扩展。")
h2("2.2 研究问题")
body("围绕上述定义，项目提出四个研究问题：")
bullet("RQ1（CV）：真实部署漂移下，类条件视觉表征如何几何退化？能否用类条件 MMD、类原型位移、协方差漂移和类间重叠量化？", "")
bullet("RQ2（CV）：模型注意力是否从前景目标转移到背景/捷径？注意力错位能否解释嵌入几何解释之外的剩余错误？", "")
bullet("RQ3（数据科学）：在 OOD 过度自信下，ATC、温度缩放、kNN 特征距离和混合估计器谁更可靠？误差边界在哪里？", "")
bullet("RQ4（CV + 主动学习）：切片感知采样能否在 1%–5% 预算下比随机/熵采样更快恢复精度，同时不遗忘源域？", "")
h2("2.3 研究范围与边界")
body("为了在 8–10 周内完成一个完整闭环，项目明确区分“必做”和“可选扩展”。必做部分包括：PACS 上的 MVP、TerraIncognita 主实验、DINOv2 冻结特征、漂移检测、表征几何诊断、注意力诊断、ATC/温度/kNN 性能估计、Linear Probe 修复和 Streamlit Dashboard。可选扩展包括：iWildCam 子集、ImageNet-C 压力测试、LoRA、SAM 分割、CLIP backbone、ViT-B/14、BADGE、Agreement-on-the-Line、开放集和视频流。")
add_callout("范围控制原则", "第 4 周冻结 MVP：PACS + 漂移检测 + 表征几何 + Dashboard。注意力诊断、性能估计、主动适配和 iWildCam 扩展在第 4 周之后逐步叠加。任何新模块都必须能回答一个明确的实验问题，否则不进入主表。")

# ---------- Chapter 3 ----------
h1("第三章 相关工作与研究缺口")
h2("3.1 视觉表征与域漂移")
body("域泛化与域适应研究通常用 PACS、OfficeHome、DomainNet 等基准构造风格或场景差异[3][4]；WILDS 则把真实世界的分布漂移系统化，包括相机陷阱、病理切片、卫星图像等[1]。其中 TerraIncognita 提供不同相机位置下的动物分类数据，iWildCam 提供带时间与相机元数据的野生动物图像流[2]。这些数据与“部署后漂移”的故事高度契合。")
body("在特征层面，DINOv2 通过自监督学习获得强通用视觉表征，冻结特征配合线性分类器即可在多种下游任务上取得有竞争力的结果[6]。CLIP 则提供了图文对齐的视觉表征[19]。本项目选择 DINOv2 作为主特征提取器，原因不是追求某个榜单，而是它的冻结特征足以支撑表征几何分析，且 32GB GPU 可以轻松运行 ViT-S/14 与 ViT-B/14。")
h2("3.2 漂移检测与无标签性能估计")
body("漂移检测的常用做法包括窗口级 MMD、能量距离、KS 检验，以及在线变点检测算法 ADWIN[14][15]。这些方法可以判断“分布变了没有”，但通常不解释“哪里变了”。无标签性能估计方面，ATC 通过源域验证集选择置信度阈值，用目标域超过阈值的比例估计准确率[9]；温度缩放可以缓解置信度校准问题，但在严重 OOD 下未必充分；kNN 特征距离和 Agreement-on-the-Line 则提供了互补信号[20]。")
body("深度模型在 OOD 下“过度自信”是一个已知现象：模型可能给出很高的 softmax 置信度，但预测完全错误。因此，单纯依赖 ATC 的性能估计在强漂移下可能严重高估。本项目不假设某一个估计器永远可靠，而是把“未校准 ATC、温度缩放、kNN 距离、混合估计器”放在同一实验矩阵中比较，并报告各自的适用边界。")
h2("3.3 可解释诊断与预算约束适配")
body("Grad-CAM 通过梯度加权类激活图解释 CNN 的关注区域[7]；Attention Rollout 通过聚合 Transformer 各层注意力解释 ViT 的信息流[8]。这些工具在论文中常被用作定性可视化，但如果不配合定量指标和因果 sanity check，很容易被质疑“只是好看”。本项目把注意力转为可计算的对齐指标：前景注意力占比、注意力熵、质心漂移，以及前景/背景遮挡后的预测翻转率。")
body("在适配侧，主动学习研究提供了熵采样、BADGE、core-set 等策略[12]；测试时适配方法如 TENT 通过熵最小化更新归一化统计量[10]；参数高效微调方法如 LoRA 通过低秩适配器减少可训练参数[11]。但在 1%–5% 的极小预算下，全量微调主干网络容易过拟合和遗忘，Linear Probe 或“Linear Probe + BN/LayerNorm 统计量”往往是更稳的基线。")
h2("3.4 研究缺口")
body("综合上述工作，可以看到三个缺口。第一，漂移检测、失效诊断和修复通常被分开研究：检测论文报告检测延迟，可解释性论文展示热力图，主动学习论文报告采样曲线，但很少把三者接成闭环。第二，视觉归因多为定性展示，缺少与错误率、切片、预算修复相联系的定量指标。第三，主动学习策略通常只考虑不确定性和多样性，忽略了“视觉切片覆盖”和“漂移严重度”，也没有同时报告目标域恢复与源域保持。")
body("VisionDrift 的切入点正是这三个缺口的交集：用类条件表征几何和注意力对齐指标解释失效，用切片感知采样把诊断信号转化为标注决策，用目标恢复 + 源域保持的双指标评价修复效果。")

# ---------- Chapter 4 ----------
h1("第四章 技术路线与系统架构")
h2("4.1 总体架构")
body("VisionDrift 的总体架构如图 4-1 所示。系统从多源图像流开始，先用 DINOv2 提取冻结特征并写入 Parquet/DuckDB/FAISS 管理的嵌入库；M1 在窗口级检测漂移；M2 和 M3 分别从表征几何与注意力两个维度诊断失效；M4 在无标签条件下估计性能；M5 用切片感知采样和参数高效适配修复模型；M6 用 Streamlit 把告警、切片、热力图、预算和恢复曲线呈现出来。")
add_figure(FIG_ARCH, 15.5, "图 4-1  VisionDrift 总体技术路线。橙色边框为 CV 核心模块。")
body("需要强调的是，M2 与 M3 是本项目的 CV 核心，而不是 Dashboard 的附属可视化。M1 回答“什么时候变了”，M2/M3 回答“视觉表征怎么变、模型看哪里变了”，M5 回答“用哪些样本修”。M4 与 M6 分别是数据科学估计与工程呈现。")
add_table(
    ["模块", "输入与核心方法", "输出/指标", "项目定位"],
    [
        ["M0 数据流", "源域/目标域图像 → 域/时间/腐蚀流构造；DINOv2 特征；Parquet/DuckDB", "窗口序列、嵌入库", "数据管道"],
        ["M1 漂移感知", "图像流嵌入 → 窗口 MMD/能量距离 + ADWIN", "检测延迟、FPR", "数据科学"],
        ["M2 表征几何", "源/目标嵌入 → 类条件 MMD、原型位移、协方差、UMAP", "几何退化指标", "CV 核心"],
        ["M3 注意力诊断", "漂移窗口样本 → Grad-CAM/Attention Rollout、前景注意力、遮挡", "注意力错位指标", "CV 核心"],
        ["M4 性能估计", "目标样本 + 模型输出 → ATC、温度缩放、kNN、混合", "MAE/RMSE", "数据科学"],
        ["M5 预算修复", "候选样本 + 预算 → 切片感知采样；Linear Probe/BN/LoRA", "恢复曲线、source retention", "CV + 主动学习"],
        ["M6 系统", "全链路 → Streamlit、DuckDB、Plotly", "Dashboard、2 分钟 Demo", "工程"],
    ],
    [2.7, 7.3, 3.3, 2.2],
    "表 4-1  VisionDrift 模块划分",
)
h2("4.2 M0 数据流与漂移模拟")
body("数据流模块负责把公开数据集组织成“源域训练 + 目标域流式测试”的形式。PACS 用于 MVP，按 photo/art/cartoon/sketch 四个域构造突变漂移；TerraIncognita 用于主实验，按 L100/L38/L43/L46 四个相机位置构造“新摄像头部署”流；CIFAR-10-C 用 severity 1→5 构造渐变腐蚀；iWildCam 子集按相机与时间排序，构造更接近真实部署的时间流。每个窗口默认 256 张图，步长 128，并在附录中报告窗口大小敏感性。")
body("为了提高复现效率，所有图像先经过 DINOv2 提取 CLS 或空间池化特征，写入 Parquet；窗口统计、切片标签和实验指标用 DuckDB 查询；kNN 与近邻检索用 FAISS。这个设计不需要 Spark 集群，但体现了列式存储、向量化聚合和可扩展数据管道的思路，符合数据科学与大数据技术专业的能力要求。")
h2("4.3 M1 漂移感知")
body("M1 在每个窗口内计算源域参考分布与目标窗口分布之间的 MMD 或能量距离，并把窗口级距离序列送入 ADWIN 检测变点。MMD 使用 RBF 核，能量距离作为无核参数的补充；两者都在 DINOv2 嵌入空间计算，而不是原始像素空间，以避免光照、分辨率等低层变化主导检测结果。")
body("阈值不是拍脑袋定的：在源域内部构造“无漂移”验证流，选择满足 FPR ≤ 5% 的阈值，再在目标流上报告检测延迟。基线包括：基于置信度/熵的检测、基于 logits 的 KS 检验、基于原始像素的 MMD。这样可以回答一个关键问题：嵌入空间的漂移检测是否真的比输出层统计更敏感。")
h2("4.4 M2 视觉表征几何诊断（CV 核心）")
body("M2 的目标是回答“视觉表征怎么坏的”。对每个类别 c，计算源域和目标域的特征均值 μ_c^S、μ_c^T，以及源域类内标准差 σ_c^S，定义归一化类原型位移：")
add_formula("PD_c = ||μ_c^T − μ_c^S||₂ / σ_c^S", "4-1")
body("PD_c 越大，说明该类的表征整体偏移越严重。除了原型位移，还计算类条件 MMD、协方差漂移、类间重叠度和 silhouette 变化。类条件 MMD 可以写成：")
add_formula("MMD²(D_S^c, D_T^c) = ||μ_S^c − μ_T^c||² + (E[k(x,x′)] + E[k(y,y′)] − 2E[k(x,y)])", "4-2")
body("其中 k(·,·) 为 RBF 核。为了避免目标域无标签导致的类别不可知，M2 使用源域分类器在目标域的伪标签做分层统计，并明确报告伪标签噪声对结论的影响。所有几何指标都与“该类准确率下降”做相关分析，并用 UMAP 展示源域/目标域类簇的变形。")
body("这一模块的 CV 价值在于：它把“模型掉点”拆成可解释的几何现象——是整体平移、类内方差爆炸，还是类间边界塌缩。答辩时可以先展示 UMAP 和 PD_c 曲线，再指出“哪几类在漂移后与别的类重叠”，这比单纯报告准确率更有视觉说服力。")
h2("4.5 M3 注意力失效诊断（CV 核心）")
body("M3 的目标是回答“模型看哪里变了”。对 ResNet-50 基线使用 Grad-CAM；对 DINOv2 ViT 使用 Attention Rollout（类无关）和线性分类头梯度显著性（类相关），避免只依赖一种可视化。对 TerraIncognita/iWildCam 子集，用 GroundingDINO 检测动物框，SAM 仅在需要精细掩码时使用；对 PACS，则以整图或中心区域作为近似前景。")
body("给定注意力图 a 和前景框 FG，定义前景注意力占比：")
add_formula("A_fg = Σ_{i∈FG} a_i / Σ_i a_i", "4-3")
body("并定义源域到目标域的注意力偏移：")
add_formula("ΔA_fg = A_fg^T − A_fg^S", "4-4")
body("除了 A_fg，还计算注意力熵、注意力质心漂移，以及错误样本与正确样本的 ΔA_fg 差异。为了排除“热力图只是好看”的质疑，M3 做遮挡 sanity check：分别遮挡前景和背景，比较预测翻转率。如果背景遮挡比前景遮挡更容易改变预测，就说明模型在目标域依赖了背景捷径。注意力图不被当作因果解释，而是作为与遮挡实验相互印证的诊断信号。")
add_callout("答辩时的 CV 核心话术", "我们的视觉算法贡献不是“调用 DINOv2 提特征”，而是三件事：用类条件表征几何量化漂移、用 Grad-CAM/Attention Rollout + 前景注意力占比定位失效区域、用遮挡实验验证注意力错位不是视觉噪声。漂移检测和 Dashboard 是载体，不是核心。")
h2("4.6 M4 无标签性能估计")
body("M4 在目标域没有标签时估计当前模型准确率。ATC 的基本形式为：")
add_formula("ATC = E_{x∈X_T}[1(c(x) ≥ t)]", "4-5")
body("其中 c(x) 是置信度，t 是在源域验证集上选择的阈值。为应对 OOD 过度自信，M4 比较四种估计器：未校准 ATC、温度缩放后的 ATC、基于 kNN 特征距离的估计器、以及二者的混合估计器。温度缩放只在源域验证集上拟合温度 T；kNN 距离用目标样本到源域类原型的距离，并用源域验证集做 isotonic regression 映射到准确率；混合估计器用源域验证集学习组合权重。")
body("评价指标为 MAE、RMSE 和 risk-coverage 曲线。预期会出现一个有价值的分歧：温度缩放能缓解中等漂移下的过度自信，但在强 OOD 下仍然高估；kNN 距离在远 OOD 更稳，但近 OOD 可能偏保守；混合估计器整体更平衡。无论结果如何，这个比较本身就是对“ATC 在视觉深度模型上是否可靠”的实证回答。")
h2("4.7 M5 预算约束修复")
body("M5 在预算 B 内选择样本并适配模型。采样分数由四部分组成：不确定性 u(x)、多样性 d(x)、切片覆盖 c(x) 和漂移严重度 r(x)：")
add_formula("s(x) = λ₁u(x) + λ₂d(x) + λ₃c(x) + λ₄r(x)", "4-6")
body("其中 u(x) 用预测熵或 margin 计算；d(x) 用嵌入空间到已选集合的最小距离；c(x) 鼓励覆盖不同视觉切片；r(x) 用样本所在窗口的漂移分数加权。基线包括 Random、Entropy、BADGE/core-set。所有策略在相同预算、相同 epoch、相同 seed 下比较。")
body("适配侧以 Linear Probe 为主：冻结 DINOv2 主干，只训练分类头；可选更新 BN/LayerNorm 统计量；LoRA 只调最后 2–4 个 block，rank 4–8，作为高容量对照；Full Fine-tune 作为“遗忘负面对照”。评价同时报告目标域恢复（Recovery@1/5/10%）与源域保持（Source Retention、Backward Transfer）。预算内部按 80% 训练 / 20% 验证拆分，所有实验跑 3 个 seed，报告 mean±std。")
h2("4.8 M6 系统与可视化")
body("M6 用 Streamlit 构建交互式 Dashboard：左侧播放模拟图像流，右侧显示漂移告警、受影响切片卡片、注意力热力图、性能估计曲线和标注预算滑块。用户可以拖动预算，观察不同采样策略的恢复曲线；也可以点开某个切片，查看代表图、前景注意力占比和错误案例。系统不追求复杂前端，而是把“诊断证据链”讲清楚：从漂移告警到切片定位，再到注意力解释和预算修复。")
body("工程实现上，Dashboard 只读取预计算的 Parquet/DuckDB 指标，避免在演示时现场跑重模型；所有图表用 Plotly 或 Matplotlib 生成；配置文件记录数据版本、backbone、窗口大小、阈值和 seed。这样既保证演示流畅，也保证结果可复现。")

# ---------- Chapter 5 ----------
h1("第五章 实验设计")
h2("5.1 数据集")
body("数据集按“快速验证—主实验—受控压力测试—真实扩展”四层组织。PACS 用于 MVP，TerraIncognita 用于主实验，CIFAR-10-C 用于渐变漂移和校准，ImageNet-C 作为可选强 OOD，iWildCam 子集作为真实时间/相机流扩展。所有数据集仅用于课程研究，遵守原始许可，不发布原始图像，Dashboard 只展示少量样例。")
add_table(
    ["数据集", "角色", "规模/域", "漂移类型", "用途"],
    [
        ["PACS", "MVP", "4 域 × 7 类", "风格漂移", "跑通链路、快速消融"],
        ["TerraIncognita", "主实验", "4 相机位置 × 10 类，约 2.4 万图", "真实地点/背景/光照漂移", "主结果、注意力诊断"],
        ["CIFAR-10-C", "受控", "15 种腐蚀 × 5 个 severity", "渐变腐蚀", "检测器/校准"],
        ["ImageNet-C", "可选压力测试", "15 种腐蚀 × 5 个 severity", "强 OOD", "稳健性补充"],
        ["iWildCam 子集", "扩展", "20 类 × 20 相机，约 2 万图", "时间/相机/昼夜", "真实流式扩展"],
    ],
    [3.0, 2.3, 4.2, 3.2, 2.8],
    "表 5-1  数据集与角色",
)
h2("5.2 Backbone 与基线")
body("主 backbone 为 DINOv2 ViT-S/14 冻结特征 + 线性分类器；32GB GPU 允许我们在扩展实验中切换到 ViT-B/14。对照 backbone 为 ResNet-50，主要用于 Grad-CAM 和传统 CNN 对比；可选 CLIP ViT-B/16，用于验证结论不是 DINOv2 特有。所有 backbone 都在源域训练/拟合，目标域不做全量微调，除非作为负面对照。")
add_table(
    ["类别", "配置", "作用"],
    [
        ["主 backbone", "DINOv2 ViT-S/14 冻结 + Linear Classifier", "主结果；32GB 可扩展到 ViT-B/14"],
        ["对照 backbone", "ResNet-50", "Grad-CAM、传统 CNN 对比"],
        ["可选 backbone", "CLIP ViT-B/16", "验证结论不是 DINOv2 特有"],
        ["漂移检测", "MMD/Energy + ADWIN；Confidence/Entropy；KS", "检测器对比"],
        ["性能估计", "ATC、温度缩放、kNN、isotonic、混合", "估计器对比"],
        ["采样", "Random、Entropy、BADGE/core-set、Slice-aware", "主动学习对比"],
        ["适配", "Linear Probe、+BN/LN、LoRA、Full FT", "遗忘/恢复对比"],
    ],
    [3.0, 7.0, 5.5],
    "表 5-2  Backbone、基线与对照",
)
h2("5.3 流构造与评价协议")
body("流构造分三种：突变漂移（源域 → 目标域直接切换）、渐变漂移（CIFAR-10-C severity 1→5）、混合窗口（同一窗口混多个目标域）。默认窗口 256、步长 128；在附录中报告窗口 128/512 的敏感性。每个数据集至少跑 3 个 seed，主表报告 mean±std；关键比较使用 paired bootstrap 或 Wilcoxon 检验，避免只看均值。")
body("标注预算定义为目标流的 1%、5%、10%；预算内部 80% 用于训练、20% 用于验证。所有采样策略共享同一预算、同一 epoch 上限、同一 early stopping 规则。目标域恢复使用“相对于源域模型与目标域全量微调上界”的归一化指标，源域保持使用源域验证集准确率变化。")
h2("5.4 评价指标")
add_table(
    ["维度", "指标", "说明"],
    [
        ["漂移检测", "Detection Delay、FPR、AUC", "延迟按窗口计；FPR 在无漂移验证流上校准"],
        ["表征几何", "类条件 MMD、PD_c、协方差漂移、silhouette", "与准确率下降做相关"],
        ["注意力", "A_fg、熵、质心漂移、ΔA_fg、遮挡翻转率", "前景框由 GroundingDINO 提供"],
        ["性能估计", "MAE、RMSE、risk-coverage", "估计准确率 vs 真实准确率"],
        ["修复", "Recovery@1/5/10%、Source Retention、BWT", "目标恢复与源域保持"],
        ["效率", "特征提取/训练/推理时间、显存", "32GB GPU 实测"],
    ],
    [3.0, 6.0, 6.5],
    "表 5-3  评价指标",
)
h2("5.5 消融实验")
body("消融围绕“每个模块是否真的有用”设计，而不是堆模块。核心消融包括：校准前后性能估计误差、仅几何 vs 仅注意力 vs 几何+注意力、随机/熵/BADGE/切片感知采样、Linear Probe/+BN/LoRA/Full FT、MMD/Energy/Confidence/KS 检测器、1%/5%/10% 预算，以及 PACS/TerraIncognita/iWildCam 的跨数据集验证。")
add_table(
    ["消融", "变量", "回答的问题"],
    [
        ["校准", "未校准 ATC / 温度缩放 / kNN / 混合", "OOD 过度自信下谁更可靠"],
        ["注意力", "仅几何 / 仅注意力 / 几何+注意力", "注意力是否提供互补解释"],
        ["采样", "Random / Entropy / BADGE / Slice-aware", "切片感知是否更省标注"],
        ["适配", "Linear Probe / +BN/LN / LoRA / Full FT", "小预算下是否遗忘"],
        ["检测器", "MMD / Energy / Confidence / KS", "嵌入漂移检测是否优于输出统计"],
        ["预算", "1% / 5% / 10%", "恢复曲线的边际收益"],
        ["数据集", "PACS / TerraIncognita / iWildCam", "结论是否跨数据集成立"],
    ],
    [2.5, 6.5, 6.5],
    "表 5-4  消融实验矩阵",
)
h2("5.6 预期发现")
body("本项目不预先编造实验结果，而是给出可检验的假设。H1：类原型位移和类间重叠与准确率下降显著相关；注意力错位能解释一部分嵌入几何解释不了的错误，尤其是在背景差异大的 TerraIncognita 地点。H2：未校准 ATC 在严重 OOD 下会高估精度；温度缩放能缓解但不能消除；kNN/混合估计器在远 OOD 更稳，但近 OOD 可能偏保守。H3：切片感知采样在 1%–5% 预算下优于随机/熵采样；Linear Probe 的源域保持明显优于 Full Fine-tune。")
body("如果某个假设不成立，项目仍然完整：负结果本身可以回答“哪种诊断信号在什么条件下无效”，并写进报告的失败分析。课程答辩更看重问题、方法、实验设计和客观分析，而不是一定刷出某个数字。")

# ---------- Chapter 6 ----------
h1("第六章 可行性调研")
h2("6.1 数据可行性")
body("TerraIncognita 规模可控（约 2.4 万图、10 类、4 个相机位置），适合作为主实验；PACS 与 CIFAR-10-C 很小，适合快速迭代；iWildCam 全量较大，因此只使用 20 类 × 20 相机的子集，按需下载，避免存储和 I/O 成为瓶颈。所有数据集都来自公开研究基准，许可与引用方式在报告中注明。")
add_table(
    ["数据集", "规模/获取", "许可/伦理", "角色"],
    [
        ["PACS", "4 域 × 7 类，体积小", "研究用，引用原论文", "MVP"],
        ["TerraIncognita", "4 地点 × 10 类，约 2.4 万图", "WILDS 研究许可", "主实验"],
        ["CIFAR-10-C", "15 腐蚀 × 5 severity", "公开基准", "受控渐变漂移"],
        ["ImageNet-C", "15 腐蚀 × 5 severity", "公开基准", "可选强 OOD"],
        ["iWildCam 子集", "20 类 × 20 相机，约 2 万图", "WILDS 研究许可；仅展示少量样例", "真实流式扩展"],
    ],
    [3.2, 5.0, 3.8, 3.5],
    "表 6-1  数据可行性",
)
h2("6.2 算力可行性")
body("32GB GPU 足以支撑本项目的全部主实验：DINOv2 ViT-S/14 与 ViT-B/14 的冻结特征提取可以批量完成；Linear Probe 只需分钟级；LoRA 只调最后 2–4 个 block，显存压力可控；GroundingDINO/SAM 只对 300–500 张分层样本运行，不需要全量。项目不训练大模型，也不做大规模视频生成，因此算力风险低。")
add_table(
    ["任务", "配置", "预估资源/时间", "备注"],
    [
        ["特征提取", "DINOv2 ViT-S/14，batch 64", "32GB GPU，数十分钟", "TerraIncognita 约 2.4 万图"],
        ["线性探针", "冻结特征 + Logistic Regression", "分钟级", "多 seed"],
        ["注意力诊断", "Grad-CAM/Attention Rollout，300–500 图", "数十分钟", "分层抽样"],
        ["前景框", "GroundingDINO，300–500 图", "数十分钟", "SAM 可选"],
        ["适配", "Linear Probe / LoRA", "小时级", "LoRA 仅最后 2–4 block"],
        ["Dashboard", "Streamlit", "CPU", "读取预计算指标"],
    ],
    [3.0, 5.0, 4.0, 3.5],
    "表 6-2  算力与时间预估",
)
h2("6.3 技术可行性")
body("技术栈均为成熟开源工具：PyTorch/timm 用于 DINOv2 与 ResNet；FAISS 用于近邻检索；River 用于 ADWIN；scikit-learn 用于 isotonic regression 与聚类评估；pytorch-grad-cam 用于 Grad-CAM；GroundingDINO 与 SAM 用于前景框/掩码；DuckDB/Parquet 用于嵌入与窗口统计；Streamlit/Plotly 用于 Dashboard。团队成员具备 Python、PyTorch、数据处理基础，AI agent 可承担脚手架、数据脚本、Dashboard 和报告排版等重复性工作。")
body("复现性方面，所有实验记录 config、seed、数据版本、窗口大小和命令；主表数字必须能从 RESULTS.md 追溯到具体脚本。AI agent 可以加速实现，但不能替代问题定义、实验设计和结果解释；报告中的每个数字都要由团队亲自复核。")
h2("6.4 时间可行性")
body("按 10 周排期，第 4 周冻结 MVP，第 6 周完成主实验的最小闭环，第 8 周完成扩展与消融，第 9–10 周写报告、做 PPT 和录 Demo。课程节点 1（11 月 1 日）只需要选题背景、意义、可行性、预期成果和团队分工；节点 2 前完成技术路线与 MVP；节点 3 前完成主实验和 Dashboard。详细排期见第九章。")
h2("6.5 风险与应对")
body("本项目最大的三个风险正好对应课程评审最关心的三个问题：CV 核心是否被 MLOps 稀释、ATC 在 OOD 下是否过度自信、极小预算微调是否灾难性遗忘。对应的应对措施如下表所示。")
add_table(
    ["风险", "表现", "应对"],
    [
        ["CV 核心被 MLOps 稀释", "老师质疑“视觉算法在哪”", "M2/M3 为核心；量化注意力指标 + 遮挡检验；答辩先讲诊断，再讲系统"],
        ["注意力图不可靠", "热力图好看但不稳定", "Grad-CAM + Attention Rollout 双方法；遮挡 sanity check；报告局限性"],
        ["ATC 过度自信", "严重 OOD 高估精度", "温度缩放/kNN/混合对比；报告失败边界，不承诺解决 OOD 校准"],
        ["灾难性遗忘", "1%–5% 微调后源域掉点", "主方案 Linear Probe；LoRA 可选；报告 Source Retention"],
        ["数据规模/下载", "iWildCam 全量过重", "TerraIncognita 主；iWildCam 子集；按需下载"],
        ["主动学习增益小", "恢复曲线不明显", "诊断仍是核心；报告负结果与适用边界"],
        ["范围膨胀", "模块太多做不完", "第 4 周冻结 MVP；可选扩展放附录"],
    ],
    [4.0, 5.0, 6.5],
    "表 6-3  风险与应对",
)
add_callout("答辩时的三句话", "第一，我们不是只做监控，而是诊断视觉表征怎么坏、注意力去哪了；第二，ATC 在 OOD 下会过度自信，所以我们做校准对比并报告边界；第三，极小预算下我们优先用 Linear Probe，避免把源域能力训丢。")

# ---------- Chapter 7 ----------
h1("第七章 预期成果规划")
h2("7.1 交付物")
body("项目最终交付包括：可复现的代码仓库、交互式 Dashboard、书面报告、答辩 PPT、2–3 分钟 Demo 视频和实验日志。代码仓库按 data/、features/、drift/、diagnosis/、adaptation/、dashboard/、configs/、scripts/ 组织；README 给出环境、数据准备、主表复现命令和结果截图。")
add_table(
    ["交付物", "内容", "验收标准"],
    [
        ["代码仓库", "数据管道、特征提取、漂移检测、诊断、适配、Dashboard", "一键复现主表；README/configs/seeds 齐全"],
        ["Dashboard", "流播放、告警、切片卡片、热图、预算滑块、恢复曲线", "2 分钟 Demo 能讲清故事"],
        ["报告", "问题定义、架构、实验、结果、失败分析", "六章齐全；图表可追溯"],
        ["PPT", "节点 1 与节点 3 两版", "10–12 页；CV 核心突出"],
        ["实验日志", "RESULTS.md、配置、seed、命令", "每个数字可追溯"],
        ["可选", "开源 repo、技术博客", "不影响验收"],
    ],
    [3.0, 7.0, 5.5],
    "表 7-1  交付物与验收标准",
)
h2("7.2 量化目标")
body("以下目标是“验收标准”，不是已得结果；具体阈值会根据 pilot 实验调整，最终报告以真实测量为准。所有目标都围绕“诊断是否有效、修复是否省标注、是否遗忘源域”展开。")
add_table(
    ["维度", "目标（待实验验证）", "说明"],
    [
        ["漂移检测", "延迟 ≤ 2 窗口，FPR ≤ 5%", "在无漂移验证流上校准阈值"],
        ["性能估计", "MAE ≤ 5 个百分点", "对比未校准 ATC"],
        ["修复", "5% 预算恢复 ≥ 60% oracle gap", "oracle gap = 目标域全量微调上界"],
        ["源域保持", "Linear Probe 掉点 ≤ 2 个百分点", "对比 Full Fine-tune"],
        ["注意力诊断", "错误样本的 ΔA_fg 显著大于正确样本（p < 0.05）", "分层抽样 300–500 图"],
        ["采样对比", "Slice-aware 在 1%–5% 预算优于 Random/Entropy", "3 seeds；mean±std"],
    ],
    [3.0, 7.0, 5.5],
    "表 7-2  量化目标与验收标准",
)
h2("7.3 创新点与贡献")
body("本项目的贡献按“CV 优先”排序：")
bullet("视觉表征几何诊断：用类条件 MMD、原型位移、协方差漂移和类间重叠量化漂移，并与准确率下降关联；", "（1）")
bullet("注意力失效诊断：用 Grad-CAM/Attention Rollout、前景注意力占比、熵/质心漂移和遮挡实验，解释嵌入几何之外的错误；", "（2）")
bullet("切片感知的预算约束修复：用视觉切片 + 不确定性 + 多样性 + 漂移严重度选择样本，并同时报告目标恢复与源域保持；", "（3）")
bullet("无标签性能估计的系统比较：比较 ATC、温度缩放、kNN 和混合估计器，明确 OOD 过度自信下的适用边界；", "（4）")
bullet("可交互诊断系统：把告警、切片、热力图、预算和恢复曲线组织成一条可演示的证据链。", "（5）")
body("这五点中，前两点是 CV 核心，第三点是 CV + 主动学习，第四点是数据科学估计，第五点是工程呈现。答辩时先讲前两点，再讲后三点，避免让老师觉得这是一个 MLOps 项目。")
h2("7.4 报告、答辩与演示规划")
body("书面报告按课程要求组织：项目背景、问题定义（含假设与简化）、系统架构/算法框架（含示意图、伪代码/公式）、实验设置（数据集、指标、实现细节、参数）、结果分析（表格、图像、Demo、现象解释）、团队成员贡献。PPT 节点 1 版本按“背景—意义—问题—CV 核心—技术路线—实验设计—可行性—预期成果—团队”组织；节点 3 版本补充主结果、消融、失败案例和现场 Demo。")
body("现场 Demo 控制在 2 分钟：播放一段模拟流 → 出现漂移告警 → 点开切片卡片 → 展示源域/目标域注意力对比 → 拖动预算滑块 → 展示恢复曲线。讲解时先强调“我们诊断了什么”，再强调“我们修回了多少”，避免陷入工具名堆砌。")

# ---------- Chapter 8 ----------
h1("第八章 团队成员与分工")
h2("8.1 团队构成")
body("课程要求每组 2–4 人。本项目按 3 人主力设计，保留第 4 人扩展位；如果实际为 2 人，则合并部分任务并砍掉 LoRA/iWildCam 扩展。团队成员姓名与学号请在提交前替换占位符。")
add_table(
    ["角色", "主要职责", "交付物"],
    [
        ["A · 算法/表征", "数据流、DINOv2 特征、漂移检测、表征几何", "特征库、漂移检测、几何指标"],
        ["B · 可解释/注意力", "Grad-CAM/Attention Rollout、前景框、遮挡实验、切片可视化", "注意力诊断、切片卡片"],
        ["C · 数据科学/系统", "性能估计、主动采样、Linear Probe/LoRA、Dashboard、评测", "估计器、恢复曲线、Dashboard"],
        ["D · 可选", "实验管理、消融、报告、答辩、复现", "实验矩阵、报告/PPT"],
    ],
    [4.0, 6.5, 5.0],
    "表 8-1  团队分工",
)
h2("8.2 分工原则")
body("分工按“模块 + 交付物”而不是“按章节”划分。A 负责从数据到特征到漂移/几何的主链路；B 负责视觉可解释性与切片；C 负责数据科学估计、适配和 Dashboard；D 负责实验管理与答辩材料。每个模块都有明确输入输出，避免出现“一个人写报告、其他人没贡献”的情况。")
body("如果团队只有 2 人，建议 A 负责数据/漂移/几何，B 负责注意力/适配/Dashboard，报告和 PPT 共同完成；如果团队 4 人，D 可以承担实验矩阵、消融、复现和答辩，C 则聚焦性能估计与适配。")
h2("8.3 协作机制与 AI agent 使用规范")
body("团队每周固定一次同步，使用 Git 管理代码、GitHub Issues 管理任务、共享表格管理实验矩阵。每次实验必须记录 config、seed、数据版本、命令和指标，统一写入 RESULTS.md；主表数字由至少一名成员复核。代码合并前做一次简短 review，避免“只有作者能跑”的情况。")
body("AI agent 的使用边界：适合做 repo 脚手架、数据下载/清洗脚本、Dashboard、实验批量运行、日志汇总、报告初稿和代码 review；不适合替代问题定义、实验设计、结果解释和真实性把关。任何 AI 生成的数字都必须回到实验日志核对，禁止把“看起来合理”的结果写进报告。")

# ---------- Chapter 9 ----------
h1("第九章 进度计划")
body("以下按 10 周排期，实际以课程节点为准。第 4 周冻结 MVP 是关键控制点：在此之后只允许增加能回答明确实验问题的模块，不允许无边界扩张。")
add_table(
    ["周次", "工作内容", "里程碑/交付"],
    [
        ["第 1 周", "读论文、数据下载、PACS 源域模型、DINOv2 特征提取", "数据管道跑通"],
        ["第 2 周", "漂移检测 baseline、表征几何指标", "M1/M2 MVP"],
        ["第 3 周", "TerraIncognita 主实验、注意力诊断", "真实数据结果"],
        ["第 4 周", "Dashboard MVP、切片发现", "MVP 冻结"],
        ["第 5 周", "性能估计/校准、主动采样", "估计器对比"],
        ["第 6 周", "Linear Probe/BN/LoRA 适配、消融", "恢复曲线"],
        ["第 7 周", "iWildCam 子集扩展、多数据集验证", "扩展结果"],
        ["第 8 周", "全量消融、失败分析、图表", "主结果表"],
        ["第 9 周", "报告初稿、PPT、Demo 视频", "报告 v1"],
        ["第 10 周", "复现检查、定稿、答辩准备", "最终交付"],
    ],
    [2.0, 8.0, 5.5],
    "表 9-1  10 周进度计划",
)
body("与课程节点的对应关系：节点 1（11 月 1 日）提交选题 Proposal，重点写背景、意义、可行性、预期成果和团队；节点 2（第 11 周）提交相关研究、技术路线和成果形式；节点 3（16–17 周）答辩，展示主结果、消融、失败案例和 Demo；第 18 周提交报告、代码和 PPT。")

# ---------- References ----------
h1("参考文献")
refs = [
    "[1] Koh P W, Sagawa S, Marklund H, et al. WILDS: A Benchmark of in-the-Wild Distribution Shifts[C]//ICML. 2021.",
    "[2] Beery S, Agarwal A, Cole E, et al. The iWildCam 2021 Competition Dataset[J]. arXiv:2105.03494, 2021.",
    "[3] Li D, Yang Y, Song Y Z, et al. Deeper, Broader and Artier Domain Generalization[C]//ICCV. 2017.",
    "[4] Venkateswara H, Eusebio J, Chakraborty S, et al. Deep Hashing Network for Unsupervised Domain Adaptation[C]//CVPR. 2017.",
    "[5] Hendrycks D, Dietterich T. Benchmarking Neural Network Robustness to Common Corruptions and Perturbations[C]//ICLR. 2019.",
    "[6] Oquab M, Darcet T, Moutakanni T, et al. DINOv2: Learning Robust Visual Features without Supervision[J]. TMLR, 2024.",
    "[7] Selvaraju R R, Cogswell M, Das A, et al. Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization[C]//ICCV. 2017.",
    "[8] Abnar S, Zuidema W. Quantifying Attention Flow in Transformers[C]//ACL. 2020.",
    "[9] Garg S, Balakrishnan S, Li Z, et al. Leveraging Unlabeled Data to Predict Out-of-Distribution Performance[C]//ICLR. 2022.",
    "[10] Wang D, Shelhamer E, Liu S, et al. TENT: Fully Test-Time Adaptation by Entropy Minimization[C]//ICLR. 2021.",
    "[11] Hu E J, Shen Y, Wallis P, et al. LoRA: Low-Rank Adaptation of Large Language Models[C]//ICLR. 2022.",
    "[12] Ash J T, Zhang C, Krishnamurthy A, et al. Deep Batch Active Learning by Diverse, Uncertain Gradient Lower Bounds[C]//ICLR. 2020.",
    "[13] Campello R J G B, Moulavi D, Sander J. Density-Based Clustering Based on Hierarchical Density Estimates[C]//PAKDD. 2013.",
    "[14] Bifet A, Gavaldà R. Learning from Time-Changing Data with Adaptive Windowing[C]//SDM. 2007.",
    "[15] Gretton A, Borgwardt K M, Rasch M J, et al. A Kernel Two-Sample Test[J]. JMLR, 2012, 13: 723-773.",
    "[16] Liu S, Zeng Z, Ren T, et al. Grounding DINO: Marrying DINO with Grounded Pre-Training for Open-Set Object Detection[C]//ECCV. 2024.",
    "[17] Kirillov A, Mintun E, Ravi N, et al. Segment Anything[C]//ICCV. 2023.",
    "[18] He K, Zhang X, Ren S, et al. Deep Residual Learning for Image Recognition[C]//CVPR. 2016.",
    "[19] Radford A, Kim J W, Hallacy C, et al. Learning Transferable Visual Models From Natural Language Supervision[C]//ICML. 2021.",
    "[20] Baek C, Jiang Y, Raghunathan A, et al. Agreement-on-the-Line: Predicting the Performance of Neural Networks under Distribution Shift[C]//NeurIPS. 2022.",
]
for ref in refs:
    p = doc.add_paragraph(style="BodyNoIndent")
    p.paragraph_format.left_indent = Cm(0.74)
    p.paragraph_format.first_line_indent = Cm(-0.74)
    p.paragraph_format.line_spacing = 1.25
    p.paragraph_format.space_after = Pt(2)
    r = p.add_run(ref)
    r.font.name = "Times New Roman"
    r.font.size = Pt(10.5)
    r._element.get_or_add_rPr().rFonts.set(qn("w:eastAsia"), "宋体")

# ---------- Appendix A ----------
h1("附录 A  术语表")
add_table(
    ["术语", "含义"],
    [
        ["DINOv2", "自监督视觉基础模型，本项目用作冻结特征提取器。"],
        ["MMD", "最大均值差异，用于比较源域/目标域特征分布。"],
        ["ADWIN", "自适应窗口变点检测算法，用于流式漂移告警。"],
        ["ATC", "Average Thresholded Confidence，用置信度阈值比例估计准确率。"],
        ["TTA", "Test-Time Adaptation，测试时适配。"],
        ["LoRA", "低秩适配器，只训练少量参数。"],
        ["HDBSCAN", "基于密度的层次聚类，用于视觉切片发现。"],
        ["Grad-CAM", "基于梯度的类激活图，用于 CNN 可解释性。"],
        ["Attention Rollout", "聚合 Transformer 各层注意力，用于 ViT 可解释性。"],
        ["Slice", "视觉切片，指具有共同视觉特征的一组样本。"],
        ["Source Retention", "适配后源域准确率保持程度。"],
    ],
    [3.5, 12.0],
    "表 A-1  术语表",
)

# ---------- Appendix B ----------
h1("附录 B  可选扩展与降级方案")
h2("B.1 保留的高价值选项")
body("以下选项不是主表必做，但都保留在代码与实验设计中，按时间和结果逐步启用：iWildCam 子集（真实时间/相机流）、ImageNet-C（强 OOD）、Camelyon17（医学域漂移，可选）、CLIP ViT-B/16（第二 backbone）、DINOv2 ViT-B/14（更大特征）、SAM 精细掩码、LoRA（高容量适配）、BADGE（主动学习基线）、Agreement-on-the-Line（性能估计补充）、开放集识别（扩展问题）、视频流（工程扩展）。")
add_table(
    ["选项", "价值", "触发/降级"],
    [
        ["iWildCam 子集", "真实时间/相机流，增强故事", "磁盘允许则做 20×20 子集；否则只做 TerraIncognita"],
        ["ImageNet-C", "强 OOD 压力测试", "32GB GPU 与时间允许则做；否则用 CIFAR-10-C"],
        ["Camelyon17", "医学域漂移", "仅作为附录讨论，不进入主表"],
        ["CLIP ViT-B/16", "验证结论不是 DINOv2 特有", "时间允许则做 1 组对照"],
        ["DINOv2 ViT-B/14", "更强特征", "32GB 足够；先 ViT-S/14 再扩展"],
        ["SAM", "精细前景掩码", "GroundingDINO 框不够时启用"],
        ["LoRA", "高容量适配对照", "Linear Probe 稳定后再加"],
        ["BADGE", "主动学习强基线", "主表至少保留 Random/Entropy/BADGE"],
        ["Agreement-on-the-Line", "性能估计补充", "作为 M4 的扩展对照"],
        ["开放集/视频流", "问题扩展", "不进入主表，放未来工作"],
    ],
    [3.5, 6.5, 5.5],
    "表 B-1  可选扩展与触发条件",
)
h2("B.2 MVP、主实验与扩展的分层")
body("MVP（第 4 周）：PACS + DINOv2 ViT-S/14 + MMD/ADWIN + 表征几何 + Dashboard。主实验（第 6–8 周）：TerraIncognita + 注意力诊断 + ATC/温度/kNN + Linear Probe + 切片感知采样。扩展（第 7–8 周）：iWildCam 子集、ImageNet-C、LoRA、CLIP/ViT-B/14。这个分层保证即使扩展没做完，主实验仍然完整。")
h2("B.3 降级方案")
body("如果时间不足：砍掉 iWildCam、ImageNet-C、LoRA、SAM，保留 PACS + TerraIncognita + 几何 + 注意力 + Linear Probe + Dashboard。如果注意力图不稳定：以遮挡实验为主，热力图只做辅助展示，并在报告中明确“注意力不是因果解释”。如果 ATC 严重失真：把它作为负结果写进报告，重点报告 kNN/混合估计器的边界。如果主动学习增益不明显：把重点放回诊断，报告“切片感知采样在什么条件下无效”。")
h2("B.4 数据许可与展示伦理")
body("所有数据集仅用于课程研究，遵守原始许可与引用要求；不重新分发原始图像；Dashboard 与报告只展示少量样例，并对可能出现的个人信息进行遮挡或模糊处理。iWildCam 相机陷阱图像可能包含人类活动，展示时优先选择动物主体清晰的样例，避免不必要的隐私暴露。")

# ---------- settings: update fields on open ----------
settings = doc.settings.element
updateFields = OxmlElement("w:updateFields")
updateFields.set(qn("w:val"), "true")
settings.append(updateFields)

doc.save(OUT_DOCX)
print(OUT_DOCX)
