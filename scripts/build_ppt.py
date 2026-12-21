# -*- coding: utf-8 -*-
"""Build the VisionDrift stage-1 academic-style proposal deck."""
import os
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.enum.shapes import MSO_SHAPE, MSO_CONNECTOR
from pptx.enum.dml import MSO_LINE_DASH_STYLE
from pptx.chart.data import CategoryChartData
from pptx.enum.chart import XL_CHART_TYPE, XL_LEGEND_POSITION
from pptx.oxml.ns import qn
from pptx.oxml.xmlchemy import OxmlElement
from PIL import Image

OUT = r"D:\视觉大作业\VisionDrift\docs\VisionDrift_节点1选题汇报.pptx"
CONCEPT = r"D:\视觉大作业\VisionDrift\docs\concept_diagnosis.png"
ARCH = r"D:\视觉大作业\VisionDrift\docs\architecture_slide.png"

# ---------- palette ----------
NAVY = RGBColor(0x14, 0x21, 0x3D)
NAVY_DARK = RGBColor(0x0E, 0x17, 0x29)
TEAL = RGBColor(0x2A, 0x9D, 0x8F)
ORANGE = RGBColor(0xE7, 0x6F, 0x51)
TEXT = RGBColor(0x1A, 0x1A, 0x1A)
MUTED = RGBColor(0x5B, 0x67, 0x70)
LIGHT = RGBColor(0xD9, 0xE0, 0xE8)
PALE = RGBColor(0xF5, 0xF7, 0xFA)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
PURPLE = RGBColor(0x6D, 0x59, 0x7A)
GREEN = RGBColor(0x4F, 0x77, 0x2D)
BLUE = RGBColor(0x1F, 0x6F, 0xB2)

CN = "微软雅黑"
EN = "Times New Roman"
SERIF = "Georgia"

prs = Presentation()
prs.slide_width = Inches(13.333)
prs.slide_height = Inches(7.5)
BLANK = prs.slide_layouts[6]

# ---------- helpers ----------
def set_run(run, size=14, color=TEXT, bold=False, italic=False, font_cn=CN, font_en=EN):
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.italic = italic
    run.font.color.rgb = color
    run.font.name = font_en
    rPr = run._r.get_or_add_rPr()
    ea = rPr.find(qn("a:ea"))
    if ea is None:
        ea = OxmlElement("a:ea")
        rPr.append(ea)
    ea.set("typeface", font_cn)

def add_text(slide, text, x, y, w, h, size=14, color=TEXT, bold=False, italic=False,
             font_cn=CN, font_en=EN, align=PP_ALIGN.LEFT, valign=MSO_ANCHOR.TOP,
             line_spacing=1.1, margins=(0, 0, 0, 0)):
    box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = box.text_frame
    tf.word_wrap = True
    tf.auto_size = None
    tf.margin_left = Inches(margins[0])
    tf.margin_right = Inches(margins[1])
    tf.margin_top = Inches(margins[2])
    tf.margin_bottom = Inches(margins[3])
    tf.vertical_anchor = valign
    p = tf.paragraphs[0]
    p.alignment = align
    p.line_spacing = line_spacing
    r = p.add_run()
    r.text = text
    set_run(r, size, color, bold, italic, font_cn, font_en)
    return box

def add_rich(slide, parts, x, y, w, h, size=14, color=TEXT, align=PP_ALIGN.LEFT,
             valign=MSO_ANCHOR.TOP, line_spacing=1.1):
    """parts: list of (text, dict overrides)"""
    box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = box.text_frame
    tf.word_wrap = True
    tf.auto_size = None
    tf.margin_left = 0
    tf.margin_right = 0
    tf.margin_top = 0
    tf.margin_bottom = 0
    tf.vertical_anchor = valign
    p = tf.paragraphs[0]
    p.alignment = align
    p.line_spacing = line_spacing
    for text, opts in parts:
        r = p.add_run()
        r.text = text
        set_run(r, opts.get("size", size), opts.get("color", color),
                opts.get("bold", False), opts.get("italic", False),
                opts.get("font_cn", CN), opts.get("font_en", EN))
    return box

def kill_style(shp):
    for style in shp._element.findall(qn("p:style")):
        shp._element.remove(style)

def kill_effects(shp):
    try:
        spPr = shp._element.spPr
        for el in spPr.findall(qn("a:effectLst")):
            spPr.remove(el)
        spPr.append(OxmlElement("a:effectLst"))
    except Exception:
        pass

def add_rect(slide, x, y, w, h, fill=None, line=None, line_width=0.75,
             shape=MSO_SHAPE.RECTANGLE, radius=None):
    shp = slide.shapes.add_shape(shape, Inches(x), Inches(y), Inches(w), Inches(h))
    shp.shadow.inherit = False
    kill_style(shp)
    kill_effects(shp)
    if fill is None:
        shp.fill.background()
    else:
        shp.fill.solid()
        shp.fill.fore_color.rgb = fill
    if line is None:
        shp.line.fill.background()
    else:
        shp.line.color.rgb = line
        shp.line.width = Pt(line_width)
    if radius is not None and shape == MSO_SHAPE.ROUNDED_RECTANGLE:
        try:
            shp.adjustments[0] = radius
        except Exception:
            pass
    return shp

def add_line(slide, x1, y1, x2, y2, color=MUTED, width=0.75, dash=None, arrow=False):
    conn = slide.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Inches(x1), Inches(y1), Inches(x2), Inches(y2))
    conn.shadow.inherit = False
    kill_style(conn)
    kill_effects(conn)
    conn.line.color.rgb = color
    conn.line.width = Pt(width)
    if dash:
        conn.line.dash_style = dash
    if arrow:
        ln = conn.line._get_or_add_ln()
        tail = OxmlElement("a:tailEnd")
        tail.set("type", "triangle")
        tail.set("w", "med")
        tail.set("len", "med")
        ln.append(tail)
    return conn

def add_header(slide, section, title, page):
    add_rect(slide, 0.6, 0.40, 0.075, 0.075, fill=TEAL, line=None)
    add_text(slide, section, 0.76, 0.34, 5.2, 0.22, size=9.5, color=TEAL, bold=True)
    add_text(slide, title, 0.6, 0.58, 12.1, 0.46, size=26, color=NAVY, bold=True)
    add_line(slide, 0.6, 1.02, 12.73, 1.02, color=LIGHT, width=0.75)
    add_text(slide, "VisionDrift · 计算机视觉 2026 · 节点 1 选题 Proposal",
             0.6, 7.16, 8.0, 0.18, size=7.8, color=MUTED)
    add_text(slide, str(page), 12.1, 7.16, 0.6, 0.18, size=7.8, color=MUTED, align=PP_ALIGN.RIGHT)

def add_notes(slide, text):
    slide.notes_slide.notes_text_frame.text = text

def add_bullet(slide, x, y, w, text, size=11, color=TEXT, bullet_color=TEAL, bold_lead=None, lead_color=None):
    add_rect(slide, x, y + 0.07, 0.055, 0.055, fill=bullet_color, line=None)
    if bold_lead:
        parts = [(bold_lead, {"bold": True, "color": lead_color or color}), (text, {"color": color})]
        return add_rich(slide, parts, x + 0.17, y - 0.02, w - 0.17, 0.38, size=size)
    return add_text(slide, text, x + 0.17, y - 0.02, w - 0.17, 0.38, size=size, color=color)

def add_image_fit(slide, path, x, y, w, h, border=False):
    im = Image.open(path)
    iw, ih = im.size
    scale = min(w / iw, h / ih)
    nw, nh = iw * scale, ih * scale
    pic = slide.shapes.add_picture(path, Inches(x + (w - nw) / 2), Inches(y + (h - nh) / 2), width=Inches(nw))
    if border:
        pic.line.color.rgb = LIGHT
        pic.line.width = Pt(0.75)
    return pic

def set_cell_border(cell, color=None, width=0.75, sides=("B",)):
    tcPr = cell._tc.get_or_add_tcPr()
    for side in ["L", "R", "T", "B"]:
        tag = "a:ln" + side
        for el in tcPr.findall(qn(tag)):
            tcPr.remove(el)
        ln = OxmlElement(tag)
        if side in sides and color is not None:
            ln.set("w", str(int(width * 12700)))
            fill = OxmlElement("a:solidFill")
            srgb = OxmlElement("a:srgbClr")
            srgb.set("val", str(color))
            fill.append(srgb)
            ln.append(fill)
            dash = OxmlElement("a:prstDash")
            dash.set("val", "solid")
            ln.append(dash)
        else:
            ln.append(OxmlElement("a:noFill"))
        tcPr.append(ln)

def add_table(slide, rows, cols, x, y, w, h, col_widths, row_heights=None):
    shp = slide.shapes.add_table(rows, cols, Inches(x), Inches(y), Inches(w), Inches(h))
    table = shp.table
    # remove default table style, then use a plain "No Style, No Grid" base
    tblPr = table._tbl.tblPr
    for el in tblPr.findall(qn("a:tableStyleId")):
        tblPr.remove(el)
    style_id = OxmlElement("a:tableStyleId")
    style_id.text = "{2D5ABB26-0587-4C30-8999-92F81FD0307C}"
    tblPr.append(style_id)
    for i, cw in enumerate(col_widths):
        table.columns[i].width = Inches(cw)
    if row_heights:
        for i, rh in enumerate(row_heights):
            table.rows[i].height = Inches(rh)
    return table

def style_cell(cell, text, size=9.5, color=TEXT, bold=False, fill=WHITE,
               align=PP_ALIGN.LEFT, border_color=LIGHT, border_sides=("B",)):
    cell.fill.solid()
    cell.fill.fore_color.rgb = fill
    cell.margin_left = Inches(0.05)
    cell.margin_right = Inches(0.05)
    cell.margin_top = Inches(0.03)
    cell.margin_bottom = Inches(0.03)
    cell.vertical_anchor = MSO_ANCHOR.MIDDLE
    tf = cell.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.alignment = align
    p.line_spacing = 1.0
    r = p.add_run()
    r.text = text
    set_run(r, size, color, bold)
    set_cell_border(cell, border_color, 0.75, border_sides)

# ---------- slide 1: cover ----------
s = prs.slides.add_slide(BLANK)
s.background.fill.solid()
s.background.fill.fore_color.rgb = NAVY_DARK
add_rect(s, 0.7, 0.62, 0.095, 0.095, fill=ORANGE, line=None)
add_text(s, "计算机视觉 2026 · 节点 1 选题 Proposal", 0.9, 0.56, 7.0, 0.24, size=10.5, color=RGBColor(0xC9, 0xD6, 0xE3), bold=True)
add_text(s, "VisionDrift", 0.7, 1.55, 8.0, 1.0, size=54, color=WHITE, bold=True, font_en=SERIF)
add_text(s, "面向真实部署漂移的视觉表征失效诊断", 0.72, 2.62, 10.5, 0.55, size=25, color=WHITE, bold=True)
add_text(s, "与预算约束自适应", 0.72, 3.16, 10.5, 0.55, size=25, color=WHITE, bold=True)
add_text(s, "Diagnosing Visual Representation Failure under Deployment Shift and Budget-Constrained Adaptation",
         0.74, 3.92, 11.8, 0.35, size=10.5, color=RGBColor(0xB8, 0xC6, 0xD6), italic=True)
add_line(s, 0.72, 4.72, 12.55, 4.72, color=RGBColor(0x35, 0x4A, 0x66), width=0.75)
add_text(s, "团队： 【成员A】 · 【成员B】 · 【成员C】", 0.72, 5.05, 6.8, 0.3, size=11.5, color=RGBColor(0xD5, 0xDF, 0xE8))
add_text(s, "2026.10", 11.3, 5.05, 1.2, 0.3, size=11.5, color=RGBColor(0xD5, 0xDF, 0xE8), align=PP_ALIGN.RIGHT)
add_text(s, "表征几何  ·  注意力失效  ·  预算修复", 0.72, 6.42, 8.0, 0.3, size=10.5, color=TEAL, bold=True)
add_notes(s, "开场只讲三件事：这是计算机视觉课程项目；我们研究部署后的视觉表征失效；我们不是再训练一个检测器，而是诊断 + 修复闭环。")

# ---------- slide 2: background ----------
s = prs.slides.add_slide(BLANK)
s.background.fill.solid(); s.background.fill.fore_color.rgb = WHITE
add_header(s, "01 / 选题背景", "部署后的视觉模型，会安静地坏掉", 2)
add_text(s, "摄像头换位置、光照变化、背景变化——模型不会报错，只会悄悄掉点。",
         0.6, 1.28, 6.0, 0.85, size=18, color=NAVY, bold=True, line_spacing=1.18)
rows = [
    ("01", "场景漂移：", "地点、昼夜、天气、背景都可能变化"),
    ("02", "监控盲区：", "只看准确率/损失，不知道表征怎么坏"),
    ("03", "标注昂贵：", "目标域标签稀缺，不能全量重标"),
]
for i, (num, lead, desc) in enumerate(rows):
    y = 2.48 + i * 0.92
    add_line(s, 0.6, y - 0.12, 6.1, y - 0.12, color=LIGHT, width=0.6)
    add_text(s, num, 0.62, y + 0.02, 0.55, 0.35, size=21, color=ORANGE, bold=True, font_en=SERIF)
    add_rich(s, [(lead, {"bold": True, "color": NAVY}), (desc, {"color": TEXT})],
             1.25, y + 0.03, 4.8, 0.38, size=12.5)

# chart
chart_data = CategoryChartData()
chart_data.categories = ["W1", "W2", "W3", "W4", "W5", "W6", "W7", "W8", "W9", "W10", "W11", "W12"]
chart_data.add_series("准确率", (0.92, 0.92, 0.91, 0.92, 0.91, 0.74, 0.70, 0.67, 0.65, 0.63, 0.61, 0.60))
chart = s.shapes.add_chart(XL_CHART_TYPE.LINE, Inches(6.95), Inches(1.30), Inches(5.75), Inches(4.55), chart_data).chart
chart.has_legend = False
chart.has_title = True
chart.chart_title.text_frame.text = "示意：部署后准确率在漂移点后下降"
for p in chart.chart_title.text_frame.paragraphs:
    for r in p.runs:
        set_run(r, 10.5, NAVY, True)
chart.font.name = EN
chart.font.size = Pt(8.5)
chart.font.color.rgb = MUTED
plot = chart.plots[0]
plot.has_data_labels = False
plot.series[0].smooth = False
plot.series[0].format.line.color.rgb = NAVY
plot.series[0].format.line.width = Pt(2.4)
va = chart.value_axis
va.minimum_scale = 0.5
va.maximum_scale = 1.0
va.major_unit = 0.1
va.has_major_gridlines = True
va.major_gridlines.format.line.color.rgb = RGBColor(0xEE, 0xF1, 0xF4)
va.format.line.color.rgb = LIGHT
va.tick_labels.font.size = Pt(8)
va.tick_labels.font.color.rgb = MUTED
va.has_title = True
va.axis_title.text_frame.text = "准确率"
for p in va.axis_title.text_frame.paragraphs:
    for r in p.runs:
        set_run(r, 8.5, MUTED)
ca = chart.category_axis
ca.format.line.color.rgb = LIGHT
ca.tick_labels.font.size = Pt(8)
ca.tick_labels.font.color.rgb = MUTED
ca.has_title = True
ca.axis_title.text_frame.text = "部署后窗口"
for p in ca.axis_title.text_frame.paragraphs:
    for r in p.runs:
        set_run(r, 8.5, MUTED)
add_line(s, 9.52, 1.94, 9.52, 5.10, color=ORANGE, width=1.0, dash=MSO_LINE_DASH_STYLE.DASH)
add_text(s, "漂移发生", 9.60, 1.86, 0.9, 0.2, size=7.8, color=ORANGE, bold=True)
add_text(s, "示意数据，非实验结果", 10.90, 5.42, 1.7, 0.2, size=7.2, color=MUTED, align=PP_ALIGN.RIGHT)

add_rect(s, 0.6, 6.30, 12.12, 0.58, fill=PALE, line=None)
add_text(s, "问题不是掉点本身，而是我们说不清为什么掉、该标什么。",
         0.8, 6.40, 11.7, 0.3, size=12.5, color=NAVY, bold=True)
add_notes(s, "先让听众进入部署现场：模型不会报错，只会悄悄掉点。右侧曲线只是示意，用来强调漂移点；真正的问题是监控只看到结果，不知道机理。")

# ---------- slide 3: significance ----------
s = prs.slides.add_slide(BLANK)
s.background.fill.solid(); s.background.fill.fore_color.rgb = WHITE
add_header(s, "02 / 选题意义", "从结果层监控，走向视觉失效诊断", 3)
add_rect(s, 0.6, 1.25, 5.7, 3.55, fill=RGBColor(0xF1, 0xF3, 0xF6), line=LIGHT, line_width=0.75)
add_text(s, "常规监控", 0.9, 1.45, 4.0, 0.35, size=17, color=NAVY, bold=True)
add_text(s, "结果层", 0.9, 1.86, 2.0, 0.22, size=9, color=MUTED, bold=True)
for i, t in enumerate(["准确率 / 损失下降", "不知道哪类表征坏了", "只能全量重标或盲目重训"]):
    add_bullet(s, 0.9, 2.30 + i * 0.72, 4.9, t, size=13, color=TEXT, bullet_color=MUTED)

add_rect(s, 7.0, 1.25, 5.7, 3.55, fill=RGBColor(0xFD, 0xF0, 0xEC), line=ORANGE, line_width=1.25)
add_text(s, "VisionDrift", 7.3, 1.45, 4.0, 0.35, size=17, color=NAVY, bold=True)
add_text(s, "机理层", 7.3, 1.86, 2.0, 0.22, size=9, color=ORANGE, bold=True)
for i, t in enumerate(["表征几何：类簇怎么漂移", "注意力：模型看哪里变了", "修复：1%–5% 预算怎么标"]):
    add_bullet(s, 7.3, 2.30 + i * 0.72, 4.9, t, size=13, color=TEXT, bullet_color=ORANGE)
add_line(s, 6.42, 3.02, 6.92, 3.02, color=ORANGE, width=1.4, arrow=True)

add_line(s, 0.6, 5.18, 12.73, 5.18, color=LIGHT, width=0.75)
cols = [
    ("学术", "连接漂移检测、可解释性与主动适配", 0.6),
    ("应用", "相机陷阱、监控、边缘视觉；降低标注成本", 4.55),
    ("专业", "CV + 数据科学：流式统计 + 预算采样", 8.5),
]
for label, text, x in cols:
    add_text(s, label, x, 5.38, 1.0, 0.25, size=9, color=TEAL, bold=True)
    add_text(s, text, x, 5.66, 3.8, 0.62, size=11.2, color=TEXT, line_spacing=1.12)
add_text(s, "不是再改一个检测模型，而是诊断 + 修复闭环。",
         0.6, 6.82, 8.0, 0.25, size=10.5, color=MUTED, italic=True)
add_notes(s, "这一页回答选题意义：学术上把三条线接起来，应用上降低标注成本，专业上同时覆盖 CV 和数据科学。强调不是模型侧刷点。")

# ---------- slide 4: problem definition ----------
s = prs.slides.add_slide(BLANK)
s.background.fill.solid(); s.background.fill.fore_color.rgb = WHITE
add_header(s, "03 / 问题定义", "给定无标签流与有限预算，输出什么？", 4)
add_text(s, "输入", 0.7, 1.18, 1.0, 0.2, size=9, color=TEAL, bold=True)
inputs = [
    ("源域 D_S", "有标签", 0.7, 1.45),
    ("目标流 X_T", "无标签", 2.25, 1.45),
    ("模型 f", "已部署", 0.7, 2.22),
    ("预算 B", "1%–5%", 2.25, 2.22),
]
for title, sub, x, y in inputs:
    add_rect(s, x, y, 1.42, 0.64, fill=PALE, line=LIGHT, line_width=0.6)
    add_text(s, title, x + 0.08, y + 0.07, 1.25, 0.22, size=9.2, color=NAVY, bold=True)
    add_text(s, sub, x + 0.08, y + 0.31, 1.25, 0.2, size=8.2, color=MUTED)
add_line(s, 3.75, 2.16, 4.40, 2.16, color=ORANGE, width=1.4, arrow=True)

add_rect(s, 4.48, 1.62, 3.05, 1.38, fill=NAVY, line=None)
add_text(s, "VisionDrift", 4.65, 1.82, 2.7, 0.4, size=20, color=WHITE, bold=True, font_en=SERIF)
add_text(s, "诊断 + 预算修复", 4.65, 2.28, 2.7, 0.25, size=9.5, color=RGBColor(0xC9, 0xD6, 0xE3))
add_line(s, 7.62, 2.16, 8.22, 2.16, color=ORANGE, width=1.4, arrow=True)

add_text(s, "输出", 8.28, 1.18, 1.0, 0.2, size=9, color=TEAL, bold=True)
outputs = ["漂移告警 τ", "受影响切片 S", "无标签性能估计 â", "待标注样本 Q", "修复模型 f′"]
for i, t in enumerate(outputs):
    y = 1.45 + i * 0.47
    add_rect(s, 8.28, y + 0.08, 0.055, 0.055, fill=ORANGE, line=None)
    add_text(s, t, 8.46, y, 4.1, 0.24, size=10.5, color=TEXT)

rqs = [
    ("RQ1 · CV", "类条件表征如何几何退化？", "指标：PD_c · 类条件 MMD", 0.6, 4.02, ORANGE),
    ("RQ2 · CV", "注意力是否从前景转向背景？", "指标：A_fg · ΔA_fg · 遮挡翻转率", 6.78, 4.02, ORANGE),
    ("RQ3 · 数据科学", "OOD 过度自信下，哪种估计器可靠？", "指标：MAE / RMSE", 0.6, 5.38, TEAL),
    ("RQ4 · CV + AL", "1%–5% 预算下能否恢复且不遗忘？", "指标：Recovery@1/5/10% · Source Retention", 6.78, 5.38, TEAL),
]
for label, q, metric, x, y, c in rqs:
    add_rect(s, x, y, 5.9, 1.14, fill=WHITE, line=LIGHT, line_width=0.7)
    add_text(s, label, x + 0.18, y + 0.14, 2.4, 0.22, size=8.8, color=c, bold=True)
    add_text(s, q, x + 0.18, y + 0.43, 5.5, 0.55, size=11.2, color=NAVY, bold=True, line_spacing=1.1)
    add_text(s, metric, x + 0.18, y + 0.90, 5.5, 0.20, size=8.5, color=MUTED)
add_text(s, "范围：单标签分类 · 协变量漂移 · 公开数据 · 不碰检测/分割/实时边缘",
         0.6, 6.82, 9.0, 0.22, size=9, color=MUTED)
add_notes(s, "定义输入输出和四个 RQ。强调问题被收窄到单标签分类和协变量漂移，保证一个人 + AI agent 可完成。")

# ---------- slide 5: CV core ----------
s = prs.slides.add_slide(BLANK)
s.background.fill.solid(); s.background.fill.fore_color.rgb = WHITE
add_header(s, "04 / CV 核心", "视觉算法贡献：表征几何 + 注意力失效", 5)
add_image_fit(s, CONCEPT, 0.52, 1.10, 12.25, 4.90)
add_rect(s, 0.6, 6.22, 12.12, 0.56, fill=PALE, line=None)
add_text(s, "热力图不是解释；A_fg、ΔA_fg 与遮挡翻转率才是可检验的诊断。",
         0.8, 6.32, 11.5, 0.3, size=11.5, color=NAVY, bold=True)
add_notes(s, "这是全场的 CV 核心。左侧讲类簇漂移和重叠，右侧讲注意力从主体转向背景。强调这不是调用 DINOv2 提特征，而是量化失效机理。")

# ---------- slide 6: architecture ----------
s = prs.slides.add_slide(BLANK)
s.background.fill.solid(); s.background.fill.fore_color.rgb = WHITE
add_header(s, "05 / 技术路线", "六模块闭环：从漂移感知到预算修复", 6)
add_image_fit(s, ARCH, 1.25, 1.08, 10.85, 5.95)
add_text(s, "橙色 = CV 核心", 11.05, 0.68, 1.6, 0.22, size=9, color=ORANGE, bold=True, align=PP_ALIGN.RIGHT)
add_notes(s, "按 M0–M6 讲一遍闭环：数据流 → 漂移感知 → 视觉诊断 → 性能估计 → 预算修复 → Dashboard。橙色 M2/M3 是 CV 核心，其余是支撑。")

# ---------- slide 7: experiment design ----------
s = prs.slides.add_slide(BLANK)
s.background.fill.solid(); s.background.fill.fore_color.rgb = WHITE
add_header(s, "06 / 实验设计", "四层数据 + 双指标评价 + 可解释消融", 7)
table = add_table(s, 6, 4, 0.6, 1.25, 7.55, 3.35,
                  [1.55, 0.85, 3.05, 2.10], [0.45, 0.55, 0.55, 0.55, 0.55, 0.55])
headers = ["数据集", "角色", "规模 / 漂移", "用途"]
for j, h in enumerate(headers):
    style_cell(table.cell(0, j), h, size=9.2, color=WHITE, bold=True, fill=NAVY,
               align=PP_ALIGN.CENTER, border_color=NAVY, border_sides=("T", "B"))
data = [
    ("TerraIncognita", "主实验", "4 相机位置 × 10 类\n约 2.4 万图", "真实地点/光照漂移"),
    ("iWildCam 子集", "扩展", "20 类 × 20 相机\n约 2 万图", "时间/相机流"),
    ("PACS", "MVP", "4 域 × 7 类", "快速跑通/消融"),
    ("CIFAR-10-C", "受控", "15 腐蚀 × 5 severity", "渐变漂移/校准"),
    ("ImageNet-C", "可选", "15 腐蚀 × 5 severity", "强 OOD 压力测试"),
]
for i, row in enumerate(data, start=1):
    fill = WHITE if i % 2 == 1 else PALE
    for j, val in enumerate(row):
        style_cell(table.cell(i, j), val, size=8.8, color=TEXT,
                   fill=fill, align=PP_ALIGN.LEFT if j >= 2 else PP_ALIGN.CENTER,
                   border_color=LIGHT, border_sides=("B",))

add_text(s, "评价指标", 8.45, 1.20, 3.0, 0.25, size=10.5, color=NAVY, bold=True)
metrics = [
    ("检测", "延迟 / FPR"),
    ("几何", "PD_c / 类条件 MMD"),
    ("注意力", "A_fg / ΔA_fg / 遮挡翻转率"),
    ("估计", "MAE / RMSE / risk-coverage"),
    ("修复", "Recovery@1/5/10% / Source Retention"),
]
for i, (label, text) in enumerate(metrics):
    y = 1.55 + i * 0.62
    add_text(s, label, 8.45, y, 0.75, 0.22, size=8.8, color=TEAL, bold=True)
    add_text(s, text, 9.25, y - 0.02, 3.4, 0.30, size=9.2, color=TEXT, line_spacing=1.05)
    add_line(s, 8.45, y + 0.42, 12.55, y + 0.42, color=LIGHT, width=0.5)

add_text(s, "消融主线", 0.6, 4.92, 2.0, 0.25, size=10.5, color=NAVY, bold=True)
ablations = [
    ("校准", "ATC / 温度 / kNN / 混合", 0.6, 5.25),
    ("解释", "仅几何 / 仅注意力 / 几何+注意力", 6.65, 5.25),
    ("采样", "Random / Entropy / BADGE / Slice-aware", 0.6, 5.82),
    ("适配", "Linear Probe / +BN / LoRA / Full FT", 6.65, 5.82),
]
for label, text, x, y in ablations:
    add_text(s, label + "：", x, y, 0.75, 0.22, size=9, color=TEAL, bold=True)
    add_text(s, text, x + 0.78, y, 5.3, 0.25, size=9, color=TEXT)
add_text(s, "3 seeds · mean±std · 1%/5%/10% 预算 · TerraIncognita 为主实验",
         0.6, 6.82, 10.5, 0.22, size=9, color=MUTED)
add_notes(s, "数据分四层：TerraIncognita 主实验、iWildCam 子集扩展、PACS MVP、CIFAR-10-C 受控。指标同时看检测、几何、注意力、估计和修复。消融主线是校准、解释、采样、适配。")

# ---------- slide 8: risks ----------
s = prs.slides.add_slide(BLANK)
s.background.fill.solid(); s.background.fill.fore_color.rgb = WHITE
add_header(s, "07 / 风险与破解", "老师最可能追问的三件事，我们已经准备好", 8)
cards = [
    ("01", "评审雷区", "视觉算法在哪？", ORANGE, RGBColor(0xFD, 0xF0, 0xEC),
     "把视觉诊断做成核心指标，而不是可视化附件。",
     ["M2/M3 是核心，不是 Dashboard", "A_fg + ΔA_fg + 遮挡翻转率", "答辩先讲诊断，再讲系统"]),
    ("02", "评审雷区", "ATC 在 OOD 下还准吗？", TEAL, RGBColor(0xE6, 0xF4, 0xF1),
     "ATC 只是基线；用校准和距离信号交叉验证。",
     ["未校准 / 温度 / kNN / 混合四路对比", "报告 MAE/RMSE 与失败边界", "不承诺解决 OOD 校准"]),
    ("03", "评审雷区", "1%–5% 微调会遗忘吗？", PURPLE, RGBColor(0xF3, 0xEF, 0xF8),
     "冻结主干，只训练轻量头；把源域保持作为硬指标。",
     ["Linear Probe 主方案", "LoRA 可选，Full FT 负面对照", "同时报告 Source Retention"]),
]
for i, (num, label, question, c, bg, explain, bullets) in enumerate(cards):
    x = 0.6 + i * 3.98
    add_rect(s, x, 1.32, 3.9, 4.62, fill=bg, line=c, line_width=1.0)
    add_text(s, num, x + 0.22, 1.48, 0.8, 0.5, size=25, color=c, bold=True, font_en=SERIF)
    add_text(s, label, x + 0.22, 2.00, 1.5, 0.20, size=8.5, color=c, bold=True)
    add_text(s, question, x + 0.22, 2.28, 3.4, 0.82, size=15.5, color=NAVY, bold=True, line_spacing=1.12)
    add_text(s, explain, x + 0.22, 2.96, 3.4, 0.52, size=9.3, color=MUTED, line_spacing=1.12)
    for j, t in enumerate(bullets):
        add_bullet(s, x + 0.22, 3.58 + j * 0.60, 3.4, t, size=9.6, color=TEXT, bullet_color=c)
add_text(s, "把“可解释性”做成指标，把“失败”写成结果。",
         0.6, 6.42, 10.0, 0.35, size=15, color=NAVY, bold=True, italic=True)
add_notes(s, "主动回应三个雷区。第一，视觉算法贡献在 M2/M3；第二，ATC 四路对比并报告边界；第三，Linear Probe + Source Retention，不把源域训丢。")

# ---------- slide 9: feasibility ----------
s = prs.slides.add_slide(BLANK)
s.background.fill.solid(); s.background.fill.fore_color.rgb = WHITE
add_header(s, "08 / 可行性调研", "32GB GPU、公开数据、10 周可完成", 9)
blocks = [
    ("算力", "32GB GPU · DINOv2 ViT-S/B 冻结特征", "Linear Probe 分钟级 · LoRA 小时级", 1.30),
    ("数据", "TerraIncognita 主 · iWildCam 子集", "PACS MVP · CIFAR-10-C 受控", 2.75),
    ("工具", "PyTorch · FAISS · River · DuckDB", "Streamlit · GroundingDINO / SAM", 4.20),
]
for label, l1, l2, y in blocks:
    add_text(s, label, 0.6, y, 0.8, 0.22, size=9, color=TEAL, bold=True)
    add_text(s, l1, 0.6, y + 0.30, 5.2, 0.28, size=11.2, color=TEXT, bold=True)
    add_text(s, l2, 0.6, y + 0.62, 5.2, 0.28, size=10.2, color=MUTED)
    add_line(s, 0.6, y + 0.98, 5.8, y + 0.98, color=LIGHT, width=0.6)

add_text(s, "10 周排期", 6.25, 1.22, 2.0, 0.25, size=10.5, color=NAVY, bold=True)
add_line(s, 6.35, 3.62, 12.55, 3.62, color=RGBColor(0xC9, 0xD3, 0xDE), width=1.2)
milestones = [
    ("W2", "PACS + 漂移/几何", 6.55, "up", NAVY),
    ("W4", "TerraIncognita + Dashboard", 7.85, "down", ORANGE),
    ("W6", "ATC/温度/kNN + Linear Probe", 9.15, "up", TEAL),
    ("W8", "iWildCam 子集 + 全量消融", 10.45, "down", NAVY),
    ("W10", "报告 / PPT / Demo", 11.75, "up", NAVY),
]
for week, desc, x, side, c in milestones:
    add_rect(s, x - 0.07, 3.55, 0.14, 0.14, fill=c, line=WHITE, line_width=1.0)
    if side == "up":
        add_text(s, week, x - 0.25, 2.95, 0.5, 0.22, size=8.5, color=c, bold=True, align=PP_ALIGN.CENTER)
        add_text(s, desc, x - 0.55, 3.18, 1.55, 0.38, size=8.2, color=TEXT, align=PP_ALIGN.CENTER, line_spacing=1.0)
    else:
        add_text(s, week, x - 0.25, 3.82, 0.5, 0.22, size=8.5, color=c, bold=True, align=PP_ALIGN.CENTER)
        add_text(s, desc, x - 0.55, 4.04, 1.55, 0.38, size=8.2, color=TEXT, align=PP_ALIGN.CENTER, line_spacing=1.0)
add_text(s, "MVP 冻结", 7.28, 4.62, 1.2, 0.22, size=8.5, color=ORANGE, bold=True, align=PP_ALIGN.CENTER)
add_text(s, "风险缓冲：可选扩展放附录；主实验不依赖 iWildCam/LoRA 完成。",
         0.6, 6.40, 10.0, 0.25, size=10, color=MUTED)
add_notes(s, "可行性分三块：32GB GPU 足够跑 DINOv2 冻结特征和 LoRA；数据是公开的；工具链成熟。右侧 10 周排期，W4 冻结 MVP，避免范围膨胀。")

# ---------- slide 10: outcomes ----------
s = prs.slides.add_slide(BLANK)
s.background.fill.solid(); s.background.fill.fore_color.rgb = WHITE
add_header(s, "09 / 预期成果", "一个可复现的系统，而不是一组散点结果", 10)
deliverables = [
    ("01", "代码仓库", "数据 → 特征 → 诊断 → 修复 → Dashboard，一键复现主表", TEAL),
    ("02", "交互 Dashboard", "漂移告警、切片卡片、注意力热图、预算滑块", ORANGE),
    ("03", "报告 / PPT", "六章报告 + 节点 3 答辩", NAVY),
    ("04", "Demo", "2 分钟实机录屏，讲清诊断与修复", TEAL),
]
for i, (num, title, desc, c) in enumerate(deliverables):
    y = 1.30 + i * 1.12
    add_line(s, 0.6, y - 0.10, 6.35, y - 0.10, color=LIGHT, width=0.6)
    add_text(s, num, 0.6, y + 0.02, 0.55, 0.32, size=18, color=c, bold=True, font_en=SERIF)
    add_text(s, title, 1.22, y, 2.0, 0.28, size=12.5, color=NAVY, bold=True)
    add_text(s, desc, 3.05, y, 3.2, 0.55, size=9.5, color=MUTED, line_spacing=1.1)

add_text(s, "贡献排序", 7.35, 1.18, 1.5, 0.22, size=9, color=MUTED, bold=True)
contrib = [
    ("1", "CV 核心", "表征几何 + 注意力失效", ORANGE),
    ("2", "CV + AL", "切片感知的预算修复", ORANGE),
    ("3", "数据科学", "ATC / 温度 / kNN / 混合估计", TEAL),
    ("4", "工程", "可交互诊断系统", NAVY),
]
for i, (num, title, desc, c) in enumerate(contrib):
    y = 1.55 + i * 0.88
    add_text(s, num, 7.35, y, 0.35, 0.3, size=16, color=c, bold=True, font_en=SERIF)
    add_text(s, title, 7.80, y - 0.02, 1.5, 0.25, size=10.5, color=NAVY, bold=True)
    add_text(s, desc, 9.35, y - 0.02, 3.2, 0.25, size=9.5, color=MUTED)

add_rect(s, 0.6, 5.72, 12.12, 0.78, fill=PALE, line=None)
add_text(s, "量化目标（待实验验证）：检测延迟 ≤ 2 窗口 · 估计 MAE ≤ 5pp · 5% 预算恢复 ≥ 60% oracle gap · 源域掉点 ≤ 2pp",
         0.8, 5.86, 11.7, 0.28, size=9.4, color=NAVY, bold=True)
add_text(s, "与往年题的区别：不是模型侧刷点，而是数据侧诊断 + 修复闭环。",
         0.6, 6.78, 9.0, 0.22, size=9, color=MUTED)
add_notes(s, "成果不是一堆模型，而是代码、Dashboard、报告和 Demo。右侧贡献排序先把 CV 核心放前面。量化目标是待验证的验收标准，不是已得结果。")

# ---------- slide 11: team ----------
s = prs.slides.add_slide(BLANK)
s.background.fill.solid(); s.background.fill.fore_color.rgb = WHITE
add_header(s, "10 / 团队", "3 人主力 + 1 人扩展位，按模块交付", 11)
team = [
    ("A", "算法 / 表征", "数据流、DINOv2 特征\n漂移检测、表征几何", "特征库 · 漂移 · 几何", PALE, LIGHT, NAVY),
    ("B", "可解释 / 注意力", "Grad-CAM / Attention Rollout\n前景框、遮挡实验、切片", "注意力诊断 · 切片", RGBColor(0xFD, 0xF0, 0xEC), ORANGE, ORANGE),
    ("C", "数据科学 / 系统", "性能估计、主动采样\nLinear Probe/LoRA、Dashboard", "估计器 · 恢复曲线 · Dashboard", RGBColor(0xE6, 0xF4, 0xF1), TEAL, TEAL),
]
for i, (letter, role, tasks, deliver, bg, border, c) in enumerate(team):
    x = 0.6 + i * 3.98
    add_rect(s, x, 1.30, 3.9, 3.95, fill=bg, line=border, line_width=1.0)
    add_text(s, letter, x + 0.22, 1.48, 0.6, 0.48, size=24, color=c, bold=True, font_en=SERIF)
    add_text(s, role, x + 0.22, 2.05, 3.0, 0.28, size=13, color=NAVY, bold=True)
    add_text(s, tasks, x + 0.22, 2.48, 3.4, 0.95, size=10.2, color=TEXT, line_spacing=1.22)
    add_text(s, "交付", x + 0.22, 3.58, 0.6, 0.22, size=8.5, color=c, bold=True)
    add_text(s, deliver, x + 0.22, 3.84, 3.4, 0.52, size=9.2, color=MUTED, line_spacing=1.1)

add_text(s, "D（可选）：实验管理 · 消融 · 报告 · 答辩 · 复现", 0.6, 5.48, 8.0, 0.25, size=10, color=NAVY, bold=True)
add_text(s, "AI agent：脚手架、数据脚本、Dashboard、报告初稿；不替代问题定义、实验设计与结果解释。",
         0.6, 5.92, 11.5, 0.28, size=9.5, color=MUTED)
add_text(s, "2 人组：A/B 合并，砍 LoRA + iWildCam；4 人组启用 D。",
         0.6, 6.40, 8.0, 0.22, size=9, color=MUTED)
add_notes(s, "分工按模块 + 交付物，不按章节。A 负责数据到几何主链路，B 负责可解释性和切片，C 负责估计、适配和 Dashboard。AI agent 只做脚手架和重复性工作。")

# ---------- slide 12: references ----------
s = prs.slides.add_slide(BLANK)
s.background.fill.solid(); s.background.fill.fore_color.rgb = WHITE
add_header(s, "11 / 参考", "关键参考：把方法放在已有工作里", 12)
refs_left = [
    "[1] Koh et al. WILDS. ICML 2021.",
    "[2] Beery et al. iWildCam 2021.",
    "[3] Oquab et al. DINOv2. TMLR 2024.",
    "[4] Selvaraju et al. Grad-CAM. ICCV 2017.",
]
refs_right = [
    "[5] Abnar & Zuidema. Attention Rollout. ACL 2020.",
    "[6] Garg et al. ATC. ICLR 2022.",
    "[7] Wang et al. TENT. ICLR 2021.",
    "[8] Hu et al. LoRA. ICLR 2022.",
]
for i, ref in enumerate(refs_left):
    add_text(s, ref, 0.6, 1.35 + i * 0.72, 5.8, 0.28, size=9.5, color=TEXT)
for i, ref in enumerate(refs_right):
    add_text(s, ref, 6.75, 1.35 + i * 0.72, 5.8, 0.28, size=9.5, color=TEXT)

add_line(s, 0.6, 4.55, 12.73, 4.55, color=LIGHT, width=0.75)
add_text(s, "已有工作：检测、诊断、修复通常分开研究", 0.6, 4.78, 5.6, 0.25, size=10, color=MUTED)
steps = [("漂移检测", 0.6), ("视觉诊断", 4.75), ("预算修复", 8.9)]
for label, x in steps:
    add_rect(s, x, 5.30, 2.7, 0.72, fill=PALE, line=LIGHT, line_width=0.7)
    add_text(s, label, x + 0.15, 5.48, 2.4, 0.28, size=12, color=NAVY, bold=True, align=PP_ALIGN.CENTER)
add_line(s, 3.35, 5.66, 4.65, 5.66, color=TEAL, width=1.2, arrow=True)
add_line(s, 7.50, 5.66, 8.80, 5.66, color=TEAL, width=1.2, arrow=True)
add_text(s, "VisionDrift：把三条线接成闭环", 9.55, 4.78, 3.2, 0.25, size=10, color=ORANGE, bold=True, align=PP_ALIGN.RIGHT)
add_text(s, "完整 20 条见文档版报告；引用格式 GB/T 7714。", 0.6, 6.55, 8.0, 0.22, size=8.5, color=MUTED)
add_notes(s, "参考文献只放 8 条关键工作，完整 20 条在报告里。底部用检测—诊断—修复的闭环强调研究缺口。")

# ---------- slide 13: closing ----------
s = prs.slides.add_slide(BLANK)
s.background.fill.solid(); s.background.fill.fore_color.rgb = NAVY_DARK
add_rect(s, 0.9, 1.10, 0.11, 0.11, fill=ORANGE, line=None)
add_text(s, "问题不是模型会不会掉点，", 0.9, 1.75, 11.5, 0.65, size=27, color=WHITE, bold=True)
add_text(s, "而是我们能不能说清楚为什么，并把它修回来。", 0.9, 2.38, 11.5, 0.65, size=27, color=WHITE, bold=True)
add_text(s, "VisionDrift · 视觉表征失效诊断与预算约束自适应", 0.92, 4.05, 9.0, 0.32, size=13, color=TEAL, bold=True)
add_text(s, "谢谢，欢迎提问", 0.92, 5.55, 4.0, 0.3, size=11.5, color=RGBColor(0xC9, 0xD6, 0xE3))
add_text(s, "计算机视觉 2026 · 节点 1 选题 Proposal", 0.92, 6.55, 6.0, 0.22, size=8.5, color=RGBColor(0x8F, 0xA3, 0xB8))
add_notes(s, "收束到一句话：我们不只是监控掉点，而是诊断为什么、并把它修回来。")

prs.core_properties.title = "VisionDrift：视觉表征失效诊断与预算约束自适应"
prs.core_properties.author = "VisionDrift Team"
prs.core_properties.subject = "计算机视觉 2026 节点 1 选题 Proposal"

prs.save(OUT)
print(OUT)
