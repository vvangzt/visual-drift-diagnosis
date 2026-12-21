# -*- coding: utf-8 -*-
"""Generate slide-specific figures for the VisionDrift proposal deck."""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse, FancyArrowPatch, Rectangle, Circle

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

OUT_DIR = r"D:\视觉大作业\VisionDrift\docs"
os.makedirs(OUT_DIR, exist_ok=True)

NAVY = "#14213D"
TEAL = "#2A9D8F"
ORANGE = "#E76F51"
TEXT = "#1A1A1A"
MUTED = "#5B6770"
GRID = "#D9E0E8"

# ------------------------------------------------------------
# Figure 1: concept of representation geometry + attention failure
# ------------------------------------------------------------
fig, ax = plt.subplots(figsize=(12.2, 4.8), dpi=300)
ax.set_xlim(0, 12.2)
ax.set_ylim(0, 4.8)
ax.axis("off")
fig.patch.set_facecolor("white")

# divider
ax.plot([6.05, 6.05], [0.55, 4.35], color=GRID, lw=0.8, zorder=1)

# left panel title
ax.text(0.35, 4.45, "A  表征几何：类簇漂移与重叠", fontsize=12.5, fontweight="bold",
        color=NAVY, ha="left", va="top")
ax.text(0.35, 4.12, "源域类簇紧凑；目标域整体平移、方差变大，类间边界开始重叠。",
        fontsize=9.0, color=MUTED, ha="left", va="top")

# source clusters
source_specs = [
    (1.65, 2.85, 0.95, 0.55, 20, TEAL, "类 A"),
    (3.25, 2.95, 0.95, 0.55, -15, NAVY, "类 B"),
    (2.50, 1.85, 0.95, 0.55, 5, "#8B7E5A", "类 C"),
]
for x, y, w, h, ang, color, label in source_specs:
    ax.add_patch(Ellipse((x, y), w, h, angle=ang, facecolor=color, alpha=0.16,
                         edgecolor=color, lw=1.2, zorder=2))
    ax.text(x, y, label, fontsize=8.5, color=color, ha="center", va="center", zorder=3)

# target clusters (shifted and overlapping)
target_specs = [
    (2.45, 2.55, 1.15, 0.68, 18, TEAL, "类 A′"),
    (3.55, 2.30, 1.15, 0.68, -12, NAVY, "类 B′"),
    (2.95, 1.45, 1.15, 0.68, 4, "#8B7E5A", "类 C′"),
]
for x, y, w, h, ang, color, label in target_specs:
    ax.add_patch(Ellipse((x, y), w, h, angle=ang, facecolor="none",
                         edgecolor=color, lw=1.3, linestyle="--", alpha=0.9, zorder=4))
    ax.text(x, y, label, fontsize=8.0, color=color, ha="center", va="center", zorder=5, alpha=0.9)

# prototype displacement arrows
for (xs, ys), (xt, yt), color in [
    ((1.65, 2.85), (2.45, 2.55), TEAL),
    ((3.25, 2.95), (3.55, 2.30), NAVY),
    ((2.50, 1.85), (2.95, 1.45), "#8B7E5A"),
]:
    ax.add_patch(FancyArrowPatch((xs, ys), (xt, yt), arrowstyle="->",
                                 mutation_scale=11, lw=1.1, color=color,
                                 linestyle=(0, (2, 2)), zorder=3))

ax.text(0.35, 0.75, "量化：类原型位移 PD$_c$、类条件 MMD、协方差漂移、silhouette",
        fontsize=8.2, color=MUTED, ha="left", va="top")
ax.text(0.35, 0.48, "读法：源域实心 → 目标域虚线；箭头为类原型位移。",
        fontsize=7.8, color=MUTED, ha="left", va="top")

# right panel title
ax.text(6.45, 4.45, "B  注意力失效：从前景目标转向背景捷径", fontsize=12.5,
        fontweight="bold", color=NAVY, ha="left", va="top")
ax.text(6.45, 4.12, "同一模型、同一目标；目标域注意力占比从主体转向背景/高光。",
        fontsize=9.0, color=MUTED, ha="left", va="top")

def draw_scene(x0, y0, w, h, heat_center, title, note, heat_alpha=0.55):
    # image frame
    ax.add_patch(Rectangle((x0, y0), w, h, facecolor="#EEF2F7",
                           edgecolor="#B9C6D8", lw=1.0, zorder=2))
    # background band
    ax.add_patch(Rectangle((x0, y0), w, h * 0.38, facecolor="#DDE7EE",
                           edgecolor="none", zorder=3))
    # animal silhouette
    body_x, body_y = x0 + w * 0.44, y0 + h * 0.45
    ax.add_patch(Ellipse((body_x, body_y), w * 0.32, h * 0.22,
                         facecolor="#8C6A4A", edgecolor="none", alpha=0.85, zorder=5))
    ax.add_patch(Circle((body_x + w * 0.18, body_y + h * 0.10), w * 0.07,
                        facecolor="#8C6A4A", edgecolor="none", alpha=0.85, zorder=5))
    for dx in (-0.08, 0.06):
        ax.add_patch(Rectangle((body_x + w * dx, body_y - h * 0.17), w * 0.025, h * 0.12,
                               facecolor="#6F5238", edgecolor="none", alpha=0.85, zorder=5))
    # heatmap: 2D gaussian
    yy, xx = np.mgrid[0:h:200j, 0:w:200j]
    cx, cy = heat_center
    sigma = min(w, h) * 0.16
    heat = np.exp(-(((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * sigma ** 2)))
    ax.imshow(heat, extent=(x0, x0 + w, y0, y0 + h), origin="lower",
              cmap="OrRd", alpha=heat_alpha, zorder=4, interpolation="bilinear")
    ax.text(x0 + w / 2, y0 - 0.20, title, fontsize=9.0, color=TEXT,
            ha="center", va="top", fontweight="bold")
    ax.text(x0 + w / 2, y0 - 0.44, note, fontsize=7.8, color=MUTED,
            ha="center", va="top")

# source scene
draw_scene(6.55, 1.55, 2.15, 1.85, (1.05, 0.80),
           "源域：高 A$_{fg}$", "注意力集中在目标主体")
# target scene
draw_scene(9.25, 1.55, 2.15, 1.85, (1.85, 1.55),
           "目标域：低 A$_{fg}$", "注意力被背景/高光带偏")

# arrow between scenes
ax.add_patch(FancyArrowPatch((8.82, 2.45), (9.15, 2.45), arrowstyle="-|>",
                             mutation_scale=13, lw=1.4, color=ORANGE, zorder=6))
ax.text(8.98, 2.62, "ΔA$_{fg}$", fontsize=8.4, color=ORANGE, ha="center", va="bottom")

ax.text(6.45, 0.75, "量化：前景注意力占比 A$_{fg}$、注意力熵、质心漂移；遮挡实验做 sanity check",
        fontsize=8.2, color=MUTED, ha="left", va="top")
ax.text(6.45, 0.48, "注意：注意力图不是因果解释，需与遮挡/背景替换实验相互印证。",
        fontsize=7.8, color=MUTED, ha="left", va="top")

plt.tight_layout(pad=0.15)
fig.savefig(os.path.join(OUT_DIR, "concept_diagnosis.png"), bbox_inches="tight", facecolor="white")
plt.close(fig)

# ------------------------------------------------------------
# Figure 2: architecture without the repeated deck title
# ------------------------------------------------------------
fig, ax = plt.subplots(figsize=(9.0, 5.1), dpi=300)
ax.set_xlim(0, 9.0)
ax.set_ylim(0, 5.1)
ax.axis("off")
fig.patch.set_facecolor("white")

def box(x, y, w, h, title, body, edge, fill, lw=1.3, badge=None):
    from matplotlib.patches import FancyBboxPatch
    p = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08",
                       linewidth=lw, edgecolor=edge, facecolor=fill, zorder=3)
    ax.add_patch(p)
    ax.text(x + w / 2, y + h - 0.14, title, ha="center", va="top",
            fontsize=11.0, fontweight="bold", color=TEXT, zorder=5)
    ax.text(x + w / 2, y + h - 0.36, body, ha="center", va="top",
            fontsize=8.6, color=MUTED, linespacing=1.3, zorder=5)
    if badge:
        ax.text(x + w - 0.08, y + h - 0.08, badge, ha="right", va="top",
                fontsize=6.8, color="white", fontweight="bold", zorder=6,
                bbox=dict(boxstyle="round,pad=0.18", fc=ORANGE, ec="none"))

box(0.25, 3.75, 2.65, 0.78, "多源图像流",
    "PACS · TerraIncognita · iWildCam", NAVY, "#EEF2F7")
box(3.10, 3.75, 2.65, 0.78, "DINOv2 特征",
    "ViT-S/14 主模型 · ViT-B/14 扩展", NAVY, "#EEF2F7")
box(5.95, 3.75, 2.75, 0.78, "Embedding Store",
    "Parquet · DuckDB · FAISS", NAVY, "#EEF2F7")

box(0.25, 2.15, 2.65, 1.00, "M1 漂移感知",
    "窗口 MMD / 能量距离\n+ ADWIN 变点检测", TEAL, "#E6F4F1")
box(3.10, 2.15, 2.65, 1.00, "M2 表征几何诊断",
    "类条件 MMD · 原型位移\n协方差漂移 · UMAP", ORANGE, "#FDF0EC", lw=2.2, badge="CV 核心")
box(5.95, 2.15, 2.75, 1.00, "M3 注意力失效诊断",
    "Grad-CAM / Attention Rollout\n前景注意力占比 · 遮挡检验", ORANGE, "#FDF0EC", lw=2.2, badge="CV 核心")

box(0.25, 0.65, 2.65, 1.00, "M4 无标签性能估计",
    "ATC · 温度缩放\nkNN 距离 · 混合估计", "#6D597A", "#F3EFF8")
box(3.10, 0.65, 2.65, 1.00, "M5 预算约束修复",
    "切片感知主动采样\nLinear Probe / LoRA", "#4F772D", "#EAF4EA")
box(5.95, 0.65, 2.75, 1.00, "M6 Dashboard",
    "漂移告警 · 切片卡片\n注意力热图 · 恢复曲线", "#1F6FB2", "#E8F0F8")

def arrow(x1, y1, x2, y2, color=MUTED, dashed=False, lw=1.2):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>",
                                 mutation_scale=10, linewidth=lw, color=color,
                                 linestyle="--" if dashed else "-",
                                 connectionstyle="arc3,rad=0.0", zorder=2))

arrow(2.90, 4.14, 3.10, 4.14)
arrow(5.75, 4.14, 5.95, 4.14)
arrow(6.75, 3.75, 1.58, 3.15, color=TEAL)
arrow(6.85, 3.75, 4.43, 3.15, color=ORANGE)
arrow(7.15, 3.75, 7.32, 3.15, color=ORANGE)
arrow(2.90, 2.65, 3.10, 2.65, color=TEAL)
arrow(5.75, 2.65, 5.95, 2.65, color=TEAL)
arrow(4.43, 2.15, 4.43, 1.65, color=ORANGE)
arrow(7.32, 2.15, 7.32, 1.65, color=ORANGE, dashed=True)
arrow(5.75, 2.15, 4.43, 1.65, color=ORANGE, dashed=True)
arrow(1.58, 2.15, 1.58, 1.65, color=TEAL)
arrow(2.90, 1.15, 3.10, 1.15, color="#6D597A")
arrow(5.75, 1.15, 5.95, 1.15, color="#4F772D")

ax.text(0.25, 0.28, "橙色边框 = CV 核心贡献；其余模块为数据科学、主动学习与工程支撑。",
        fontsize=7.6, color=MUTED, ha="left", va="center")
ax.text(0.25, 0.08, "虚线箭头表示诊断证据进入估计/可视化，不构成主数据流。",
        fontsize=7.2, color=MUTED, ha="left", va="center")

plt.tight_layout(pad=0.15)
fig.savefig(os.path.join(OUT_DIR, "architecture_slide.png"), bbox_inches="tight", facecolor="white")
print("figures written")
