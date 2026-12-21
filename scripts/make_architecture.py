# -*- coding: utf-8 -*-
"""Generate the VisionDrift architecture diagram used in the proposal."""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

OUT = r"D:\视觉大作业\VisionDrift\docs\architecture.png"
os.makedirs(os.path.dirname(OUT), exist_ok=True)

fig, ax = plt.subplots(figsize=(9.0, 5.6), dpi=300)
ax.set_xlim(0, 9.0)
ax.set_ylim(0, 5.6)
ax.axis("off")
fig.patch.set_facecolor("white")

NAVY = "#1F3A5F"
TEAL = "#2A9D8F"
ORANGE = "#E76F51"
PURPLE = "#6D597A"
GREEN = "#4F772D"
BLUE = "#1F6FB2"
TEXT = "#1A1A1A"
MUTED = "#5B6770"

def box(x, y, w, h, title, body, edge, fill, lw=1.3, badge=None):
    p = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.02,rounding_size=0.08",
        linewidth=lw, edgecolor=edge, facecolor=fill, zorder=3
    )
    ax.add_patch(p)
    ax.text(x + w / 2, y + h - 0.14, title, ha="center", va="top",
            fontsize=11.0, fontweight="bold", color=TEXT, zorder=5)
    ax.text(x + w / 2, y + h - 0.36, body, ha="center", va="top",
            fontsize=8.6, color=MUTED, linespacing=1.3, zorder=5)
    if badge:
        ax.text(x + w - 0.08, y + h - 0.08, badge, ha="right", va="top",
                fontsize=6.8, color="white", fontweight="bold", zorder=6,
                bbox=dict(boxstyle="round,pad=0.18", fc=ORANGE, ec="none"))

# Top row
box(0.25, 4.05, 2.65, 0.78, "多源图像流",
    "PACS · TerraIncognita · iWildCam", NAVY, "#EEF2F7")
box(3.10, 4.05, 2.65, 0.78, "DINOv2 特征",
    "ViT-S/14 主模型 · ViT-B/14 扩展", NAVY, "#EEF2F7")
box(5.95, 4.05, 2.75, 0.78, "Embedding Store",
    "Parquet · DuckDB · FAISS", NAVY, "#EEF2F7")

# Middle row
box(0.25, 2.45, 2.65, 1.00, "M1 漂移感知",
    "窗口 MMD / 能量距离\n+ ADWIN 变点检测", TEAL, "#E6F4F1")
box(3.10, 2.45, 2.65, 1.00, "M2 表征几何诊断",
    "类条件 MMD · 原型位移\n协方差漂移 · UMAP", ORANGE, "#FDF0EC", lw=2.2, badge="CV 核心")
box(5.95, 2.45, 2.75, 1.00, "M3 注意力失效诊断",
    "Grad-CAM / Attention Rollout\n前景注意力占比 · 遮挡检验", ORANGE, "#FDF0EC", lw=2.2, badge="CV 核心")

# Bottom row
box(0.25, 0.95, 2.65, 1.00, "M4 无标签性能估计",
    "ATC · 温度缩放\nkNN 距离 · 混合估计", PURPLE, "#F3EFF8")
box(3.10, 0.95, 2.65, 1.00, "M5 预算约束修复",
    "切片感知主动采样\nLinear Probe / LoRA", GREEN, "#EAF4EA")
box(5.95, 0.95, 2.75, 1.00, "M6 Dashboard",
    "漂移告警 · 切片卡片\n注意力热图 · 恢复曲线", BLUE, "#E8F0F8")

def arrow(x1, y1, x2, y2, color=MUTED, dashed=False, lw=1.2):
    p = FancyArrowPatch((x1, y1), (x2, y2),
                        arrowstyle="-|>", mutation_scale=10,
                        linewidth=lw, color=color, linestyle="--" if dashed else "-",
                        connectionstyle="arc3,rad=0.0", zorder=2)
    ax.add_patch(p)

# data flow
arrow(2.90, 4.44, 3.10, 4.44)
arrow(5.75, 4.44, 5.95, 4.44)
# store to modules
arrow(6.75, 4.05, 1.58, 3.45, color=TEAL)
arrow(6.85, 4.05, 4.43, 3.45, color=ORANGE)
arrow(7.15, 4.05, 7.32, 3.45, color=ORANGE)
# drift to diagnosis
arrow(2.90, 2.95, 3.10, 2.95, color=TEAL)
arrow(5.75, 2.95, 5.95, 2.95, color=TEAL)
# diagnosis to repair / dashboard
arrow(4.43, 2.45, 4.43, 1.95, color=ORANGE)
arrow(7.32, 2.45, 7.32, 1.95, color=ORANGE, dashed=True)
arrow(5.75, 2.45, 4.43, 1.95, color=ORANGE, dashed=True)
# drift to estimation
arrow(1.58, 2.45, 1.58, 1.95, color=TEAL)
# estimation to repair
arrow(2.90, 1.45, 3.10, 1.45, color=PURPLE)
# repair to dashboard
arrow(5.75, 1.45, 5.95, 1.45, color=GREEN)

# title
ax.text(0.25, 5.48, "VisionDrift：视觉表征失效诊断与预算约束自适应", fontsize=17,
        fontweight="bold", color=NAVY, ha="left", va="top")
ax.text(0.25, 5.18, "数据流 → 漂移感知 → 视觉诊断 → 无标签估计 → 预算修复 → 可视化",
        fontsize=8.8, color=MUTED, ha="left", va="top")

# legend
ax.text(0.25, 0.47, "橙色边框 = 本项目的 CV 核心贡献；其余模块为数据科学、主动学习与工程支撑。",
        fontsize=7.8, color=MUTED, ha="left", va="center")
ax.text(0.25, 0.24, "虚线箭头表示诊断证据进入估计/可视化，不构成主数据流。",
        fontsize=7.4, color=MUTED, ha="left", va="center")

plt.tight_layout(pad=0.15)
fig.savefig(OUT, bbox_inches="tight", facecolor="white")
print(OUT)
