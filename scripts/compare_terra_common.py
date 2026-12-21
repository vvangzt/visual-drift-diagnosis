# -*- coding: utf-8 -*-
"""Compare Terra multi-source full label space vs common 4-class space (ViT-B)."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(r"D:\视觉大作业\results")
OUT = ROOT / "terra_mos_common_comparison"
OUT.mkdir(parents=True, exist_ok=True)
targets = ["38", "43", "46", "100"]
rows = []
for t in targets:
    for mode, base in [("full", ROOT / "terra_mos_vitb14"), ("common4", ROOT / "terra_mos_common50_vitb14")]:
        p = base / f"fold_{t}" / "per_target.csv"
        df = pd.read_csv(p)
        df["target"] = df["target"].astype(str)
        df["mode"] = mode
        rows.append(df)
df = pd.concat(rows, ignore_index=True)
df.to_csv(OUT / "common_comparison.csv", index=False)

fig, axes = plt.subplots(1, 3, figsize=(13, 3.8), dpi=200)
for ax, metric in zip(axes, ["target_acc", "target_macro_f1", "spearman_pseudo"]):
    x = np.arange(len(targets))
    w = 0.35
    for i, mode in enumerate(["full", "common4"]):
        vals = []
        for t in targets:
            row = df[(df["mode"] == mode) & (df["target"] == t)]
            vals.append(float(row[metric].iloc[0]) if len(row) else np.nan)
        ax.bar(x + (i - 0.5) * w, vals, width=w,
               label="full 10-class" if mode == "full" else "common 4-class",
               color="#1F3A5F" if mode == "full" else "#E76F51")
        for xi, v in zip(x + (i - 0.5) * w, vals):
            if not np.isnan(v):
                ax.text(xi, v + 0.015, f"{v:.2f}", ha="center", fontsize=7)
    ax.set_xticks(x, [f"L{t}" for t in targets])
    ax.set_ylim(-1.0 if metric == "spearman_pseudo" else 0, 1.0)
    ax.axhline(0, color="#555555", lw=0.7)
    ax.set_title(metric)
    ax.grid(axis="y", color="#E5E7EB", linewidth=0.7)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=8)
fig.suptitle("TerraIncognita multi-source: full vs common 4-class (ViT-B)", fontsize=12)
fig.tight_layout()
fig.savefig(OUT / "common_comparison.png", bbox_inches="tight")
plt.close(fig)

lines = [
    "# TerraIncognita: full vs common 4-class (ViT-B)",
    "",
    "Common classes: empty, opossum, rabbit, raccoon (>=50 samples in every location).",
    "",
    "## Per-target comparison",
    "",
    df.round(4).to_string(index=False),
    "",
    "Conclusion: common-class restriction improves classification, but geometry ranking remains unstable,",
    "especially on L46. This confirms the method's boundary under location label shift.",
]
(OUT / "summary.md").write_text("\n".join(lines), encoding="utf-8")
print(df.round(4).to_string(index=False))
print("saved:", OUT)
