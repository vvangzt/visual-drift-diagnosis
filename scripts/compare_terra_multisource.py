# -*- coding: utf-8 -*-
"""Compare single-source vs multi-source TerraIncognita (ViT-B)."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(r"D:\视觉大作业\results")
OUT = ROOT / "terra_mos_comparison"
OUT.mkdir(parents=True, exist_ok=True)

single = pd.read_csv(ROOT / "terra_mvp_vitb14" / "per_target.csv")
single["mode"] = "single"
single = single[single["target"].astype(str) != "100"]
folds = []
for t in ["38", "43", "46", "100"]:
    p = ROOT / "terra_mos_vitb14" / f"fold_{t}" / "per_target.csv"
    if p.exists():
        df = pd.read_csv(p)
        df["mode"] = "multi"
        folds.append(df)
multi = pd.concat(folds, ignore_index=True)
df = pd.concat([single, multi], ignore_index=True)
df["target"] = df["target"].astype(str)
df.to_csv(OUT / "single_vs_multi.csv", index=False)

targets = ["38", "43", "46"]
fig, axes = plt.subplots(1, 3, figsize=(13, 3.7), dpi=200)
for ax, metric in zip(axes, ["target_acc", "target_macro_f1", "spearman_pseudo"]):
    x = np.arange(len(targets))
    w = 0.35
    for i, mode in enumerate(["single", "multi"]):
        vals = []
        for t in targets:
            row = df[(df["mode"] == mode) & (df["target"] == t)]
            vals.append(float(row[metric].iloc[0]) if len(row) else np.nan)
        ax.bar(x + (i - 0.5) * w, vals, width=w,
               label="single L100" if mode == "single" else "multi-source",
               color="#1F3A5F" if mode == "single" else "#E76F51")
        for xi, v in zip(x + (i - 0.5) * w, vals):
            if not np.isnan(v):
                ax.text(xi, v + 0.015, f"{v:.2f}", ha="center", fontsize=7)
    ax.set_xticks(x, [f"L{t}" for t in targets])
    ax.set_ylim(0, 1.0 if metric == "spearman_pseudo" else 0.75)
    ax.set_title(metric)
    ax.grid(axis="y", color="#E5E7EB", linewidth=0.7)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=8)
fig.suptitle("TerraIncognita: single-source L100 vs multi-source (ViT-B)", fontsize=12)
fig.tight_layout()
fig.savefig(OUT / "terra_multisource_comparison.png", bbox_inches="tight")
plt.close(fig)

lines = [
    "# TerraIncognita: single-source vs multi-source (ViT-B)",
    "",
    "Multi-source = leave-one-location-out: 3 locations train, 1 location test.",
    "",
    "## Multi-source folds",
    "",
    multi.round(4).to_string(index=False),
    "",
    "## Single vs multi on L38/L43/L46",
    "",
    df.round(4).to_string(index=False),
    "",
    "Conclusion: multi-source improves target accuracy but geometry ranking is still inconsistent; label shift is only partly mitigated.",
]
(OUT / "summary.md").write_text("\n".join(lines), encoding="utf-8")
print(multi.round(4).to_string(index=False))
print("saved:", OUT)
