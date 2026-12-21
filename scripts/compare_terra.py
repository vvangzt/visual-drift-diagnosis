# -*- coding: utf-8 -*-
"""Compare ViT-S vs ViT-B on TerraIncognita full/restricted label spaces."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(r"D:\视觉大作业\results")
OUT = ROOT / "terra_comparison"
OUT.mkdir(parents=True, exist_ok=True)
RUNS = {
    "full": {
        "ViT-S": ROOT / "terra_mvp" / "per_target.csv",
        "ViT-B": ROOT / "terra_mvp_vitb14" / "per_target.csv",
    },
    "restricted": {
        "ViT-S": ROOT / "terra_mvp_min100" / "per_target.csv",
        "ViT-B": ROOT / "terra_mvp_vitb14_min100" / "per_target.csv",
    },
}
targets = ["38", "43", "46"]
fig, axes = plt.subplots(2, 2, figsize=(10.5, 6.8), dpi=200)
for row, (space, files) in enumerate(RUNS.items()):
    dfs = {k: pd.read_csv(v) for k, v in files.items()}
    for col, metric in enumerate(["target_acc", "target_macro_f1"]):
        ax = axes[row][col]
        x = np.arange(len(targets))
        w = 0.35
        for i, (name, df) in enumerate(dfs.items()):
            df = df.set_index(df["target"].astype(str))
            vals = [df.loc[t, metric] if t in df.index else np.nan for t in targets]
            ax.bar(x + (i - 0.5) * w, vals, width=w, label=name,
                   color="#1F3A5F" if name == "ViT-S" else "#E76F51")
            for xi, v in zip(x + (i - 0.5) * w, vals):
                if not np.isnan(v):
                    ax.text(xi, v + 0.015, f"{v:.2f}", ha="center", fontsize=7)
        ax.set_xticks(x, [f"L{t}" for t in targets])
        ax.set_ylim(0, 0.75)
        ax.set_title(f"{space} / {metric}")
        ax.grid(axis="y", color="#E5E7EB", linewidth=0.7)
        ax.set_axisbelow(True)
        ax.legend(frameon=False, fontsize=8)
fig.suptitle("TerraIncognita: ViT-S vs ViT-B (source L100)", fontsize=12)
fig.tight_layout()
fig.savefig(OUT / "terra_comparison.png", bbox_inches="tight")
plt.close(fig)
print("saved:", OUT)
