# -*- coding: utf-8 -*-
"""Compare multi-source Terra with and without EM prior correction."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(r"D:\视觉大作业\results")
OUT = ROOT / "terra_mos_prior_comparison"
OUT.mkdir(parents=True, exist_ok=True)
targets = ["38", "43", "46", "100"]
rows = []
for t in targets:
    for mode, base in [("no_prior", ROOT / "terra_mos_vitb14"), ("em_prior", ROOT / "terra_mos_vitb14_prior")]:
        p = base / f"fold_{t}" / "per_target.csv"
        df = pd.read_csv(p)
        df["target"] = df["target"].astype(str)
        df["mode"] = mode
        rows.append(df)
df = pd.concat(rows, ignore_index=True)
df.to_csv(OUT / "prior_comparison.csv", index=False)

fig, axes = plt.subplots(1, 3, figsize=(13, 3.8), dpi=200)
for ax, metric in zip(axes, ["target_acc", "target_macro_f1", "spearman_pseudo"]):
    x = np.arange(len(targets))
    w = 0.35
    for i, mode in enumerate(["no_prior", "em_prior"]):
        vals = []
        for t in targets:
            row = df[(df["mode"] == mode) & (df["target"] == t)]
            vals.append(float(row[metric].iloc[0]) if len(row) else np.nan)
        ax.bar(x + (i - 0.5) * w, vals, width=w,
               label="no prior" if mode == "no_prior" else "EM prior",
               color="#1F3A5F" if mode == "no_prior" else "#E76F51")
        for xi, v in zip(x + (i - 0.5) * w, vals):
            if not np.isnan(v):
                ax.text(xi, v + 0.015, f"{v:.2f}", ha="center", fontsize=7)
    ax.set_xticks(x, [f"L{t}" for t in targets])
    ax.set_ylim(0, 1.0 if metric == "spearman_pseudo" else 0.75)
    ax.set_title(metric)
    ax.grid(axis="y", color="#E5E7EB", linewidth=0.7)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=8)
fig.suptitle("TerraIncognita multi-source: EM prior correction (ViT-B)", fontsize=12)
fig.tight_layout()
fig.savefig(OUT / "prior_comparison.png", bbox_inches="tight")
plt.close(fig)

lines = [
    "# TerraIncognita multi-source: EM prior correction",
    "",
    "## Per-target comparison",
    "",
    df.round(4).to_string(index=False),
    "",
    "Conclusion: EM prior correction gives small accuracy gains on some folds and improves L43 geometry ranking,",
    "but macro-F1 and geometry are still unstable; prior correction is a partial mitigation, not a fix.",
]
(OUT / "summary.md").write_text("\n".join(lines), encoding="utf-8")
print(df.round(4).to_string(index=False))
print("saved:", OUT)
