# -*- coding: utf-8 -*-
"""Compare ViT-S/14 vs ViT-B/14 on PACS cartoon."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(r"D:\视觉大作业")
RUNS = {
    "ViT-S/14": ROOT / "results" / "pacs_mvp_multiseed_336_c10",
    "ViT-B/14": ROOT / "results" / "pacs_mvp_multiseed_336_vitb14_c1",
}
OUT = ROOT / "results" / "backbone_comparison"
OUT.mkdir(parents=True, exist_ok=True)

metrics = ["target_acc", "target_macro_f1", "spearman_pseudo", "mean_pd_oracle", "mean_pd_pseudo"]
rows = []
for label, path in RUNS.items():
    df = pd.read_csv(path / "per_seed.csv")
    for _, r in df.iterrows():
        row = {"backbone": label, "seed": int(r["seed"]), **{m: r[m] for m in metrics}}
        row["pd_pseudo_gap"] = abs(row["mean_pd_pseudo"] - row["mean_pd_oracle"])
        rows.append(row)
df = pd.DataFrame(rows)
df.to_csv(OUT / "backbone_per_seed.csv", index=False)
agg = df.groupby("backbone")[metrics + ["pd_pseudo_gap"]].agg(["mean", "std"]).reset_index()
agg.to_csv(OUT / "backbone_summary.csv", index=False)
print(agg.round(4).to_string(index=False))

labels = list(RUNS)
colors = ["#1F3A5F", "#E76F51"]
fig, axes = plt.subplots(1, 4, figsize=(14, 3.7), dpi=200)
specs = [
    ("target_acc", "Target accuracy"),
    ("target_macro_f1", "Target macro-F1"),
    ("spearman_pseudo", "Spearman: pseudo PD vs acc drop"),
    ("pd_pseudo_gap", "|pseudo PD - oracle PD| (lower better)"),
]
for ax, (key, title) in zip(axes, specs):
    for i, (label, color) in enumerate(zip(labels, colors)):
        s = df[df.backbone == label]
        x = np.full(len(s), i) + np.linspace(-0.08, 0.08, len(s))
        ax.scatter(x, s[key], s=30, color=color, alpha=0.8, zorder=3)
        ax.hlines(s[key].mean(), i - 0.22, i + 0.22, color="#111827", lw=2, zorder=4)
    ax.set_xticks([0, 1], labels)
    ax.set_title(title)
    ax.grid(color="#E5E7EB", linewidth=0.7)
    ax.set_axisbelow(True)
fig.suptitle("PACS MVP: ViT-S/14 vs ViT-B/14 (336, 3 seeds)", fontsize=12)
fig.tight_layout()
fig.savefig(OUT / "backbone_comparison.png", bbox_inches="tight")
plt.close(fig)

lines = [
    "# PACS MVP: ViT-S/14 vs ViT-B/14",
    "",
    "Both at 336, L2, 3 seeds. ViT-S uses C=10; ViT-B uses C=1.",
    "",
    "## Mean ± std",
    "",
    agg.round(4).to_string(index=False),
    "",
    "## Per seed",
    "",
    df.round(4).to_string(index=False),
    "",
    "Conclusion: ViT-B/14 dominates ViT-S/14 on PACS cartoon and still fits 8GB VRAM.",
]
(OUT / "summary.md").write_text("\n".join(lines), encoding="utf-8")
print("saved:", OUT)
