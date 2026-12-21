# -*- coding: utf-8 -*-
"""Compare 224 vs 336 and C choices for the PACS MVP."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(r"D:\视觉大作业")
RUNS = {
    "224 / C0.1": ROOT / "results" / "pacs_mvp_multiseed_224_c0.1",
    "336 / C0.1": ROOT / "results" / "pacs_mvp_multiseed_336",
    "336 / C10": ROOT / "results" / "pacs_mvp_multiseed_336_c10",
}
OUT = ROOT / "results" / "resolution_comparison"
OUT.mkdir(parents=True, exist_ok=True)

metrics = ["target_acc", "target_macro_f1", "spearman_pseudo", "mean_pd_oracle", "mean_pd_pseudo"]
rows = []
for label, path in RUNS.items():
    df = pd.read_csv(path / "per_seed.csv")
    for _, r in df.iterrows():
        row = {"setting": label, "seed": int(r["seed"]), **{m: r[m] for m in metrics}}
        row["pd_pseudo_gap"] = abs(row["mean_pd_pseudo"] - row["mean_pd_oracle"])
        rows.append(row)
df = pd.DataFrame(rows)
df.to_csv(OUT / "resolution_per_seed.csv", index=False)
agg = df.groupby("setting")[metrics + ["pd_pseudo_gap"]].agg(["mean", "std"]).reset_index()
agg.to_csv(OUT / "resolution_summary.csv", index=False)
print(agg.round(4).to_string(index=False))

labels = list(RUNS)
colors = ["#1F3A5F", "#E76F51", "#2A9D8F"]
fig, axes = plt.subplots(1, 4, figsize=(15, 3.8), dpi=200)
plot_specs = [
    ("target_acc", "Target accuracy"),
    ("target_macro_f1", "Target macro-F1"),
    ("spearman_pseudo", "Spearman: pseudo PD vs acc drop"),
    ("pd_pseudo_gap", "|pseudo PD - oracle PD| (lower better)"),
]
for ax, (key, title) in zip(axes, plot_specs):
    for i, (label, color) in enumerate(zip(labels, colors)):
        s = df[df.setting == label]
        x = np.full(len(s), i) + np.linspace(-0.09, 0.09, len(s))
        ax.scatter(x, s[key], s=30, color=color, alpha=0.8, zorder=3)
        mean = s[key].mean()
        ax.hlines(mean, i - 0.24, i + 0.24, color="#111827", lw=2, zorder=4)
    ax.set_xticks(range(len(labels)), labels, rotation=15, ha="right")
    ax.set_title(title, fontsize=9.5)
    ax.grid(color="#E5E7EB", linewidth=0.7)
    ax.set_axisbelow(True)
fig.suptitle("PACS MVP: ViT-S/14 resolution and C comparison (3 seeds, mean line)", fontsize=12)
fig.tight_layout()
fig.savefig(OUT / "resolution_comparison.png", bbox_inches="tight")
plt.close(fig)

lines = [
    "# PACS MVP: resolution and C comparison",
    "",
    "## Mean ± std",
    "",
    agg.round(4).to_string(index=False),
    "",
    "## Per seed",
    "",
    df.round(4).to_string(index=False),
    "",
    "Chosen main: **336 / C10** (best target accuracy, low variance).",
    "Alternative: **336 / C0.1** (best macro-F1 and pseudo Spearman).",
    "Fast baseline: **224 / C0.1**.",
]
(OUT / "summary.md").write_text("\n".join(lines), encoding="utf-8")
print("saved:", OUT)
