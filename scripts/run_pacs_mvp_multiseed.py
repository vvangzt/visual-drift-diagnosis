# -*- coding: utf-8 -*-
"""Run the chosen PACS MVP configuration across multiple seeds."""
import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.diagnosis.geometry import class_conditional_mmd, prototype_displacement
from src.drift.detectors import make_windows, median_heuristic_gamma, mmd_rbf, threshold_alarm


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--feature-cache", default=str(
        ROOT / "data" / "features" / "pacs_vitb14_336_photo_cartoon_l2.parquet"
    ))
    p.add_argument("--out-dir", default=str(ROOT / "results" / "pacs_mvp_multiseed"))
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--C", type=float, default=1.0)
    p.add_argument("--window", type=int, default=256)
    p.add_argument("--step", type=int, default=128)
    p.add_argument("--threshold-k", type=float, default=7.0)
    p.add_argument("--source", default="photo")
    p.add_argument("--target", default="cartoon")
    return p.parse_args()


def stack(df):
    return np.vstack([np.asarray(x, dtype=np.float32) for x in df["embedding"].values])


def per_class_acc(y_true, y_pred, classes):
    out = {}
    for c in classes:
        m = y_true == c
        if m.any():
            out[int(c)] = float((y_pred[m] == y_true[m]).mean())
    return out


def run_one(feats, seed, args):
    photo = feats[feats["domain"] == args.source].reset_index(drop=True)
    target = feats[feats["domain"] == args.target].reset_index(drop=True)
    tr, va = train_test_split(photo, test_size=0.2, stratify=photo["label"], random_state=seed)
    X_tr, y_tr = stack(tr), tr["label"].to_numpy()
    X_va, y_va = stack(va), va["label"].to_numpy()
    X_t, y_t = stack(target), target["label"].to_numpy()
    classes = np.unique(y_tr)

    scaler = StandardScaler()
    clf = LogisticRegression(max_iter=3000, C=args.C, class_weight="balanced")
    clf.fit(scaler.fit_transform(X_tr), y_tr)
    pred_va = clf.predict(scaler.transform(X_va))
    pred_t = clf.predict(scaler.transform(X_t))
    acc_va = float(accuracy_score(y_va, pred_va))
    acc_t = float(accuracy_score(y_t, pred_t))
    f1_t = float(f1_score(y_t, pred_t, average="macro"))

    gamma = median_heuristic_gamma(X_va, X_t, seed=seed, max_samples=512)
    ws, _ = make_windows(X_tr, args.window, args.step)
    wt, _ = make_windows(X_t, args.window, args.step)
    m_s = [mmd_rbf(X_va, w, gamma) for w in ws]
    m_t = [mmd_rbf(X_va, w, gamma) for w in wt]
    delay, fpr, thr, _ = threshold_alarm(m_s, m_t, k=args.threshold_k)

    pd_oracle = prototype_displacement(X_tr, y_tr, X_t, y_t, classes=classes)
    pd_pseudo = prototype_displacement(X_tr, y_tr, X_t, pred_t, classes=classes)
    cmmd = class_conditional_mmd(X_tr, y_tr, X_t, y_t, gamma=gamma, classes=classes)
    src_c = per_class_acc(y_va, pred_va, classes)
    tgt_c = per_class_acc(y_t, pred_t, classes)
    pd_o = {r["class"]: r["pd"] for r in pd_oracle}
    pd_p = {r["class"]: r["pd"] for r in pd_pseudo}
    mmd_c = {r["class"]: r["mmd"] for r in cmmd}
    rows = []
    for c in classes:
        c = int(c)
        if c in tgt_c:
            rows.append({
                "seed": seed, "class": c,
                "pd_oracle": pd_o.get(c, np.nan),
                "pd_pseudo": pd_p.get(c, np.nan),
                "class_mmd": mmd_c.get(c, np.nan),
                "source_acc": src_c.get(c, np.nan),
                "target_acc": tgt_c.get(c, np.nan),
                "acc_drop": src_c.get(c, np.nan) - tgt_c.get(c, np.nan),
            })
    pc = pd.DataFrame(rows)
    valid = pc.dropna(subset=["pd_oracle", "acc_drop"])
    rho_o = float(spearmanr(valid["pd_oracle"], valid["acc_drop"]).statistic) if len(valid) >= 3 else np.nan
    valid = pc.dropna(subset=["pd_pseudo", "acc_drop"])
    rho_p = float(spearmanr(valid["pd_pseudo"], valid["acc_drop"]).statistic) if len(valid) >= 3 else np.nan

    return {
        "seed": seed,
        "source_val_acc": acc_va,
        "target_acc": acc_t,
        "target_macro_f1": f1_t,
        "mean_pd_oracle": float(pc["pd_oracle"].mean()),
        "mean_pd_pseudo": float(pc["pd_pseudo"].mean()),
        "spearman_oracle": rho_o,
        "spearman_pseudo": rho_p,
        "drift_delay": delay,
        "drift_fpr": fpr,
        "drift_threshold": thr,
        "n_source_train": len(tr),
        "n_source_val": len(va),
        "n_target": len(target),
    }, pc


def main():
    args = parse_args()
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    feats = pd.read_parquet(args.feature_cache)
    print("features:", feats.shape, feats["domain"].value_counts().to_dict())

    rows, per_class = [], []
    for seed in args.seeds:
        row, pc = run_one(feats, seed, args)
        rows.append(row)
        per_class.append(pc)
        print(f"seed={seed}: target_acc={row['target_acc']:.4f} f1={row['target_macro_f1']:.4f} "
              f"delay={row['drift_delay']} fpr={row['drift_fpr']:.3f} "
              f"rho_o={row['spearman_oracle']:.3f} rho_p={row['spearman_pseudo']:.3f}")

    df = pd.DataFrame(rows)
    pcdf = pd.concat(per_class, ignore_index=True)
    df.to_csv(out / "per_seed.csv", index=False)
    pcdf.to_csv(out / "per_class_by_seed.csv", index=False)
    pc_mean = pcdf.groupby("class").agg(["mean", "std"]).reset_index()
    pc_mean.columns = ["class"] + [f"{a}_{b}" for a, b in pc_mean.columns[1:]]
    pc_mean.to_csv(out / "per_class_mean.csv", index=False)

    numeric = ["target_acc", "target_macro_f1", "mean_pd_oracle", "mean_pd_pseudo",
               "spearman_oracle", "spearman_pseudo", "drift_delay", "drift_fpr"]
    summary = df[numeric].agg(["mean", "std"]).T
    summary.to_csv(out / "summary_mean_std.csv")
    print("\nmean ± std:")
    print(summary)

    # Seed stability plot
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 3.9), dpi=200)
    panels = [
        ("target_acc", "Target accuracy", "#E76F51"),
        ("target_macro_f1", "Target macro-F1", "#E76F51"),
        ("spearman_pseudo", "Spearman: pseudo PD vs acc drop", "#1F3A5F"),
    ]
    for ax, (key, title, color) in zip(axes, panels):
        ax.plot(df["seed"], df[key], marker="o", lw=2, color=color)
        ax.axhline(df[key].mean(), color="#9AA3AF", ls="--", lw=1,
                   label=f"mean={df[key].mean():.3f}")
        ax.set_xticks(df["seed"])
        ax.set_xlabel("seed")
        ax.set_title(title)
        ax.grid(color="#E5E7EB", linewidth=0.7)
        ax.set_axisbelow(True)
        ax.legend(frameon=False, fontsize=8)
    fig.suptitle(f"PACS MVP stability across seeds (C={args.C:g}, threshold k={args.threshold_k:g})", fontsize=12)
    fig.tight_layout()
    fig.savefig(out / "seed_stability.png", bbox_inches="tight")
    plt.close(fig)

    lines = [
        "# PACS MVP multi-seed",
        "",
        f"- Seeds: {args.seeds}",
        f"- C: {args.C}",
        f"- Drift: threshold, window={args.window}, step={args.step}, k={args.threshold_k}",
        "",
        "## Mean ± std",
        "",
        summary.round(4).to_string(),
        "",
        "## Per seed",
        "",
        df.round(4).to_string(index=False),
        "",
        "Files: `per_seed.csv`, `per_class_by_seed.csv`, `per_class_mean.csv`, `seed_stability.png`.",
    ]
    (out / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    print("\nsaved:", out)


if __name__ == "__main__":
    main()
