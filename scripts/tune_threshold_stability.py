# -*- coding: utf-8 -*-
"""Compare drift thresholds across seeds for the PACS MVP."""
import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.drift.detectors import make_windows, median_heuristic_gamma, mmd_rbf


def stack(df):
    return np.vstack([np.asarray(x, dtype=np.float32) for x in df["embedding"].values])


def eval_thresholds(m_s, m_t):
    m_s = np.asarray(m_s, dtype=float)
    m_t = np.asarray(m_t, dtype=float)
    n_cal = max(3, len(m_s) // 2)
    cal, hold = m_s[:n_cal], m_s[n_cal:]
    out = []
    for k in [3, 4, 5, 6, 7, 8, 10]:
        thr = cal.mean() + k * (cal.std() + 1e-12)
        first = np.flatnonzero(m_t > thr)
        delay = None if first.size == 0 else int(first[0])
        fpr = float((hold > thr).mean()) if len(hold) else 0.0
        out.append({"rule": "mean+k*std", "param": k, "delay": delay, "fpr": fpr, "threshold": thr})
    for margin in [1.0, 1.2, 1.5, 2.0]:
        thr = float(m_s.max() * margin)
        first = np.flatnonzero(m_t > thr)
        delay = None if first.size == 0 else int(first[0])
        fpr = float((m_s > thr).mean())
        out.append({"rule": "max*margin", "param": margin, "delay": delay, "fpr": fpr, "threshold": thr})
    return out


def main():
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--feature-cache", default=str(
        ROOT / "data" / "features" / "pacs_vits14_224_photo_cartoon_l2.parquet"
    ))
    p.add_argument("--out-dir", default=str(ROOT / "results" / "pacs_mvp_multiseed"))
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--window", type=int, default=256)
    p.add_argument("--step", type=int, default=128)
    args = p.parse_args()
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    feats = pd.read_parquet(args.feature_cache)
    photo = feats[feats.domain == "photo"].reset_index(drop=True)
    target = feats[feats.domain == "cartoon"].reset_index(drop=True)
    X_t = stack(target)

    rows = []
    for seed in args.seeds:
        tr, va = train_test_split(photo, test_size=0.2, stratify=photo["label"], random_state=seed)
        X_tr, X_va = stack(tr), stack(va)
        gamma = median_heuristic_gamma(X_va, X_t, seed=seed, max_samples=512)
        ws, _ = make_windows(X_tr, args.window, args.step)
        wt, _ = make_windows(X_t, args.window, args.step)
        m_s = [mmd_rbf(X_va, w, gamma) for w in ws]
        m_t = [mmd_rbf(X_va, w, gamma) for w in wt]
        print(f"seed={seed}: source max={max(m_s):.5f}, target min={min(m_t):.5f}, target mean={np.mean(m_t):.5f}")
        for r in eval_thresholds(m_s, m_t):
            r["seed"] = seed
            rows.append(r)

    df = pd.DataFrame(rows)
    df.to_csv(out / "threshold_stability.csv", index=False)
    agg = df.groupby(["rule", "param"]).agg(
        delay_mean=("delay", "mean"),
        delay_max=("delay", "max"),
        fpr_mean=("fpr", "mean"),
        fpr_max=("fpr", "max"),
        n_no_alarm=("delay", lambda s: int(s.isna().sum())),
    ).reset_index()
    agg.to_csv(out / "threshold_stability_summary.csv", index=False)
    print("\n", agg.to_string(index=False))

    # Plot FPR vs k / margin; detection delay is 0 for every setting here.
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 3.9), dpi=200)
    sub = df[df.rule == "mean+k*std"]
    for seed in args.seeds:
        s = sub[sub.seed == seed].sort_values("param")
        axes[0].plot(s["param"], s["fpr"], marker="o", lw=1.8, label=f"seed {seed}")
    axes[0].axvline(7, color="#E76F51", ls="--", lw=1.2, label="chosen k=7")
    axes[0].set_xlabel("k in mean + k·std")
    axes[0].set_ylabel("FPR")
    axes[0].set_title("mean + k·std")
    axes[0].set_ylim(-0.02, 0.45)

    sub = df[df.rule == "max*margin"]
    for seed in args.seeds:
        s = sub[sub.seed == seed].sort_values("param")
        axes[1].plot(s["param"], s["fpr"], marker="o", lw=1.8, label=f"seed {seed}")
    axes[1].set_xlabel("margin in max(source MMD) × margin")
    axes[1].set_ylabel("FPR")
    axes[1].set_title("max(source MMD) × margin")
    axes[1].set_ylim(-0.02, 0.45)

    for ax in axes:
        ax.grid(color="#E5E7EB", linewidth=0.7)
        ax.set_axisbelow(True)
        ax.legend(frameon=False, fontsize=8)
    fig.suptitle("Threshold stability across seeds (detection delay = 0 for all settings)", fontsize=12)
    fig.tight_layout()
    fig.savefig(out / "threshold_stability.png", bbox_inches="tight")
    plt.close(fig)
    print("saved:", out)


if __name__ == "__main__":
    main()
