# -*- coding: utf-8 -*-
"""Parameter sweeps for PACS MVP using cached DINOv2 features."""
import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.drift.detectors import adwin_alarms, make_windows, median_heuristic_gamma, mmd_rbf

C_VALUES = [0.001, 0.01, 0.1, 1.0, 10.0, 100.0]
SEEDS = [0, 1, 2]
WINDOW_STEPS = [(256, 128), (256, 256), (128, 64), (128, 128), (512, 256)]
ADWIN_DELTAS = [0.002, 0.01, 0.05, 0.1, 0.2, 0.5]
THRESHOLD_KS = [3.0, 4.0, 5.0]


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--feature-cache", default=str(
        ROOT / "data" / "features" / "pacs_vits14_224_photo_cartoon_l2.parquet"
    ))
    p.add_argument("--out-dir", default=str(ROOT / "results" / "param_sweep"))
    p.add_argument("--target", default="cartoon")
    return p.parse_args()


def stack(df):
    return np.vstack([np.asarray(x, dtype=np.float32) for x in df["embedding"].values])


def eval_lr(X_train, y_train, X_val, y_val, X_target, y_target, C):
    scaler = StandardScaler()
    clf = LogisticRegression(max_iter=3000, C=C, class_weight="balanced")
    clf.fit(scaler.fit_transform(X_train), y_train)
    pred_val = clf.predict(scaler.transform(X_val))
    pred_target = clf.predict(scaler.transform(X_target))
    return {
        "source_val_acc": float(accuracy_score(y_val, pred_val)),
        "source_val_f1": float(f1_score(y_val, pred_val, average="macro")),
        "target_acc": float(accuracy_score(y_target, pred_target)),
        "target_f1": float(f1_score(y_target, pred_target, average="macro")),
    }


def sweep_lr(feats, out_dir, target_domain="cartoon"):
    photo = feats[feats["domain"] == "photo"].reset_index(drop=True)
    target = feats[feats["domain"] == target_domain].reset_index(drop=True)
    X_target, y_target = stack(target), target["label"].to_numpy()
    rows = []
    for seed in SEEDS:
        tr, va = train_test_split(photo, test_size=0.2, stratify=photo["label"], random_state=seed)
        X_tr, y_tr = stack(tr), tr["label"].to_numpy()
        X_va, y_va = stack(va), va["label"].to_numpy()
        for C in C_VALUES:
            m = eval_lr(X_tr, y_tr, X_va, y_va, X_target, y_target, C)
            rows.append({"seed": seed, "C": C, **m})
            print(f"  LR seed={seed} C={C}: target_acc={m['target_acc']:.4f} source_acc={m['source_val_acc']:.4f}")
    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "lr_C.csv", index=False)

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2), dpi=200)
    for ax, metric, title in [
        (axes[0], "target_acc", f"Target accuracy (photo -> {target_domain})"),
        (axes[1], "source_val_acc", "Source validation accuracy"),
    ]:
        for seed in SEEDS:
            sub = df[df["seed"] == seed]
            ax.plot(sub["C"], sub[metric], color="#AEB7C4", lw=0.8, alpha=0.7)
        agg = df.groupby("C")[metric].agg(["mean", "std"]).reset_index()
        ax.errorbar(agg["C"], agg["mean"], yerr=agg["std"], marker="o", lw=2,
                    color="#E76F51" if metric == "target_acc" else "#1F3A5F",
                    capsize=3)
        ax.set_xscale("log")
        ax.set_xlabel("LogisticRegression C")
        ax.set_ylabel(metric)
        ax.set_title(title)
        ax.grid(color="#E5E7EB", linewidth=0.7)
        ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(out_dir / "lr_C_comparison.png", bbox_inches="tight")
    plt.close(fig)
    return df


def detect_threshold(m_s, m_t, k):
    m_s = np.asarray(m_s, dtype=float)
    m_t = np.asarray(m_t, dtype=float)
    n_cal = max(3, len(m_s) // 2)
    cal, hold = m_s[:n_cal], m_s[n_cal:]
    thr = float(cal.mean() + k * (cal.std() + 1e-12))
    alarm = next((i for i, v in enumerate(m_t) if v > thr), None)
    delay = None if alarm is None else int(alarm)
    fpr = float((hold > thr).mean()) if len(hold) else 0.0
    return delay, fpr, thr


def sweep_drift(feats, out_dir, target_domain="cartoon"):
    photo = feats[feats["domain"] == "photo"].reset_index(drop=True)
    target = feats[feats["domain"] == target_domain].reset_index(drop=True)
    tr, va = train_test_split(photo, test_size=0.2, stratify=photo["label"], random_state=0)
    X_ref, y_ref = stack(va), va["label"].to_numpy()
    X_src, y_src = stack(tr), tr["label"].to_numpy()
    X_tgt, y_tgt = stack(target), target["label"].to_numpy()
    gamma = median_heuristic_gamma(X_ref, X_tgt, seed=0, max_samples=512)

    rows = []
    m_s_store = {}
    m_t_store = {}
    for window, step in WINDOW_STEPS:
        ws, _ = make_windows(X_src, window, step)
        wt, _ = make_windows(X_tgt, window, step)
        m_s = [mmd_rbf(X_ref, w, gamma) for w in ws]
        m_t = [mmd_rbf(X_ref, w, gamma) for w in wt]
        m_s_store[(window, step)] = m_s
        m_t_store[(window, step)] = m_t
        series = np.asarray(m_s + m_t, dtype=float)
        transition = len(m_s)
        for delta in ADWIN_DELTAS:
            alarms = adwin_alarms(series, delta=delta)
            first = next((a for a in alarms if a >= transition), None)
            delay = None if first is None else int(first - transition)
            fpr = float(sum(1 for a in alarms if a < transition) / max(transition, 1))
            rows.append({
                "detector": "ADWIN", "param": delta, "window": window, "step": step,
                "delay": delay, "fpr": fpr, "threshold": np.nan,
            })
        for k in THRESHOLD_KS:
            delay, fpr, thr = detect_threshold(m_s, m_t, k)
            rows.append({
                "detector": "Threshold", "param": k, "window": window, "step": step,
                "delay": delay, "fpr": fpr, "threshold": thr,
            })
        print(f"  drift window={window} step={step}: source_mmd={np.mean(m_s):.4f} target_mmd={np.mean(m_t):.4f}")

    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "drift_detector_sweep.csv", index=False)

    # MMD signal panels
    n = len(WINDOW_STEPS)
    cols = 3
    rows_n = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows_n, cols, figsize=(13, 7), dpi=180, squeeze=False)
    for idx, (window, step) in enumerate(WINDOW_STEPS):
        ax = axes[idx // cols][idx % cols]
        m_s, m_t = m_s_store[(window, step)], m_t_store[(window, step)]
        ax.plot(range(len(m_s)), m_s, color="#1F3A5F", lw=1.5, label="source windows")
        ax.plot(range(len(m_s), len(m_s) + len(m_t)), m_t, color="#E76F51", lw=1.5, label="target windows")
        ax.axvline(len(m_s) - 0.5, color="#5B6770", linestyle="--", lw=1)
        ax.set_title(f"window={window}, step={step}")
        ax.set_xlabel("window index")
        ax.set_ylabel("MMD²")
        ax.grid(color="#E5E7EB", linewidth=0.6)
        ax.legend(frameon=False, fontsize=7)
    for j in range(n, rows_n * cols):
        axes[j // cols][j % cols].set_visible(False)
    fig.suptitle("MMD drift signal under different window/step settings", fontsize=12)
    fig.tight_layout()
    fig.savefig(out_dir / "drift_mmd_panels.png", bbox_inches="tight")
    plt.close(fig)

    # Heatmap: delay (0 best, NA = no alarm) with FPR annotation
    detector_labels = (
        [f"ADWIN δ={d}" for d in ADWIN_DELTAS]
        + [f"Threshold k={k:g}" for k in THRESHOLD_KS]
    )
    col_labels = [f"{w}/{s}" for w, s in WINDOW_STEPS]
    mat = np.full((len(detector_labels), len(WINDOW_STEPS)), np.nan)
    for i, label in enumerate(detector_labels):
        for j, (w, s) in enumerate(WINDOW_STEPS):
            if label.startswith("ADWIN"):
                delta = float(label.split("=")[1])
                row = df[(df.detector == "ADWIN") & (np.isclose(df.param, delta)) &
                         (df.window == w) & (df.step == s)].iloc[0]
            else:
                k = float(label.split("=")[1])
                row = df[(df.detector == "Threshold") & (np.isclose(df.param, k)) &
                         (df.window == w) & (df.step == s)].iloc[0]
            if pd.notna(row["delay"]):
                mat[i, j] = float(row["delay"])

    fig, ax = plt.subplots(figsize=(9.5, 5.0), dpi=200)
    masked = np.ma.masked_invalid(mat)
    cmap = plt.get_cmap("RdYlGn_r").copy()
    cmap.set_bad("#D9DEE5")
    im = ax.imshow(masked, cmap=cmap, aspect="auto")
    ax.set_xticks(range(len(col_labels)), col_labels, rotation=25, ha="right")
    ax.set_yticks(range(len(detector_labels)), detector_labels)
    ax.set_xlabel("window / step")
    ax.set_title("Drift detector comparison: delay (windows), FPR in parentheses")
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            if label_i := detector_labels[i]:
                if detector_labels[i].startswith("ADWIN"):
                    delta = float(detector_labels[i].split("=")[1])
                    row = df[(df.detector == "ADWIN") & (np.isclose(df.param, delta)) &
                             (df.window == WINDOW_STEPS[j][0]) & (df.step == WINDOW_STEPS[j][1])].iloc[0]
                else:
                    k = float(detector_labels[i].split("=")[1])
                    row = df[(df.detector == "Threshold") & (np.isclose(df.param, k)) &
                             (df.window == WINDOW_STEPS[j][0]) & (df.step == WINDOW_STEPS[j][1])].iloc[0]
                delay = "NA" if pd.isna(row["delay"]) else str(int(row["delay"]))
                ax.text(j, i, f"{delay}\n({row['fpr']:.2f})", ha="center", va="center",
                        fontsize=7.5, color="#1A1A1A")
    fig.colorbar(im, ax=ax, label="detection delay (lower is better)")
    fig.tight_layout()
    fig.savefig(out_dir / "drift_detector_heatmap.png", bbox_inches="tight")
    plt.close(fig)
    return df, m_s_store, m_t_store


def main():
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    feats = pd.read_parquet(args.feature_cache)
    print("loaded features:", feats.shape, feats["domain"].value_counts().to_dict())

    print("\n[1/2] linear probe C sweep")
    lr_df = sweep_lr(feats, out_dir, target_domain=args.target)
    print("\n[2/2] drift window/detector sweep")
    drift_df, _, _ = sweep_drift(feats, out_dir, target_domain=args.target)

    # Recommendation summary
    lr_mean = lr_df.groupby("C")[["source_val_acc", "target_acc", "target_f1"]].mean()
    lr_mean = lr_mean[lr_mean["source_val_acc"] >= 0.99]
    best_C = float(lr_mean["target_acc"].idxmax()) if len(lr_mean) else float(lr_df.groupby("C")["target_acc"].mean().idxmax())
    thr = drift_df[(drift_df.detector == "Threshold") & drift_df.delay.notna()].copy()
    if len(thr):
        best_thr = thr.sort_values(["delay", "fpr"]).iloc[0]
    else:
        best_thr = None
    aw = drift_df[(drift_df.detector == "ADWIN") & drift_df.delay.notna()]
    summary = ["# PACS MVP parameter sweeps", ""]
    summary.append(f"- Best C (source_val_acc >= 0.99, max target acc): **{best_C}**")
    summary.append(f"- LR target acc mean: {lr_mean.loc[best_C, 'target_acc']:.4f}" if best_C in lr_mean.index else "")
    summary.append("- LR results: `lr_C.csv`, `lr_C_comparison.png`")
    summary.append("- Drift results: `drift_detector_sweep.csv`, `drift_mmd_panels.png`, `drift_detector_heatmap.png`")
    if aw.empty:
        summary.append("- ADWIN: **no alarm in any setting**; do not use current ADWIN setting as the final detector.")
    else:
        summary.append(f"- ADWIN: {len(aw)} settings detected; best delay={int(aw['delay'].min())}.")
    if best_thr is not None:
        summary.append(
            f"- Threshold baseline: best delay={int(best_thr['delay'])} at "
            f"window={int(best_thr['window'])}, step={int(best_thr['step'])}, "
            f"k={best_thr['param']:g}, FPR={best_thr['fpr']:.3f}."
        )
    (out_dir / "summary.md").write_text("\n".join(summary) + "\n", encoding="utf-8")
    print("\n" + "\n".join(summary))
    print("saved to:", out_dir)


if __name__ == "__main__":
    main()
