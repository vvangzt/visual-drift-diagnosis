# -*- coding: utf-8 -*-
"""M4 label-free performance estimation on PACS (ViT-B/14)."""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

FEAT_DIR = ROOT / "data" / "features"
PHOTO_CACHE = FEAT_DIR / "pacs_vitb14_336_photo_cartoon_l2.parquet"
TARGET_CACHES = {
    "cartoon": PHOTO_CACHE,
    "art_painting": FEAT_DIR / "pacs_vitb14_336_photo_art_painting_l2.parquet",
    "sketch": FEAT_DIR / "pacs_vitb14_336_photo_sketch_l2.parquet",
}
OUT = ROOT / "results" / "estimation_mvp"
OUT.mkdir(parents=True, exist_ok=True)
SEVERITIES = [0.0, 0.1, 0.2, 0.3]


def stack(df):
    return np.vstack([np.asarray(x, dtype=np.float32) for x in df["embedding"].values])


def softmax(z):
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def msp(probs):
    return probs.max(axis=1)


def neg_entropy(probs):
    return (probs * np.log(probs + 1e-12)).sum(axis=1)


def atc_threshold(scores, coverage):
    s = np.sort(np.asarray(scores, dtype=float))[::-1]
    k = max(1, min(len(s), int(round(coverage * len(s)))))
    return float(s[k - 1])


def atc_estimate(scores_src, acc_src, scores_tgt):
    thr = atc_threshold(scores_src, acc_src)
    return float((scores_tgt >= thr).mean()), thr


def fit_temperature(logits, y):
    def nll(t):
        p = softmax(logits / t)
        return -np.log(p[np.arange(len(y)), y] + 1e-12).mean()
    res = minimize_scalar(nll, bounds=(0.05, 20.0), method="bounded")
    return float(res.x)


def noisy(X, sigma, seed):
    if sigma <= 0:
        return X
    rng = np.random.default_rng(seed)
    z = rng.normal(0, 1, size=X.shape).astype(np.float32)
    Xn = X + sigma * z
    return Xn / np.maximum(np.linalg.norm(Xn, axis=1, keepdims=True), 1e-12)


def distances_to_protos(X, protos):
    sims = X @ protos.T
    return 1.0 - sims.max(axis=1)


def main():
    feats = pd.read_parquet(PHOTO_CACHE)
    photo = feats[feats.domain == "photo"].reset_index(drop=True)
    tr, va = train_test_split(photo, test_size=0.2, stratify=photo["label"], random_state=0)
    X_tr, y_tr = stack(tr), tr["label"].to_numpy()
    X_va, y_va = stack(va), va["label"].to_numpy()
    scaler = StandardScaler()
    clf = LogisticRegression(max_iter=3000, C=1.0, class_weight="balanced")
    clf.fit(scaler.fit_transform(X_tr), y_tr)
    classes = clf.classes_
    acc_va = float(accuracy_score(y_va, clf.predict(scaler.transform(X_va))))
    print("source val acc:", acc_va)

    # source prototypes in L2 feature space
    protos = np.stack([X_tr[y_tr == c].mean(axis=0) for c in classes])
    protos = protos / np.maximum(np.linalg.norm(protos, axis=1, keepdims=True), 1e-12)

    # temperature scaling on source val
    logits_va = clf.decision_function(scaler.transform(X_va))
    T = fit_temperature(logits_va, y_va)
    probs_va_raw = softmax(logits_va)
    probs_va_cal = softmax(logits_va / T)
    print("temperature:", T)

    # calibration data for kNN/hybrid: source val + feature noise
    cal_sigmas = [0.0, 0.05, 0.1, 0.2, 0.3, 0.5, 0.8]
    cal_rows = []
    dist_cal, correct_cal = [], []
    for sigma in cal_sigmas:
        for seed in [0, 1, 2]:
            Xn = noisy(X_va, sigma, 1000 + seed)
            pred = clf.predict(scaler.transform(Xn))
            c = (pred == y_va).astype(float)
            d = distances_to_protos(Xn, protos)
            dist_cal.append(d); correct_cal.append(c)
            # set-level estimates for hybrid
            p_raw = softmax(clf.decision_function(scaler.transform(Xn)))
            atc_n, _ = atc_estimate(msp(probs_va_raw), acc_va, msp(p_raw))
            cal_rows.append({"sigma": sigma, "seed": seed, "true_acc": float(c.mean()), "atc": atc_n})
    dist_cal = np.concatenate(dist_cal)
    correct_cal = np.concatenate(correct_cal)
    iso = IsotonicRegression(increasing=False, out_of_bounds="clip")
    iso.fit(dist_cal, correct_cal)
    # hybrid fit using set-level ATC + kNN on calibration points
    cal_df = pd.DataFrame(cal_rows)
    cal_df["knn"] = [float(iso.predict(distances_to_protos(noisy(X_va, s, 1000 + sd), protos)).mean())
                     for s, sd in zip(cal_df["sigma"], cal_df["seed"])]
    hybrid = LinearRegression().fit(cal_df[["atc", "knn"]].values, cal_df["true_acc"].values)

    rows = []
    for target, cache in TARGET_CACHES.items():
        tf = pd.read_parquet(cache)
        tf["domain"] = tf["domain"].astype(str)
        tgt = tf[tf.domain == target].reset_index(drop=True)
        X_t, y_t = stack(tgt), tgt["label"].to_numpy()
        for sev in SEVERITIES:
            X_eval = noisy(X_t, sev, 2000 + int(sev * 100))
            logits = clf.decision_function(scaler.transform(X_eval))
            probs_raw = softmax(logits)
            probs_cal = softmax(logits / T)
            pred = classes[probs_raw.argmax(axis=1)]
            true_acc = float(accuracy_score(y_t, pred))

            atc_msp, _ = atc_estimate(msp(probs_va_raw), acc_va, msp(probs_raw))
            atc_ent, _ = atc_estimate(neg_entropy(probs_va_raw), acc_va, neg_entropy(probs_raw))
            atc_temp, _ = atc_estimate(msp(probs_va_cal), acc_va, msp(probs_cal))
            d_t = distances_to_protos(X_eval, protos)
            knn_est = float(iso.predict(d_t).mean())
            hybrid_est = float(np.clip(hybrid.predict([[atc_msp, knn_est]])[0], 0.0, 1.0))
            rows.append({
                "target": target, "severity": sev, "n": len(y_t), "true_acc": true_acc,
                "atc_msp": atc_msp, "atc_entropy": atc_ent, "temp_atc": atc_temp,
                "knn": knn_est, "hybrid": hybrid_est,
            })
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "estimation_table.csv", index=False)

    methods = ["atc_msp", "atc_entropy", "temp_atc", "knn", "hybrid"]
    err = pd.DataFrame({
        "method": methods,
        "mae": [float(np.abs(df[m] - df["true_acc"]).mean()) for m in methods],
        "rmse": [float(np.sqrt(((df[m] - df["true_acc"]) ** 2).mean())) for m in methods],
    })
    err.to_csv(OUT / "mae_rmse.csv", index=False)
    print(err.round(4).to_string(index=False))

    # curves
    targets = list(TARGET_CACHES)
    fig, axes = plt.subplots(1, 3, figsize=(14, 3.8), dpi=200)
    for ax, target in zip(axes, targets):
        sub = df[df.target == target]
        ax.plot(sub["severity"], sub["true_acc"], "o-", color="#111827", lw=2.2, label="true")
        for m, color in [("atc_msp", "#1F3A5F"), ("temp_atc", "#E76F51"), ("knn", "#2A9D8F"), ("hybrid", "#6D597A")]:
            ax.plot(sub["severity"], sub[m], "o--", color=color, lw=1.4, label=m)
        ax.set_title(target)
        ax.set_xlabel("feature noise severity")
        ax.set_ylabel("accuracy")
        ax.grid(color="#E5E7EB", linewidth=0.7)
        ax.set_axisbelow(True)
        ax.legend(frameon=False, fontsize=7)
    fig.suptitle("M4 label-free performance estimation (ViT-B/14, PACS)", fontsize=12)
    fig.tight_layout()
    fig.savefig(OUT / "estimation_curves.png", bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 3.8), dpi=200)
    x = np.arange(len(err))
    ax.bar(x, err["mae"], color="#1F3A5F")
    for i, v in enumerate(err["mae"]):
        ax.text(i, v + 0.005, f"{v:.3f}", ha="center", fontsize=8)
    ax.set_xticks(x, err["method"], rotation=15)
    ax.set_ylabel("MAE")
    ax.set_title("M4 estimation error (lower better)")
    ax.grid(axis="y", color="#E5E7EB", linewidth=0.7)
    ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(OUT / "mae_comparison.png", bbox_inches="tight")
    plt.close(fig)

    summary = {
        "temperature": T,
        "source_val_acc": acc_va,
        "mae_rmse": err.to_dict(orient="records"),
        "n_points": len(df),
    }
    (OUT / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    lines = [
        "# M4 Label-free performance estimation",
        "",
        f"Source val acc: {acc_va:.4f}; temperature: {T:.4f}",
        "",
        "## MAE / RMSE",
        "",
        err.round(4).to_string(index=False),
        "",
        "## Per target/severity",
        "",
        df.round(4).to_string(index=False),
    ]
    (OUT / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    print("saved:", OUT)


if __name__ == "__main__":
    main()
