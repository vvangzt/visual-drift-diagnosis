# -*- coding: utf-8 -*-
"""M4 v2: temperature scaling fitted on noisy source validation."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.features.dinov2 import build_model  # noqa: F401 (kept for env consistency)

FEAT_DIR = ROOT / "data" / "features"
PHOTO_CACHE = FEAT_DIR / "pacs_vitb14_336_photo_cartoon_l2.parquet"
TARGET_CACHES = {
    "cartoon": PHOTO_CACHE,
    "art_painting": FEAT_DIR / "pacs_vitb14_336_photo_art_painting_l2.parquet",
    "sketch": FEAT_DIR / "pacs_vitb14_336_photo_sketch_l2.parquet",
}
OUT = ROOT / "results" / "estimation_v2"
OUT.mkdir(parents=True, exist_ok=True)
SEVERITIES = [0.0, 0.1, 0.2, 0.3]


def stack(df):
    return np.vstack([np.asarray(x, dtype=np.float32) for x in df["embedding"].values])


def softmax(z):
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def msp(p):
    return p.max(axis=1)


def atc_threshold(scores, coverage):
    s = np.sort(np.asarray(scores, dtype=float))[::-1]
    k = max(1, min(len(s), int(round(coverage * len(s)))))
    return float(s[k - 1])


def atc_estimate(scores_src, acc_src, scores_tgt):
    thr = atc_threshold(scores_src, acc_src)
    return float((scores_tgt >= thr).mean())


def fit_temperature(logits, y):
    def nll(t):
        p = softmax(logits / t)
        return -np.log(p[np.arange(len(y)), y] + 1e-12).mean()
    return float(minimize_scalar(nll, bounds=(0.05, 20.0), method="bounded").x)


def noisy(X, sigma, seed):
    if sigma <= 0:
        return X
    rng = np.random.default_rng(seed)
    Xn = X + sigma * rng.normal(0, 1, size=X.shape).astype(np.float32)
    return Xn / np.maximum(np.linalg.norm(Xn, axis=1, keepdims=True), 1e-12)


def main():
    feats = pd.read_parquet(PHOTO_CACHE)
    photo = feats[feats.domain == "photo"].reset_index(drop=True)
    tr, va = train_test_split(photo, test_size=0.2, stratify=photo["label"], random_state=0)
    X_tr, y_tr = stack(tr), tr["label"].to_numpy()
    X_va, y_va = stack(va), va["label"].to_numpy()
    scaler = StandardScaler().fit(X_tr)
    clf = LogisticRegression(max_iter=3000, C=1.0, class_weight="balanced")
    clf.fit(scaler.transform(X_tr), y_tr)
    acc_va = float(accuracy_score(y_va, clf.predict(scaler.transform(X_va))))
    logits_va = clf.decision_function(scaler.transform(X_va))
    T_clean = fit_temperature(logits_va, y_va)

    # fit T on source val + feature noise
    all_logits, all_y = [], []
    for sigma in [0.0, 0.1, 0.2, 0.3, 0.5, 0.8]:
        for seed in [0, 1, 2]:
            Xn = noisy(X_va, sigma, 3000 + seed)
            all_logits.append(clf.decision_function(scaler.transform(Xn)))
            all_y.append(y_va)
    T_noisy = fit_temperature(np.vstack(all_logits), np.concatenate(all_y))
    print("T clean:", round(T_clean, 3), "T noisy:", round(T_noisy, 3))

    scores_va_clean = msp(softmax(logits_va))
    scores_va_noisy = msp(softmax(logits_va / T_noisy))
    rows = []
    for target, cache in TARGET_CACHES.items():
        tf = pd.read_parquet(cache)
        tgt = tf[tf.domain.astype(str) == target].reset_index(drop=True)
        X_t, y_t = stack(tgt), tgt["label"].to_numpy()
        for sev in SEVERITIES:
            X_eval = noisy(X_t, sev, 2000 + int(sev * 100))
            logits = clf.decision_function(scaler.transform(X_eval))
            true_acc = float(accuracy_score(y_t, clf.predict(scaler.transform(X_eval))))
            atc_clean = atc_estimate(scores_va_clean, acc_va, msp(softmax(logits)))
            atc_noisy = atc_estimate(scores_va_noisy, acc_va, msp(softmax(logits / T_noisy)))
            rows.append({"target": target, "severity": sev, "true_acc": true_acc,
                         "temp_clean": atc_clean, "temp_noisy": atc_noisy})
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "estimation_v2_table.csv", index=False)
    err = pd.DataFrame({
        "method": ["temp_clean", "temp_noisy"],
        "mae": [float(np.abs(df[m] - df["true_acc"]).mean()) for m in ["temp_clean", "temp_noisy"]],
        "rmse": [float(np.sqrt(((df[m] - df["true_acc"]) ** 2).mean())) for m in ["temp_clean", "temp_noisy"]],
    })
    err.to_csv(OUT / "mae_rmse.csv", index=False)
    print(err.round(4).to_string(index=False))
    summary = {"T_clean": T_clean, "T_noisy": T_noisy, "source_val_acc": acc_va,
               "mae_rmse": err.to_dict(orient="records")}
    (OUT / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    (OUT / "summary.md").write_text(
        "# M4 v2: noisy-source temperature scaling\n\n" + json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print("saved:", OUT)


if __name__ == "__main__":
    main()
