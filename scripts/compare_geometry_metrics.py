# -*- coding: utf-8 -*-
"""Compare PD_c against prototype cosine distance on PACS target domains."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

FEAT = ROOT / "data" / "features"
CACHES = {
    "cartoon": FEAT / "pacs_vitb14_336_photo_cartoon_l2.parquet",
    "art_painting": FEAT / "pacs_vitb14_336_photo_art_painting_l2.parquet",
    "sketch": FEAT / "pacs_vitb14_336_photo_sketch_l2.parquet",
}
OUT = ROOT / "results" / "geometry_metric_comparison"
OUT.mkdir(parents=True, exist_ok=True)
SEEDS = [0, 1, 2]


def stack(df):
    return np.vstack([np.asarray(x, dtype=np.float32) for x in df["embedding"].values])


def rho(a, b):
    if len(a) < 3 or np.allclose(a, a[0]) or np.allclose(b, b[0]):
        return float("nan")
    return float(spearmanr(a, b).statistic)


def main():
    rows = []
    for target, cache in CACHES.items():
        feats = pd.read_parquet(cache)
        photo = feats[feats.domain == "photo"].reset_index(drop=True)
        tgt = feats[feats.domain.astype(str) == target].reset_index(drop=True)
        X_t, y_t = stack(tgt), tgt["label"].to_numpy()
        for seed in SEEDS:
            tr, va = train_test_split(photo, test_size=0.2, stratify=photo["label"], random_state=seed)
            X_tr, y_tr = stack(tr), tr["label"].to_numpy()
            X_va, y_va = stack(va), va["label"].to_numpy()
            scaler = StandardScaler().fit(X_tr)
            clf = LogisticRegression(max_iter=3000, C=1.0, class_weight="balanced")
            clf.fit(scaler.transform(X_tr), y_tr)
            classes = clf.classes_
            pred_va = clf.predict(scaler.transform(X_va))
            pred_t = clf.predict(scaler.transform(X_t))
            ps = {int(c): X_tr[y_tr == c].mean(axis=0) for c in classes if np.any(y_tr == c)}
            pt_true = {int(c): X_t[y_t == c].mean(axis=0) for c in classes if np.any(y_t == c)}
            pt_pseudo = {int(c): X_t[pred_t == c].mean(axis=0) for c in classes if np.any(pred_t == c)}
            pc = []
            for c in classes:
                c = int(c)
                if c not in pt_true or c not in pt_pseudo or not np.any(y_va == c):
                    continue
                src_acc = float((pred_va[y_va == c] == y_va[y_va == c]).mean())
                tgt_acc = float((pred_t[y_t == c] == y_t[y_t == c]).mean())
                intra = np.linalg.norm(X_tr[y_tr == c] - ps[c], axis=1).mean()
                pd_o = float(np.linalg.norm(pt_true[c] - ps[c]) / max(intra, 1e-8))
                pd_p = float(np.linalg.norm(pt_pseudo[c] - ps[c]) / max(intra, 1e-8))
                cos_o = float(1.0 - np.dot(pt_true[c], ps[c]) /
                              max(np.linalg.norm(pt_true[c]) * np.linalg.norm(ps[c]), 1e-8))
                cos_p = float(1.0 - np.dot(pt_pseudo[c], ps[c]) /
                              max(np.linalg.norm(pt_pseudo[c]) * np.linalg.norm(ps[c]), 1e-8))
                euc_o = float(np.linalg.norm(pt_true[c] - ps[c]))
                euc_p = float(np.linalg.norm(pt_pseudo[c] - ps[c]))
                pc.append({"class": c, "acc_drop": src_acc - tgt_acc,
                           "pd_oracle": pd_o, "pd_pseudo": pd_p,
                           "cos_oracle": cos_o, "cos_pseudo": cos_p,
                           "euc_oracle": euc_o, "euc_pseudo": euc_p})
            pc = pd.DataFrame(pc)
            rows.append({
                "target": target, "seed": seed, "n_classes": len(pc),
                "target_acc": float(accuracy_score(y_t, pred_t)),
                "rho_pd_oracle": rho(pc["pd_oracle"].values, pc["acc_drop"].values),
                "rho_pd_pseudo": rho(pc["pd_pseudo"].values, pc["acc_drop"].values),
                "rho_cos_oracle": rho(pc["cos_oracle"].values, pc["acc_drop"].values),
                "rho_cos_pseudo": rho(pc["cos_pseudo"].values, pc["acc_drop"].values),
                "rho_euc_oracle": rho(pc["euc_oracle"].values, pc["acc_drop"].values),
                "rho_euc_pseudo": rho(pc["euc_pseudo"].values, pc["acc_drop"].values),
            })
            print(f"{target} seed {seed}: acc={rows[-1]['target_acc']:.4f} "
                  f"PD={rows[-1]['rho_pd_oracle']:.3f}/{rows[-1]['rho_pd_pseudo']:.3f} "
                  f"cos={rows[-1]['rho_cos_oracle']:.3f}/{rows[-1]['rho_cos_pseudo']:.3f} "
                  f"euc={rows[-1]['rho_euc_oracle']:.3f}/{rows[-1]['rho_euc_pseudo']:.3f}")
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "pacs_geometry_metrics.csv", index=False)
    agg = df.groupby("target").agg(
        n_classes=("n_classes", "first"),
        target_acc=("target_acc", "mean"),
        pd_oracle=("rho_pd_oracle", "mean"), pd_pseudo=("rho_pd_pseudo", "mean"),
        cos_oracle=("rho_cos_oracle", "mean"), cos_pseudo=("rho_cos_pseudo", "mean"),
        euc_oracle=("rho_euc_oracle", "mean"), euc_pseudo=("rho_euc_pseudo", "mean"),
    ).reset_index()
    agg.to_csv(OUT / "pacs_geometry_summary.csv", index=False)
    print("\nSummary:")
    print(agg.round(3).to_string(index=False))
    (OUT / "summary.json").write_text(json.dumps(agg.to_dict(orient="records"), ensure_ascii=False, indent=2),
                                      encoding="utf-8")


if __name__ == "__main__":
    main()
