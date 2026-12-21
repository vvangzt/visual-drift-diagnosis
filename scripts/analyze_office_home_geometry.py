# -*- coding: utf-8 -*-
"""Diagnose why M2 geometry ranking is weak on Office-Home (65 classes)."""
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

CACHE = ROOT / "data" / "features" / "office_home_vitb14_336_l2.parquet"
OUT = ROOT / "results" / "office_home"
SEEDS = [0, 1, 2]
MIN_CLASS_COUNT = 10


def norm_domain(s):
    return str(s).strip().lower().replace(" ", "_").replace("-", "_")


def stack(df):
    return np.vstack([np.asarray(x, dtype=np.float32) for x in df["embedding"].values])


def spearman_or_nan(a, b):
    if len(a) < 3 or np.allclose(a, a[0]) or np.allclose(b, b[0]):
        return float("nan")
    return float(spearmanr(a, b).statistic)


def main():
    df = pd.read_parquet(CACHE)
    df["domain"] = df["domain"].map(norm_domain)
    domains = sorted(df["domain"].unique())
    source_domain = "real_world" if "real_world" in domains else domains[0]
    target_domains = [d for d in domains if d != source_domain]
    counts = df.groupby(["domain", "label"]).size()

    diag_rows, per_class_parts = [], []
    for target_domain in target_domains:
        valid = sorted(set(counts.loc[source_domain][counts.loc[source_domain] >= MIN_CLASS_COUNT].index) &
                       set(counts.loc[target_domain][counts.loc[target_domain] >= MIN_CLASS_COUNT].index))
        src_all = df[(df.domain == source_domain) & df.label.isin(valid)].reset_index(drop=True)
        tgt = df[(df.domain == target_domain) & df.label.isin(valid)].reset_index(drop=True)
        X_t, y_t = stack(tgt), tgt["label"].to_numpy()
        for seed in SEEDS:
            tr, va = train_test_split(src_all, test_size=0.2, stratify=src_all["label"], random_state=seed)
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
            rows = []
            for c in classes:
                c = int(c)
                if c not in pt_true or c not in pt_pseudo or c not in ps or not np.any(y_va == c):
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
                rows.append({
                    "target": target_domain, "seed": seed, "class": c,
                    "source_acc": src_acc, "target_acc": tgt_acc, "acc_drop": src_acc - tgt_acc,
                    "pd_oracle": pd_o, "pd_pseudo": pd_p, "cos_oracle": cos_o, "cos_pseudo": cos_p,
                    "n_target_pseudo": int((pred_t == c).sum()),
                })
            pc = pd.DataFrame(rows)
            per_class_parts.append(pc)
            n = len(pc)
            n_zero = int((pc["acc_drop"] <= 1e-9).sum())
            n_ceil = int((pc["target_acc"] >= 1.0 - 1e-9).sum())
            nz = pc[pc["acc_drop"] > 1e-6]
            # class count weighted / unweighted summary
            diag_rows.append({
                "target": target_domain, "seed": seed, "n_classes": n,
                "target_acc": float(accuracy_score(y_t, pred_t)),
                "n_zero_drop": n_zero, "frac_zero_drop": n_zero / max(n, 1),
                "n_ceiling_target": n_ceil, "frac_ceiling_target": n_ceil / max(n, 1),
                "acc_drop_mean": float(pc["acc_drop"].mean()),
                "acc_drop_median": float(pc["acc_drop"].median()),
                "acc_drop_max": float(pc["acc_drop"].max()),
                "rho_pd_oracle_all": spearman_or_nan(pc["pd_oracle"].values, pc["acc_drop"].values),
                "rho_pd_pseudo_all": spearman_or_nan(pc["pd_pseudo"].values, pc["acc_drop"].values),
                "rho_cos_oracle_all": spearman_or_nan(pc["cos_oracle"].values, pc["acc_drop"].values),
                "rho_cos_pseudo_all": spearman_or_nan(pc["cos_pseudo"].values, pc["acc_drop"].values),
                "n_nonzero_drop": len(nz),
                "rho_pd_oracle_nz": spearman_or_nan(nz["pd_oracle"].values, nz["acc_drop"].values),
                "rho_pd_pseudo_nz": spearman_or_nan(nz["pd_pseudo"].values, nz["acc_drop"].values),
                "rho_cos_oracle_nz": spearman_or_nan(nz["cos_oracle"].values, nz["acc_drop"].values),
                "rho_cos_pseudo_nz": spearman_or_nan(nz["cos_pseudo"].values, nz["acc_drop"].values),
            })
            print(f"{target_domain} seed {seed}: n={n} zero_drop={n_zero} ceiling={n_ceil} "
                  f"rho_all={diag_rows[-1]['rho_pd_oracle_all']:.3f} "
                  f"rho_nz={diag_rows[-1]['rho_pd_oracle_nz']} (n_nz={len(nz)})")

    diag = pd.DataFrame(diag_rows)
    diag.to_csv(OUT / "geometry_diagnostics.csv", index=False)
    per_class = pd.concat(per_class_parts, ignore_index=True)
    per_class.to_csv(OUT / "geometry_per_class.csv", index=False)
    agg = diag.groupby("target").mean(numeric_only=True).reset_index()
    print("\nAggregate diagnostics (mean over seeds):")
    print(agg.round(3).to_string(index=False))
    summary = {"diagnostics": agg.to_dict(orient="records")}
    (OUT / "geometry_diagnostics_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, default=float), encoding="utf-8"
    )
    print("saved:", OUT / "geometry_diagnostics.csv")


if __name__ == "__main__":
    main()
