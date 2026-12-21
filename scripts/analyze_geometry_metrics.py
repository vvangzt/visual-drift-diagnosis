# -*- coding: utf-8 -*-
"""Unified geometry diagnostic study across PACS, PACS corruptions, and Office-Home."""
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
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.metrics.pairwise import rbf_kernel
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.drift.detectors import median_heuristic_gamma  # noqa: E402

FEAT = ROOT / "data" / "features"
PACS_CACHES = {
    "cartoon": FEAT / "pacs_vitb14_336_photo_cartoon_l2.parquet",
    "art_painting": FEAT / "pacs_vitb14_336_photo_art_painting_l2.parquet",
    "sketch": FEAT / "pacs_vitb14_336_photo_sketch_l2.parquet",
}
OFFICE_CACHE = FEAT / "office_home_vitb14_336_l2.parquet"
CORR_DIR = FEAT / "corruption_vitb14_336"
OUT = ROOT / "results" / "geometry_study"
OUT.mkdir(parents=True, exist_ok=True)
SEEDS = [0, 1, 2]
METRICS = ["pd", "cos", "euc", "fisher", "mmd"]


def stack(df):
    return np.vstack([np.asarray(x, dtype=np.float32) for x in df["embedding"].values])


def norm_domain(s):
    return str(s).strip().lower().replace(" ", "_").replace("-", "_")


def intra_stats(X):
    mu = X.mean(axis=0)
    dist = np.linalg.norm(X - mu, axis=1)
    return mu, float(dist.mean()), float((dist ** 2).mean())


def class_mmd(A, B, gamma):
    if len(A) < 2 or len(B) < 2:
        return float("nan")
    kaa = rbf_kernel(A, A, gamma=gamma)
    kbb = rbf_kernel(B, B, gamma=gamma)
    kab = rbf_kernel(A, B, gamma=gamma)
    return float(kaa.mean() + kbb.mean() - 2.0 * kab.mean())


def build_points(dataset, condition, target, seed, X_tr, y_tr, pred_va, y_va, X_t, y_t, pred_t, classes, gamma):
    rows = []
    for c in classes:
        c = int(c)
        src_mask = y_tr == c
        src_val_mask = y_va == c
        tgt_true_mask = y_t == c
        tgt_pseudo_mask = pred_t == c
        if src_mask.sum() < 2 or src_val_mask.sum() < 1 or tgt_true_mask.sum() < 2:
            continue
        Xs = X_tr[src_mask]
        mu_s, intra_s, var_s = intra_stats(Xs)
        src_acc = float((pred_va[src_val_mask] == y_va[src_val_mask]).mean())
        tgt_acc = float((pred_t[tgt_true_mask] == y_t[tgt_true_mask]).mean())

        def metrics_for(mask):
            if mask.sum() < 2:
                return {k: np.nan for k in METRICS} | {"var_t": np.nan, "intra_t": np.nan, "n_pseudo": int(mask.sum())}
            Xt = X_t[mask]
            mu_t, intra_t, var_t = intra_stats(Xt)
            diff = mu_t - mu_s
            d = float(np.linalg.norm(diff))
            cos = float(1.0 - np.dot(mu_t, mu_s) /
                        max(np.linalg.norm(mu_t) * np.linalg.norm(mu_s), 1e-8))
            pd = float(d / max(intra_s, 1e-8))
            fisher = float(d / np.sqrt(max(0.5 * (var_s + var_t), 1e-8)))
            mmd = class_mmd(Xs, Xt, gamma)
            return {"pd": pd, "cos": cos, "euc": d, "fisher": fisher, "mmd": mmd,
                    "var_t": var_t, "intra_t": intra_t, "n_pseudo": int(mask.sum())}

        mo = metrics_for(tgt_true_mask)
        mp = metrics_for(tgt_pseudo_mask)
        row = {
            "dataset": dataset, "condition": condition, "target": target, "seed": seed,
            "class": c, "n_source": int(src_mask.sum()), "n_target": int(tgt_true_mask.sum()),
            "source_acc": src_acc, "target_acc": tgt_acc, "acc_drop": src_acc - tgt_acc,
            "source_intra": intra_s, "source_var": var_s,
        }
        for k in METRICS:
            row[f"{k}_oracle"] = mo[k]
            row[f"{k}_pseudo"] = mp[k]
        row["n_target_pseudo"] = mp["n_pseudo"]
        row["target_intra_oracle"] = mo["intra_t"]
        rows.append(row)
    return rows


def safe_rho(x, y):
    if len(x) < 3:
        return float("nan")
    x = np.asarray(x, dtype=float); y = np.asarray(y, dtype=float)
    if np.all(~np.isfinite(x)) or np.all(~np.isfinite(y)) or np.allclose(x, x[0]) or np.allclose(y, y[0]):
        return float("nan")
    r = spearmanr(x, y).statistic
    return float(r) if np.isfinite(r) else float("nan")


def main():
    rows = []

    # 1) PACS clean: 3 targets x 3 seeds (main re-split protocol)
    for target, cache in PACS_CACHES.items():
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
            pred_va = clf.predict(scaler.transform(X_va))
            pred_t = clf.predict(scaler.transform(X_t))
            gamma = median_heuristic_gamma(X_tr, X_t, seed=seed)
            rows += build_points("pacs_clean", f"{target}_seed{seed}", target, seed,
                                 X_tr, y_tr, pred_va, y_va, X_t, y_t, pred_t, clf.classes_, gamma)
        print("pacs_clean", target, "done")

    # 2) PACS corruption: one probe on cache split; clean + 20 corrupted conditions
    cache = PACS_CACHES["cartoon"]
    feats = pd.read_parquet(cache)
    photo = feats[feats.domain == "photo"].reset_index(drop=True)
    tr = photo[photo.split == "source_train"].reset_index(drop=True)
    va = photo[photo.split == "source_val"].reset_index(drop=True)
    X_tr, y_tr = stack(tr), tr["label"].to_numpy()
    X_va, y_va = stack(va), va["label"].to_numpy()
    scaler = StandardScaler().fit(X_tr)
    clf = LogisticRegression(max_iter=3000, C=1.0, class_weight="balanced")
    clf.fit(scaler.transform(X_tr), y_tr)
    pred_va = clf.predict(scaler.transform(X_va))
    tgt0 = feats[feats.domain == "cartoon"].reset_index(drop=True)
    X_t0, y_t0 = stack(tgt0), tgt0["label"].to_numpy()
    gamma0 = median_heuristic_gamma(X_tr, X_t0, seed=0)
    rows += build_points("pacs_corruption", "clean", "cartoon", 0,
                         X_tr, y_tr, pred_va, y_va, X_t0, y_t0,
                         clf.predict(scaler.transform(X_t0)), clf.classes_, gamma0)
    corr_files = sorted(CORR_DIR.glob("corr_*_s*.parquet"))
    for path in corr_files:
        body = path.stem[len("corr_"):]
        corruption, sev = body.rsplit("_s", 1)
        df = pd.read_parquet(path)
        tg = df[df.split == "target_test"].reset_index(drop=True)
        X_t, y_t = stack(tg), tg["label"].to_numpy()
        gamma = median_heuristic_gamma(X_tr, X_t, seed=0)
        rows += build_points("pacs_corruption", f"{corruption}_s{sev}", "cartoon", 0,
                             X_tr, y_tr, pred_va, y_va, X_t, y_t,
                             clf.predict(scaler.transform(X_t)), clf.classes_, gamma)
    print("pacs_corruption", len(corr_files) + 1, "conditions done")

    # 3) Office-Home: Real World -> 3 targets x 3 seeds
    df = pd.read_parquet(OFFICE_CACHE)
    df["domain"] = df["domain"].map(norm_domain)
    source_domain = "real_world" if "real_world" in df["domain"].unique() else sorted(df["domain"].unique())[0]
    target_domains = [d for d in sorted(df["domain"].unique()) if d != source_domain]
    counts = df.groupby(["domain", "label"]).size()
    for target in target_domains:
        valid = sorted(set(counts.loc[source_domain][counts.loc[source_domain] >= 10].index) &
                       set(counts.loc[target][counts.loc[target] >= 10].index))
        src = df[(df.domain == source_domain) & df.label.isin(valid)].reset_index(drop=True)
        tgt = df[(df.domain == target) & df.label.isin(valid)].reset_index(drop=True)
        X_t, y_t = stack(tgt), tgt["label"].to_numpy()
        for seed in SEEDS:
            tr, va = train_test_split(src, test_size=0.2, stratify=src["label"], random_state=seed)
            X_tr_o, y_tr_o = stack(tr), tr["label"].to_numpy()
            X_va_o, y_va_o = stack(va), va["label"].to_numpy()
            scaler = StandardScaler().fit(X_tr_o)
            clf = LogisticRegression(max_iter=3000, C=1.0, class_weight="balanced")
            clf.fit(scaler.transform(X_tr_o), y_tr_o)
            pred_va = clf.predict(scaler.transform(X_va_o))
            pred_t = clf.predict(scaler.transform(X_t))
            gamma = median_heuristic_gamma(X_tr_o, X_t, seed=seed)
            rows += build_points("office_home", f"{target}_seed{seed}", target, seed,
                                 X_tr_o, y_tr_o, pred_va, y_va_o, X_t, y_t, pred_t, clf.classes_, gamma)
        print("office_home", target, "done")

    pts = pd.DataFrame(rows)
    pts.to_csv(OUT / "geometry_points.csv", index=False)
    print("points:", pts.shape)

    # ---------- per-condition Spearman summary ----------
    recs = []
    for dataset in ["pacs_clean", "pacs_corruption", "office_home"]:
        sub = pts[pts.dataset == dataset]
        for mode in ["oracle", "pseudo"]:
            for metric in METRICS:
                col = f"{metric}_{mode}"
                for subset, filt in [("all", lambda d: d), ("drop_gt_0", lambda d: d[d.acc_drop > 1e-6]),
                                     ("drop_ge_0.01", lambda d: d[d.acc_drop >= 0.01])]:
                    vals, ns = [], []
                    for condition, g in sub.groupby("condition"):
                        g = filt(g).dropna(subset=[col, "acc_drop"])
                        if len(g) >= 3:
                            r = safe_rho(g[col].values, g["acc_drop"].values)
                            if np.isfinite(r):
                                vals.append(r); ns.append(len(g))
                    recs.append({
                        "dataset": dataset, "mode": mode, "metric": metric, "subset": subset,
                        "n_conditions": len(vals), "n_classes_mean": float(np.mean(ns)) if ns else 0.0,
                        "spearman_mean": float(np.mean(vals)) if vals else float("nan"),
                        "spearman_std": float(np.std(vals)) if vals else float("nan"),
                        "spearman_median": float(np.median(vals)) if vals else float("nan"),
                    })
    summ = pd.DataFrame(recs)
    summ.to_csv(OUT / "summary_spearman.csv", index=False)

    # ---------- AUROC for failure detection (acc_drop >= 0.1) ----------
    auroc_recs = []
    for dataset in ["pacs_clean", "pacs_corruption", "office_home"]:
        sub = pts[pts.dataset == dataset]
        for mode in ["oracle", "pseudo"]:
            for metric in METRICS:
                col = f"{metric}_{mode}"
                for thr in [0.05, 0.1, 0.2]:
                    aucs, npos = [], []
                    for condition, g in sub.groupby("condition"):
                        g = g.dropna(subset=[col, "acc_drop"])
                        y = (g["acc_drop"].values >= thr).astype(int)
                        if y.sum() >= 1 and (1 - y).sum() >= 1:
                            aucs.append(float(roc_auc_score(y, g[col].values)))
                            npos.append(int(y.sum()))
                    auroc_recs.append({
                        "dataset": dataset, "mode": mode, "metric": metric, "threshold": thr,
                        "n_conditions": len(aucs), "mean_positive_classes": float(np.mean(npos)) if npos else 0.0,
                        "auroc_mean": float(np.mean(aucs)) if aucs else float("nan"),
                        "auroc_std": float(np.std(aucs)) if aucs else float("nan"),
                    })
    auroc = pd.DataFrame(auroc_recs)
    auroc.to_csv(OUT / "summary_auroc.csv", index=False)

    # ---------- rank fusion within each condition ----------
    fusion_recs = []
    fusion_sets = {
        "pd_cos": ["pd", "cos"],
        "pd_mmd": ["pd", "mmd"],
        "cos_mmd": ["cos", "mmd"],
        "pd_cos_mmd": ["pd", "cos", "mmd"],
        "pd_cos_fisher_mmd": ["pd", "cos", "fisher", "mmd"],
    }
    for dataset in ["pacs_clean", "pacs_corruption", "office_home"]:
        sub = pts[pts.dataset == dataset]
        for mode in ["oracle", "pseudo"]:
            for fname, metrics in fusion_sets.items():
                vals = []
                for condition, g in sub.groupby("condition"):
                    cols = [f"{m}_{mode}" for m in metrics]
                    gg = g.dropna(subset=cols + ["acc_drop"])
                    if len(gg) < 3:
                        continue
                    ranks = np.mean([gg[c].rank(ascending=True, method="average").values for c in cols], axis=0)
                    r = safe_rho(ranks, gg["acc_drop"].values)
                    if np.isfinite(r):
                        vals.append(r)
                fusion_recs.append({
                    "dataset": dataset, "mode": mode, "fusion": fname,
                    "n_conditions": len(vals), "spearman_mean": float(np.mean(vals)) if vals else float("nan"),
                    "spearman_std": float(np.std(vals)) if vals else float("nan"),
                })
    fusion = pd.DataFrame(fusion_recs)
    fusion.to_csv(OUT / "summary_rank_fusion.csv", index=False)

    # ---------- metric relationship diagnostics ----------
    rel_recs = []
    for dataset in ["pacs_clean", "pacs_corruption", "office_home"]:
        sub = pts[pts.dataset == dataset]
        g = sub.dropna(subset=["pd_oracle", "cos_oracle"])
        if len(g) >= 3:
            rho_pd_cos = safe_rho(g["pd_oracle"].values, g["cos_oracle"].values)
            ratio = np.log(np.maximum(g["pd_oracle"].values, 1e-8) / np.maximum(g["cos_oracle"].values, 1e-8))
            rho_ratio_intra = safe_rho(ratio, np.log(np.maximum(g["source_intra"].values, 1e-8)))
            rho_intra_drop = safe_rho(g["source_intra"].values, g["acc_drop"].values)
            rel_recs.append({"dataset": dataset, "rho_pd_cos": rho_pd_cos,
                             "rho_log_pd_cos_vs_log_source_intra": rho_ratio_intra,
                             "rho_source_intra_vs_acc_drop": rho_intra_drop,
                             "n_points": len(g)})
    rel = pd.DataFrame(rel_recs)
    rel.to_csv(OUT / "summary_metric_relations.csv", index=False)

    # ---------- plots ----------
    # 1) mean Spearman bar chart (all classes)
    key = summ[summ.subset == "all"].copy()
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.4), dpi=180, sharey=True)
    width = 0.12
    datasets = ["pacs_clean", "pacs_corruption", "office_home"]
    colors = {"pd": "#1F3A5F", "cos": "#E76F51", "euc": "#8B7E5A", "fisher": "#2A9D8F", "mmd": "#6D597A"}
    for ax, mode in zip(axes, ["oracle", "pseudo"]):
        for i, metric in enumerate(METRICS):
            vals = [key[(key.dataset == d) & (key["mode"] == mode) & (key.metric == metric)]["spearman_mean"].iloc[0]
                    if len(key[(key.dataset == d) & (key["mode"] == mode) & (key.metric == metric)]) else np.nan
                    for d in datasets]
            ax.bar(np.arange(len(datasets)) + (i - 2) * width, vals, width=width, label=metric, color=colors[metric])
        ax.axhline(0, color="#111827", lw=0.8)
        ax.set_xticks(np.arange(len(datasets)), ["PACS clean", "PACS corruption", "Office-Home"])
        ax.set_title(f"{mode}: mean Spearman with accuracy drop")
        ax.grid(axis="y", color="#E5E7EB", linewidth=0.7); ax.set_axisbelow(True)
    axes[0].set_ylabel("Spearman"); axes[1].legend(frameon=False, fontsize=7, ncol=2)
    fig.tight_layout(); fig.savefig(OUT / "spearman_summary.png", bbox_inches="tight"); plt.close(fig)

    # 2) scatter PD/cosine vs acc_drop for representative datasets
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), dpi=170)
    # Office-Home (all seeds/targets) PD and cosine
    oh = pts[pts.dataset == "office_home"]
    cmap = {"art": "#1F3A5F", "clipart": "#E76F51", "product": "#2A9D8F"}
    for ax, metric in zip(axes[0], ["pd", "cos"]):
        for target, g in oh.groupby("target"):
            ax.scatter(g[f"{metric}_oracle"], g["acc_drop"], s=10, alpha=0.4, label=target, c=cmap.get(target))
        ax.set_xlabel(f"{metric} oracle"); ax.set_ylabel("accuracy drop"); ax.set_title(f"Office-Home 65 classes: {metric}")
        ax.grid(color="#E5E7EB", linewidth=0.7); ax.legend(frameon=False, fontsize=7)
    # PACS clean + corruption (all conditions) PD and cosine
    pacs = pd.concat([pts[pts.dataset == "pacs_clean"], pts[pts.dataset == "pacs_corruption"]])
    for ax, metric in zip(axes[1], ["pd", "cos"]):
        ax.scatter(pacs[f"{metric}_oracle"], pacs["acc_drop"], s=14, alpha=0.5, c="#1F3A5F", label="PACS (clean+corr)")
        ax.set_xlabel(f"{metric} oracle"); ax.set_ylabel("accuracy drop"); ax.set_title(f"PACS 7 classes: {metric}")
        ax.grid(color="#E5E7EB", linewidth=0.7); ax.legend(frameon=False, fontsize=7)
    fig.suptitle("Geometry metrics vs accuracy drop", fontsize=12)
    fig.tight_layout(); fig.savefig(OUT / "geometry_scatter.png", bbox_inches="tight"); plt.close(fig)

    # 3) non-ceiling comparison plot
    fig, ax = plt.subplots(figsize=(10, 4), dpi=180)
    sub = summ[summ.subset == "all"].copy()
    sub_nz = summ[summ.subset == "drop_ge_0.01"].copy()
    labels, vals = [], []
    for d in datasets:
        for metric in ["pd", "cos", "mmd"]:
            row = sub[(sub.dataset == d) & (sub["mode"] == "oracle") & (sub.metric == metric)]
            row2 = sub_nz[(sub_nz.dataset == d) & (sub_nz["mode"] == "oracle") & (sub_nz.metric == metric)]
            labels.append(f"{d}\n{metric}")
            vals.append(row["spearman_mean"].iloc[0] if len(row) else np.nan)
    x = np.arange(len(labels))
    ax.bar(x, vals, color=["#1F3A5F", "#E76F51", "#6D597A"] * 3)
    ax.set_xticks(x, labels, fontsize=7)
    ax.set_ylabel("mean Spearman (oracle, all classes)")
    ax.set_title("Geometry ranking by dataset and metric")
    ax.axhline(0, color="#111827", lw=0.8); ax.grid(axis="y", color="#E5E7EB", linewidth=0.7); ax.set_axisbelow(True)
    fig.tight_layout(); fig.savefig(OUT / "metric_comparison.png", bbox_inches="tight"); plt.close(fig)

    # ---------- summary json/md ----------
    summary = {
        "n_points": int(len(pts)),
        "datasets": {
            d: {"n_points": int((pts.dataset == d).sum()),
                "n_conditions": int(pts[pts.dataset == d]["condition"].nunique()),
                "n_classes_mean": float(pts[pts.dataset == d].groupby("condition")["class"].nunique().mean())}
            for d in datasets
        },
        "spearman_all_oracle": summ[(summ["subset"] == "all") & (summ["mode"] == "oracle")][
            ["dataset", "metric", "spearman_mean", "spearman_std", "n_conditions"]].to_dict(orient="records"),
        "spearman_all_pseudo": summ[(summ["subset"] == "all") & (summ["mode"] == "pseudo")][
            ["dataset", "metric", "spearman_mean", "spearman_std", "n_conditions"]].to_dict(orient="records"),
        "auroc_drop_ge_0.1_oracle": auroc[(auroc["threshold"] == 0.1) & (auroc["mode"] == "oracle")].to_dict(orient="records"),
        "rank_fusion": fusion.to_dict(orient="records"),
        "metric_relations": rel.to_dict(orient="records"),
    }
    (OUT / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2, default=float), encoding="utf-8")
    lines = [
        "# Geometry diagnostic study (DINOv2 ViT-B/14 @336, L2)", "",
        f"- Total class-condition points: {len(pts)}",
        "- Datasets: PACS clean (3 targets × 3 seeds), PACS corruption (clean + 20 conditions), Office-Home (3 targets × 3 seeds, 65 classes)",
        "", "## Spearman with accuracy drop (all classes, oracle)", "",
        summ[(summ["subset"] == "all") & (summ["mode"] == "oracle")].round(3).to_string(index=False),
        "", "## Spearman with accuracy drop (all classes, pseudo)", "",
        summ[(summ["subset"] == "all") & (summ["mode"] == "pseudo")].round(3).to_string(index=False),
        "", "## Non-ceiling subset (acc_drop >= 0.01, oracle)", "",
        summ[(summ["subset"] == "drop_ge_0.01") & (summ["mode"] == "oracle")].round(3).to_string(index=False),
        "", "## AUROC for failure detection (acc_drop >= 0.1, oracle)", "",
        auroc[(auroc["threshold"] == 0.1) & (auroc["mode"] == "oracle")].round(3).to_string(index=False),
        "", "## Rank fusion (all classes, oracle)", "",
        fusion[fusion["mode"] == "oracle"].round(3).to_string(index=False),
        "", "## Metric relations", "",
        rel.round(3).to_string(index=False),
    ]
    (OUT / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    print("\nSaved:", OUT)
    print("\nOracle all-class Spearman:")
    print(summ[(summ["subset"] == "all") & (summ["mode"] == "oracle")].round(3).to_string(index=False))
    print("\nOracle non-ceiling (drop_ge_0.01) Spearman:")
    print(summ[(summ["subset"] == "drop_ge_0.01") & (summ["mode"] == "oracle")].round(3).to_string(index=False))
    print("\nRank fusion oracle:")
    print(fusion[fusion["mode"] == "oracle"].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
