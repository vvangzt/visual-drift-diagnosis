# -*- coding: utf-8 -*-
"""M5 v3: HDBSCAN slice-aware acquisition feasibility on PACS cartoon."""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import HDBSCAN
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from run_adaptation_v2 import (  # noqa: E402
    BUDGETS, CACHE, SEEDS, entropy, fit_eval, select_class_balanced,
    select_random, select_slice_aware, select_slice_aware_v2, stack,
)

OUT = ROOT / "results" / "adaptation_v3"
OUT.mkdir(parents=True, exist_ok=True)


def hdbscan_labels(X, seed=0, use_umap=False, n_components=32, min_cluster_size=25, min_samples=10):
    if use_umap:
        import umap
        Xp = umap.UMAP(n_neighbors=15, min_dist=0.1, n_components=8, metric="cosine",
                       random_state=seed).fit_transform(X)
    else:
        Xp = PCA(n_components=min(n_components, X.shape[1]), random_state=seed).fit_transform(X)
    labels = HDBSCAN(min_cluster_size=min_cluster_size, min_samples=min_samples,
                     metric="euclidean", cluster_selection_method="eom", copy=True).fit_predict(Xp)
    return labels


def remap_labels(labels):
    uniq = np.unique(labels)
    return np.searchsorted(uniq, labels), len(uniq)


def select_hdbscan_slice(X, ent, probs, dist_source, labels, k, seed=0):
    labels, n_clusters = remap_labels(labels)
    pseudo = probs.argmax(axis=1)
    pclasses = np.unique(pseudo)
    ent_n = (ent - ent.min()) / (ent.max() - ent.min() + 1e-8)
    d_n = (dist_source - dist_source.min()) / (dist_source.max() - dist_source.min() + 1e-8)
    slice_counts = np.zeros(n_clusters, dtype=int)
    class_counts = {int(c): 0 for c in pclasses}
    selected = []
    taken = np.zeros(len(X), dtype=bool)
    min_d = dist_source.copy()
    for _ in range(k):
        slice_bonus = 1.0 / np.sqrt(1.0 + slice_counts[labels])
        class_bonus = np.array([1.0 / np.sqrt(1.0 + class_counts[int(c)]) for c in pseudo])
        score = 0.4 * ent_n + 0.25 * d_n + 0.2 * slice_bonus + 0.15 * class_bonus
        score[taken] = -1e9
        j = int(np.argmax(score))
        selected.append(j)
        taken[j] = True
        slice_counts[labels[j]] += 1
        class_counts[int(pseudo[j])] += 1
        min_d = np.minimum(min_d, 1.0 - X @ X[j])
        d_n = (min_d - min_d.min()) / (min_d.max() - min_d.min() + 1e-8)
    return np.array(selected, dtype=int)


def main():
    feats = pd.read_parquet(CACHE)
    photo = feats[feats.domain == "photo"].reset_index(drop=True)
    cartoon = feats[feats.domain == "cartoon"].reset_index(drop=True)
    tr, va = train_test_split(photo, test_size=0.2, stratify=photo["label"], random_state=0)
    X_tr, y_tr = stack(tr), tr["label"].to_numpy()
    X_va, y_va = stack(va), va["label"].to_numpy()
    scaler = StandardScaler().fit(X_tr)
    X_tr_s, X_va_s = scaler.transform(X_tr), scaler.transform(X_va)
    clf_base = LogisticRegression(max_iter=3000, C=1.0, class_weight="balanced")
    clf_base.fit(X_tr_s, y_tr)
    base_source_acc = float(accuracy_score(y_va, clf_base.predict(X_va_s)))
    classes = clf_base.classes_
    protos = np.stack([X_tr[y_tr == c].mean(axis=0) for c in classes])
    protos = protos / np.maximum(np.linalg.norm(protos, axis=1, keepdims=True), 1e-12)

    rows, cluster_rows = [], []
    for seed in SEEDS:
        pool_df, test_df = train_test_split(cartoon, test_size=0.5, stratify=cartoon["label"], random_state=seed)
        X_pool, y_pool = stack(pool_df), pool_df["label"].to_numpy()
        X_test, y_test = stack(test_df), test_df["label"].to_numpy()
        X_pool_s, X_test_s = scaler.transform(X_pool), scaler.transform(X_test)
        base_target_acc = float(accuracy_score(y_test, clf_base.predict(X_test_s)))
        probs = clf_base.predict_proba(X_pool_s)
        ent = entropy(probs)
        dist_source = 1.0 - (X_pool @ protos.T).max(axis=1)
        max_k = max(int(round(b * len(pool_df))) for b in BUDGETS)

        labels = hdbscan_labels(X_pool, seed=seed)
        labels_umap = hdbscan_labels(X_pool, seed=seed, use_umap=True)
        for variant, lab in [("pca32", labels), ("umap8", labels_umap)]:
            n_clusters = len(set(lab.tolist()) - {-1})
            noise_ratio = float((lab == -1).mean())
            cluster_rows.append({"seed": seed, "variant": variant, "n_clusters": n_clusters,
                                 "noise_ratio": noise_ratio, "n_noise": int((lab == -1).sum()),
                                 "n_pool": len(lab)})
            print(f"seed {seed}: HDBSCAN-{variant} clusters={n_clusters} noise={noise_ratio:.3f}")

        orders = {
            "random": select_random(len(pool_df), max_k, 100 + seed),
            "slice_aware": select_slice_aware(X_pool, ent, dist_source, max_k, seed=seed),
            "slice_aware_v2": select_slice_aware_v2(X_pool, ent, probs, dist_source, max_k, seed=seed),
            "class_random": select_class_balanced(ent, probs, max_k, seed=seed, use_entropy=False),
            "hdbscan_slice": select_hdbscan_slice(X_pool, ent, probs, dist_source, labels, max_k, seed=seed),
            "hdbscan_slice_umap": select_hdbscan_slice(X_pool, ent, probs, dist_source, labels_umap, max_k, seed=seed),
        }
        oracle = fit_eval(X_tr_s, y_tr, X_va_s, y_va, X_pool_s, y_pool,
                          np.arange(len(pool_df)), X_test_s, y_test)
        for method, order in orders.items():
            for budget in BUDGETS:
                k = max(1, int(round(budget * len(pool_df))))
                m = fit_eval(X_tr_s, y_tr, X_va_s, y_va, X_pool_s, y_pool, order[:k], X_test_s, y_test)
                rows.append({
                    "seed": seed, "method": method, "budget": budget, "k": k,
                    "target_acc": m["target_acc"], "source_acc": m["source_acc"],
                    "source_drop": base_source_acc - m["source_acc"],
                    "recovery": (m["target_acc"] - base_target_acc) / max(oracle["target_acc"] - base_target_acc, 1e-8),
                    "base_target_acc": base_target_acc, "oracle_target_acc": oracle["target_acc"],
                })

    df = pd.DataFrame(rows)
    df.to_csv(OUT / "results_by_budget.csv", index=False)
    agg = df.groupby(["method", "budget"]).agg(
        target_acc_mean=("target_acc", "mean"), target_acc_std=("target_acc", "std"),
        recovery_mean=("recovery", "mean"), recovery_std=("recovery", "std"),
        source_drop_mean=("source_drop", "mean"),
    ).reset_index()
    agg.to_csv(OUT / "summary_by_budget.csv", index=False)
    cdf = pd.DataFrame(cluster_rows)
    cdf.to_csv(OUT / "hdbscan_clusters.csv", index=False)
    print(agg.round(4).to_string(index=False))
    print(cdf.round(3).to_string(index=False))

    methods = ["random", "slice_aware", "slice_aware_v2", "class_random", "hdbscan_slice", "hdbscan_slice_umap"]
    colors = ["#5B6770", "#2A9D8F", "#D62828", "#6D597A", "#3A86FF", "#F4A261"]
    fig, ax = plt.subplots(figsize=(7.4, 4.2), dpi=200)
    for m, c in zip(methods, colors):
        sub = agg[agg.method == m].sort_values("budget")
        ax.errorbar(sub["budget"] * 100, sub["target_acc_mean"], yerr=sub["target_acc_std"],
                    marker="o", lw=1.6, capsize=2.5, color=c, label=m)
    ax.set_xlabel("Label budget (% of target pool)")
    ax.set_ylabel("Target accuracy")
    ax.set_title("M5 v3: HDBSCAN slice-aware vs baselines")
    ax.grid(color="#E5E7EB", linewidth=0.7)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=7)
    fig.tight_layout()
    fig.savefig(OUT / "adaptation_v3_curves.png", bbox_inches="tight")
    plt.close(fig)

    lines = [
        "# M5 v3: HDBSCAN slice-aware feasibility", "",
        "## HDBSCAN cluster stats", "", cdf.round(3).to_string(index=False), "",
        "## Summary by budget", "", agg.round(4).to_string(index=False), "",
    ]
    (OUT / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    (OUT / "summary.json").write_text(json.dumps({"budgets": BUDGETS, "methods": methods}, indent=2), encoding="utf-8")
    print("saved:", OUT)


if __name__ == "__main__":
    main()
