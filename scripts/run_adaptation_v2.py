# -*- coding: utf-8 -*-
"""M5 v2: stronger active acquisition strategies on PACS cartoon (ViT-B/14)."""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

CACHE = ROOT / "data" / "features" / "pacs_vitb14_336_photo_cartoon_l2.parquet"
OUT = ROOT / "results" / "adaptation_v2"
OUT.mkdir(parents=True, exist_ok=True)
BUDGETS = [0.01, 0.05, 0.10]
SEEDS = [0, 1, 2]


def stack(df):
    return np.vstack([np.asarray(x, dtype=np.float32) for x in df["embedding"].values])


def entropy(probs):
    return -(probs * np.log(probs + 1e-12)).sum(axis=1)


def quotas(counts, k):
    counts = np.asarray(counts, dtype=float)
    total = counts.sum()
    raw = counts * k / max(total, 1e-9)
    base = np.floor(raw).astype(int)
    rem = k - base.sum()
    if rem > 0:
        order = np.argsort(-(raw - base))
        for i in order[:rem]:
            base[i] += 1
    return base


def select_random(n, k, seed):
    return np.random.default_rng(seed).permutation(n)[:k]


def select_entropy(ent, k):
    return np.argsort(-ent)[:k]


def select_coreset(X, dist_source, k):
    selected = [int(np.argmax(dist_source))]
    min_d = (1.0 - X @ X[selected[0]]).copy()
    min_d[selected[0]] = -1
    for _ in range(1, k):
        j = int(np.argmax(min_d))
        selected.append(j)
        d = 1.0 - X @ X[j]
        min_d = np.minimum(min_d, d)
        min_d[j] = -1
    return np.array(selected, dtype=int)


def select_slice_aware(X, ent, dist_source, k, seed=0, n_clusters=20):
    km = KMeans(n_clusters=min(n_clusters, max(2, len(X) // 20)), random_state=seed, n_init=10)
    clusters = km.fit_predict(X)
    ent_n = (ent - ent.min()) / (ent.max() - ent.min() + 1e-8)
    d_n = (dist_source - dist_source.min()) / (dist_source.max() - dist_source.min() + 1e-8)
    counts = np.zeros(km.n_clusters, dtype=int)
    selected = []
    taken = np.zeros(len(X), dtype=bool)
    min_d = dist_source.copy()
    for _ in range(k):
        bonus = 1.0 / np.sqrt(1.0 + counts[clusters])
        score = 0.5 * ent_n + 0.3 * d_n + 0.2 * bonus
        score[taken] = -1e9
        j = int(np.argmax(score))
        selected.append(j); taken[j] = True; counts[clusters[j]] += 1
        min_d = np.minimum(min_d, 1.0 - X @ X[j])
        d_n = (min_d - min_d.min()) / (min_d.max() - min_d.min() + 1e-8)
    return np.array(selected, dtype=int)


def select_class_balanced(ent, probs, k, seed=0, use_entropy=True):
    pseudo = probs.argmax(axis=1)
    classes = np.unique(pseudo)
    counts = np.array([(pseudo == c).sum() for c in classes])
    q = quotas(counts, k)
    rng = np.random.default_rng(seed)
    selected = []
    for c, need in zip(classes, q):
        idx = np.where(pseudo == c)[0]
        if len(idx) == 0 or need == 0:
            continue
        if use_entropy:
            pick = idx[np.argsort(-ent[idx])[:need]]
        else:
            pick = rng.choice(idx, size=min(need, len(idx)), replace=False)
        selected.extend(pick.tolist())
    return np.array(selected[:k], dtype=int)


def select_cluster_entropy(X, ent, k, seed=0, n_clusters=20):
    km = KMeans(n_clusters=min(n_clusters, max(2, len(X) // 20)), random_state=seed, n_init=10)
    clusters = km.fit_predict(X)
    classes = np.unique(clusters)
    counts = np.array([(clusters == c).sum() for c in classes])
    q = quotas(counts, k)
    selected = []
    for c, need in zip(classes, q):
        idx = np.where(clusters == c)[0]
        selected.extend(idx[np.argsort(-ent[idx])[:need]].tolist())
    return np.array(selected[:k], dtype=int)


def select_slice_aware_v2(X, ent, probs, dist_source, k, seed=0, n_clusters=20):
    km = KMeans(n_clusters=min(n_clusters, max(2, len(X) // 20)), random_state=seed, n_init=10)
    clusters = km.fit_predict(X)
    pseudo = probs.argmax(axis=1)
    pclasses = np.unique(pseudo)
    ent_n = (ent - ent.min()) / (ent.max() - ent.min() + 1e-8)
    d_n = (dist_source - dist_source.min()) / (dist_source.max() - dist_source.min() + 1e-8)
    slice_counts = np.zeros(km.n_clusters, dtype=int)
    class_counts = {int(c): 0 for c in pclasses}
    selected = []
    taken = np.zeros(len(X), dtype=bool)
    min_d = dist_source.copy()
    for _ in range(k):
        slice_bonus = 1.0 / np.sqrt(1.0 + slice_counts[clusters])
        class_bonus = np.array([1.0 / np.sqrt(1.0 + class_counts[int(c)]) for c in pseudo])
        score = 0.4 * ent_n + 0.25 * d_n + 0.2 * slice_bonus + 0.15 * class_bonus
        score[taken] = -1e9
        j = int(np.argmax(score))
        selected.append(j); taken[j] = True
        slice_counts[clusters[j]] += 1
        class_counts[int(pseudo[j])] += 1
        min_d = np.minimum(min_d, 1.0 - X @ X[j])
        d_n = (min_d - min_d.min()) / (min_d.max() - min_d.min() + 1e-8)
    return np.array(selected, dtype=int)


def fit_eval(Xtr_s, ytr, Xval_s, yval, Xpool_s, ypool, sel, Xtest_s, ytest, C=1.0):
    Xa = np.vstack([Xtr_s, Xpool_s[sel]])
    ya = np.concatenate([ytr, ypool[sel]])
    clf = LogisticRegression(max_iter=3000, C=C, class_weight="balanced")
    clf.fit(Xa, ya)
    return {
        "target_acc": float(accuracy_score(ytest, clf.predict(Xtest_s))),
        "source_acc": float(accuracy_score(yval, clf.predict(Xval_s))),
    }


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

    rows = []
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
        orders = {
            "random": select_random(len(pool_df), max_k, 100 + seed),
            "entropy": select_entropy(ent, max_k),
            "coreset": select_coreset(X_pool, dist_source, max_k),
            "slice_aware": select_slice_aware(X_pool, ent, dist_source, max_k, seed=seed),
            "class_random": select_class_balanced(ent, probs, max_k, seed=seed, use_entropy=False),
            "class_entropy": select_class_balanced(ent, probs, max_k, seed=seed, use_entropy=True),
            "cluster_entropy": select_cluster_entropy(X_pool, ent, max_k, seed=seed),
            "slice_aware_v2": select_slice_aware_v2(X_pool, ent, probs, dist_source, max_k, seed=seed),
        }
        oracle = fit_eval(X_tr_s, y_tr, X_va_s, y_va, X_pool_s, y_pool,
                          np.arange(len(pool_df)), X_test_s, y_test)
        for method, order in orders.items():
            for budget in BUDGETS:
                k = max(1, int(round(budget * len(pool_df))))
                sel = order[:k]
                m = fit_eval(X_tr_s, y_tr, X_va_s, y_va, X_pool_s, y_pool, sel, X_test_s, y_test)
                rows.append({
                    "seed": seed, "method": method, "budget": budget, "k": k,
                    "target_acc": m["target_acc"],
                    "source_acc": m["source_acc"],
                    "source_drop": base_source_acc - m["source_acc"],
                    "recovery": (m["target_acc"] - base_target_acc) / max(oracle["target_acc"] - base_target_acc, 1e-8),
                    "base_target_acc": base_target_acc,
                    "oracle_target_acc": oracle["target_acc"],
                })
        print(f"seed {seed}: base={base_target_acc:.4f} oracle={oracle['target_acc']:.4f}")
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "results_by_budget.csv", index=False)
    agg = df.groupby(["method", "budget"]).agg(
        target_acc_mean=("target_acc", "mean"), target_acc_std=("target_acc", "std"),
        recovery_mean=("recovery", "mean"), recovery_std=("recovery", "std"),
        source_drop_mean=("source_drop", "mean"),
    ).reset_index()
    agg.to_csv(OUT / "summary_by_budget.csv", index=False)
    print(agg.round(4).to_string(index=False))

    methods = ["random", "entropy", "coreset", "slice_aware", "class_random", "class_entropy", "cluster_entropy", "slice_aware_v2"]
    colors = ["#5B6770", "#1F3A5F", "#E76F51", "#2A9D8F", "#6D597A", "#8B7E5A", "#3A86FF", "#D62828"]
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.2), dpi=200)
    for ax, metric, title in [
        (axes[0], "target_acc_mean", "Target accuracy after adaptation"),
        (axes[1], "recovery_mean", "Normalized recovery"),
    ]:
        for m, c in zip(methods, colors):
            sub = agg[agg.method == m].sort_values("budget")
            ax.errorbar(sub["budget"] * 100, sub[metric], yerr=sub[metric.replace("_mean", "_std")],
                        marker="o", lw=1.6, capsize=2.5, color=c, label=m)
        ax.set_xlabel("Label budget (% of target pool)")
        ax.set_title(title)
        ax.grid(color="#E5E7EB", linewidth=0.7)
        ax.set_axisbelow(True)
        ax.legend(frameon=False, fontsize=6.5, ncol=2)
    fig.suptitle("M5 v2: active acquisition comparison (ViT-B/14, PACS cartoon)", fontsize=12)
    fig.tight_layout()
    fig.savefig(OUT / "adaptation_v2_curves.png", bbox_inches="tight")
    plt.close(fig)

    lines = [
        "# M5 v2: stronger active acquisition",
        "",
        "## Summary by budget",
        "",
        agg.round(4).to_string(index=False),
        "",
        "## Base / oracle",
        "",
        df[["seed", "base_target_acc", "oracle_target_acc"]].drop_duplicates().round(4).to_string(index=False),
    ]
    (OUT / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    (OUT / "summary.json").write_text(json.dumps({"budgets": BUDGETS, "methods": methods}, indent=2), encoding="utf-8")
    print("saved:", OUT)


if __name__ == "__main__":
    main()
