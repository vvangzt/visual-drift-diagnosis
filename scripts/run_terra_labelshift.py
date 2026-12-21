# -*- coding: utf-8 -*-
"""TerraIncognita label-shift experiments (multi-source, ViT-B features)."""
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
FEATURES = ROOT / "data" / "features" / "terra_vitb14_336_l2.parquet"
OUT = ROOT / "results" / "terra_labelshift"
OUT.mkdir(parents=True, exist_ok=True)

TARGETS = ["38", "43", "46", "100"]
SOURCES = {
    "38": ["100", "43", "46"],
    "43": ["100", "38", "46"],
    "46": ["100", "38", "43"],
    "100": ["38", "43", "46"],
}
K = 10


def stack(df):
    return np.vstack([np.asarray(x, dtype=np.float32) for x in df["embedding"].values])


def source_prototypes(X, y, classes):
    return {int(c): X[y == c].mean(axis=0) for c in classes if (y == c).any()}


def pd_hard(Xs, ys, Xt, yt, classes):
    ps = source_prototypes(Xs, ys, classes)
    pt = source_prototypes(Xt, yt, classes)
    out = {}
    for c in classes:
        c = int(c)
        if c not in ps or c not in pt:
            continue
        intra = np.linalg.norm(Xs[ys == c] - ps[c], axis=1).mean()
        out[c] = float(np.linalg.norm(pt[c] - ps[c]) / max(intra, 1e-8))
    return out


def pd_soft(Xs, ys, Xt, probs, classes):
    ps = source_prototypes(Xs, ys, classes)
    out = {}
    for j, c in enumerate(classes):
        c = int(c)
        if c not in ps:
            continue
        w = probs[:, j]
        if w.sum() < 1e-8:
            continue
        mu_t = (Xt * w[:, None]).sum(axis=0) / w.sum()
        intra = np.linalg.norm(Xs[ys == c] - ps[c], axis=1).mean()
        out[c] = float(np.linalg.norm(mu_t - ps[c]) / max(intra, 1e-8))
    return out


def em_prior(probs, pi_s, n_iters=100, tol=1e-7):
    pi_t = probs.mean(axis=0)
    for _ in range(n_iters):
        q = probs * (pi_t / np.maximum(pi_s, 1e-12))
        q /= np.maximum(q.sum(axis=1, keepdims=True), 1e-12)
        new = q.mean(axis=0)
        if np.max(np.abs(new - pi_t)) < tol:
            pi_t = new
            break
        pi_t = new
    return pi_t


def bbse_prior(conf, q):
    p, *_ = np.linalg.lstsq(conf.T, q, rcond=None)
    p = np.clip(p, 0, None)
    if p.sum() <= 1e-12:
        p = q
    return p / p.sum()


def adjust(probs, pi_t, pi_s):
    q = probs * (pi_t / np.maximum(pi_s, 1e-12))
    q /= np.maximum(q.sum(axis=1, keepdims=True), 1e-12)
    return q


def per_class_acc(y_true, y_pred, classes):
    return {int(c): float((y_pred[y_true == c] == y_true[y_true == c]).mean())
            for c in classes if (y_true == c).any()}


def main():
    feats = pd.read_parquet(FEATURES)
    feats["location"] = feats["location"].astype(str)
    rows = []
    for target in TARGETS:
        sources = SOURCES[target]
        src = feats[feats["location"].isin(sources)].reset_index(drop=True)
        tr, va = train_test_split(src, test_size=0.2, stratify=src["label"], random_state=0)
        X_tr, y_tr = stack(tr), tr["label"].to_numpy()
        X_va, y_va = stack(va), va["label"].to_numpy()
        tg = feats[feats["location"] == target].reset_index(drop=True)
        X_t, y_t = stack(tg), tg["label"].to_numpy()
        classes = np.unique(y_tr)

        scaler = StandardScaler()
        clf = LogisticRegression(max_iter=3000, C=1.0, class_weight="balanced")
        clf.fit(scaler.fit_transform(X_tr), y_tr)
        assert np.array_equal(clf.classes_, classes)
        probs_va = clf.predict_proba(scaler.transform(X_va))
        probs_t = clf.predict_proba(scaler.transform(X_t))
        pi_s = np.ones(len(classes), dtype=float) / len(classes)

        # BBSE confusion matrix: P(pred=j | true=i)
        pred_va = clf.classes_[np.argmax(probs_va, axis=1)]
        conf = np.zeros((len(classes), len(classes)), dtype=float)
        for i, y in enumerate(classes):
            mask = y_va == y
            if mask.sum() > 0:
                for j, p in enumerate(classes):
                    conf[i, j] = (pred_va[mask] == p).mean()
        q_t = np.array([(clf.classes_[np.argmax(probs_t, axis=1)] == c).mean() for c in classes])

        true_prior = np.array([(y_t == c).mean() for c in classes])
        methods = {
            "none": (probs_t, probs_t.mean(axis=0)),
            "em": (None, em_prior(probs_t, pi_s)),
            "bbse": (None, bbse_prior(conf, q_t)),
            "oracle": (None, true_prior),
        }
        for method, (_, pi_hat) in methods.items():
            if method == "none":
                p_adj = probs_t
            else:
                p_adj = adjust(probs_t, pi_hat, pi_s)
            pred = clf.classes_[np.argmax(p_adj, axis=1)]
            acc = float(accuracy_score(y_t, pred))
            f1 = float(f1_score(y_t, pred, average="macro"))
            prior_tv = float(0.5 * np.abs(pi_hat - true_prior).sum())
            # hard pseudo geometry
            pd_h = pd_hard(X_tr, y_tr, X_t, pred, classes)
            src_c = per_class_acc(y_va, pred_va, classes)
            tgt_c = per_class_acc(y_t, pred, classes)
            common = sorted(set(pd_h) & set(src_c) & set(tgt_c))
            rho = spearmanr([pd_h[c] for c in common], [src_c[c] - tgt_c[c] for c in common]).statistic if len(common) >= 3 else np.nan
            rows.append({
                "target": target, "method": method, "acc": acc, "macro_f1": f1,
                "prior_tv": prior_tv, "mean_pd": float(np.mean(list(pd_h.values()))) if pd_h else np.nan,
                "spearman_pseudo": float(rho),
            })
            # soft prototype geometry for corrected methods
            if method != "none":
                pd_s = pd_soft(X_tr, y_tr, X_t, p_adj, classes)
                common_s = sorted(set(pd_s) & set(src_c) & set(tgt_c))
                rho_s = spearmanr([pd_s[c] for c in common_s], [src_c[c] - tgt_c[c] for c in common_s]).statistic if len(common_s) >= 3 else np.nan
                rows.append({
                    "target": target, "method": f"{method}+soft", "acc": acc, "macro_f1": f1,
                    "prior_tv": prior_tv,
                    "mean_pd": float(np.mean(list(pd_s.values()))) if pd_s else np.nan,
                    "spearman_pseudo": float(rho_s),
                })
        none_row = next(r for r in rows if r["target"] == target and r["method"] == "none")
        print(f"target L{target}: acc none={none_row['acc']:.4f}, prior_tv none={none_row['prior_tv']:.3f}")

    df = pd.DataFrame(rows)
    df.to_csv(OUT / "per_target_method.csv", index=False)
    agg = df.groupby("method").agg(
        acc_mean=("acc", "mean"), acc_std=("acc", "std"),
        f1_mean=("macro_f1", "mean"), f1_std=("macro_f1", "std"),
        prior_tv_mean=("prior_tv", "mean"),
        spearman_mean=("spearman_pseudo", "mean"), spearman_std=("spearman_pseudo", "std"),
    ).reset_index()
    agg.to_csv(OUT / "summary.csv", index=False)
    print("\n", agg.round(4).to_string(index=False))

    order = ["none", "em", "em+soft", "bbse", "bbse+soft", "oracle", "oracle+soft"]
    order = [m for m in order if m in set(df["method"])]
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.7), dpi=200)
    for ax, (metric, title) in zip(axes, [
        ("acc", "Target accuracy (mean over folds)"),
        ("prior_tv", "Prior estimation TV error (lower better)"),
        ("spearman_pseudo", "Spearman: pseudo PD vs acc drop"),
    ]):
        vals = [df[df["method"] == m][metric].mean() for m in order]
        colors = ["#5B6770", "#1F3A5F", "#1F3A5F", "#E76F51", "#E76F51", "#2A9D8F", "#2A9D8F"]
        ax.bar(range(len(order)), vals, color=colors[:len(order)])
        for i, v in enumerate(vals):
            ax.text(i, v + (0.02 if metric != "spearman_pseudo" else 0.03), f"{v:.2f}", ha="center", fontsize=7)
        ax.set_xticks(range(len(order)), order, rotation=20, ha="right")
        ax.set_title(title)
        ax.grid(axis="y", color="#E5E7EB", linewidth=0.7)
        ax.set_axisbelow(True)
        if metric == "spearman_pseudo":
            ax.axhline(0, color="#555555", lw=0.7)
            ax.set_ylim(min(0, min(vals) * 1.3) - 0.05, max(vals) * 1.3 + 0.05)
        else:
            ax.set_ylim(0, max(vals) * 1.3 + 0.02)
    fig.suptitle("TerraIncognita multi-source: label-shift correction (ViT-B)", fontsize=12)
    fig.tight_layout()
    fig.savefig(OUT / "labelshift_comparison.png", bbox_inches="tight")
    plt.close(fig)

    lines = [
        "# TerraIncognita label-shift correction",
        "",
        "Multi-source leave-one-location-out, ViT-B/14 @336, C=1.",
        "Methods: none, EM prior correction, EM + soft prototypes, BBSE, BBSE + soft prototypes.",
        "",
        "## Summary",
        "",
        agg.round(4).to_string(index=False),
        "",
        "## Per target",
        "",
        df.round(4).to_string(index=False),
    ]
    (OUT / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    print("saved:", OUT)


if __name__ == "__main__":
    main()
