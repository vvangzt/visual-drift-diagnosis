# -*- coding: utf-8 -*-
"""Class-conditional representation geometry diagnostics."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics.pairwise import rbf_kernel


def class_prototypes(X: np.ndarray, y: np.ndarray, classes=None):
    classes = np.unique(y) if classes is None else classes
    return {int(c): X[y == c].mean(axis=0) for c in classes if np.any(y == c)}


def prototype_displacement(Xs, ys, Xt, yt, classes=None):
    """PD_c = ||mu_c^T - mu_c^S|| / mean intra-class distance in source."""
    classes = np.unique(ys) if classes is None else classes
    ps = class_prototypes(Xs, ys, classes)
    pt = class_prototypes(Xt, yt, classes)
    rows = []
    for c in classes:
        c = int(c)
        if c not in ps or c not in pt:
            continue
        intra = np.linalg.norm(Xs[ys == c] - ps[c], axis=1).mean()
        dist = np.linalg.norm(pt[c] - ps[c])
        rows.append({
            "class": c,
            "pd": float(dist / max(intra, 1e-8)),
            "proto_distance": float(dist),
            "source_intra": float(intra),
            "n_source": int((ys == c).sum()),
            "n_target": int((yt == c).sum()),
        })
    return rows


def class_conditional_mmd(Xs, ys, Xt, yt, gamma: float, classes=None):
    classes = np.unique(ys) if classes is None else classes
    rows = []
    for c in classes:
        c = int(c)
        a, b = Xs[ys == c], Xt[yt == c]
        if len(a) < 2 or len(b) < 2:
            continue
        kaa = rbf_kernel(a, a, gamma=gamma)
        kbb = rbf_kernel(b, b, gamma=gamma)
        kab = rbf_kernel(a, b, gamma=gamma)
        rows.append({
            "class": c,
            "mmd": float(kaa.mean() + kbb.mean() - 2.0 * kab.mean()),
            "n_source": int(len(a)),
            "n_target": int(len(b)),
        })
    return rows


def plot_pd_c(rows, out_path: Path, title="Class prototype displacement"):
    rows = sorted(rows, key=lambda r: r["class"])
    labels = [str(r["class"]) for r in rows]
    vals = [r["pd"] for r in rows]
    fig, ax = plt.subplots(figsize=(7.5, 4.2), dpi=200)
    ax.bar(labels, vals, color="#E76F51", alpha=0.85, edgecolor="white")
    ax.set_xlabel("Class")
    ax.set_ylabel(r"$PD_c$")
    ax.set_title(title)
    ax.grid(axis="y", color="#E5E7EB", linewidth=0.8)
    ax.set_axisbelow(True)
    for i, v in enumerate(vals):
        ax.text(i, v, f"{v:.2f}", ha="center", va="bottom", fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_umap(X, y, domain, out_path: Path, seed: int = 0, max_points: int = 3000):
    import umap

    n = len(X)
    if n > max_points:
        rng = np.random.default_rng(seed)
        idx = rng.choice(n, max_points, replace=False)
        X, y, domain = X[idx], y[idx], domain[idx]

    reducer = umap.UMAP(n_neighbors=15, min_dist=0.1, random_state=seed,
                        n_jobs=1, compatibility_layout=True)
    emb = reducer.fit_transform(X)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), dpi=200)
    for d, color in [("photo", "#1F3A5F"), ("cartoon", "#E76F51")]:
        m = domain == d
        axes[0].scatter(emb[m, 0], emb[m, 1], s=8, alpha=0.65, label=d, c=color, linewidths=0)
    axes[0].set_title("By domain")
    axes[0].legend(markerscale=3, frameon=False)
    axes[0].set_xticks([]); axes[0].set_yticks([])

    cmap = plt.get_cmap("tab10")
    for c in np.unique(y):
        m = y == c
        axes[1].scatter(emb[m, 0], emb[m, 1], s=8, alpha=0.65,
                        label=str(int(c)), c=[cmap(int(c) % 10)], linewidths=0)
    axes[1].set_title("By class")
    axes[1].legend(markerscale=3, frameon=False, ncol=2)
    axes[1].set_xticks([]); axes[1].set_yticks([])
    fig.suptitle("UMAP of DINOv2 features: photo vs cartoon", fontsize=12)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
