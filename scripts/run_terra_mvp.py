# -*- coding: utf-8 -*-
"""TerraIncognita MVP: leave-location-out drift + geometry diagnosis."""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.terra_incognita import CATEGORIES, TerraIncognitaDataset, build_manifest
from src.diagnosis.geometry import class_conditional_mmd, prototype_displacement
from src.drift.detectors import make_windows, median_heuristic_gamma, mmd_rbf, threshold_alarm
from src.features.dinov2 import build_model, build_transform, extract_features_from_dataset


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--manifest", default=str(ROOT / "data" / "terra_incognita" / "manifest.csv"))
    p.add_argument("--image-dir", default=str(ROOT / "data" / "terra_incognita" / "eccv_18_all_images_sm"))
    p.add_argument("--feature-cache", default=str(ROOT / "data" / "features" / "terra_vits14_336_l2.parquet"))
    p.add_argument("--model-name", default="vit_small_patch14_dinov2.lvd142m")
    p.add_argument("--model-weights", default=None)
    p.add_argument("--out-dir", default=str(ROOT / "results" / "terra_mvp"))
    p.add_argument("--img-size", type=int, default=336)
    p.add_argument("--batch-size", type=int, default=24)
    p.add_argument("--C", type=float, default=10.0)
    p.add_argument("--window", type=int, default=256)
    p.add_argument("--step", type=int, default=128)
    p.add_argument("--threshold-k", type=float, default=7.0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--source-location", default="100")
    p.add_argument("--source-locations", nargs="+", default=None)
    p.add_argument("--targets", nargs="+", default=["38", "43", "46"])
    p.add_argument("--min-source-count", type=int, default=0)
    p.add_argument("--common-min-count", type=int, default=0)
    p.add_argument("--prior-correction", default="none", choices=["none", "em"])
    p.add_argument("--prior-source", default="uniform", choices=["uniform", "empirical"])
    p.add_argument("--prior-iters", type=int, default=100)
    p.add_argument("--force-features", action="store_true")
    p.add_argument("--device", default="cuda")
    return p.parse_args()


def stack(df):
    return np.vstack([np.asarray(x, dtype=np.float32) for x in df["embedding"].values])


def per_class_acc(y_true, y_pred, classes):
    out = {}
    for c in classes:
        m = y_true == c
        if m.any():
            out[int(c)] = float((y_pred[m] == y_true[m]).mean())
    return out


def em_prior_correction(probs, source_prior, n_iters=100, tol=1e-7):
    """Saerens et al. EM prior correction for target label shift."""
    probs = np.asarray(probs, dtype=float)
    pi_s = np.asarray(source_prior, dtype=float)
    pi_s = pi_s / pi_s.sum()
    pi_t = probs.mean(axis=0)
    for _ in range(n_iters):
        q = probs * (pi_t / np.maximum(pi_s, 1e-12))
        q = q / np.maximum(q.sum(axis=1, keepdims=True), 1e-12)
        new = q.mean(axis=0)
        if np.max(np.abs(new - pi_t)) < tol:
            pi_t = new
            break
        pi_t = new
    q = probs * (pi_t / np.maximum(pi_s, 1e-12))
    q = q / np.maximum(q.sum(axis=1, keepdims=True), 1e-12)
    return q, pi_t


def main():
    args = parse_args()
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    manifest = pd.read_csv(args.manifest)
    manifest["location"] = manifest["location"].astype(str)
    print("manifest:", manifest.shape, manifest["location"].value_counts().to_dict())

    cache = Path(args.feature_cache)
    if cache.exists() and not args.force_features:
        print("loading cached features:", cache)
        feats = pd.read_parquet(cache)
        feats["location"] = feats["location"].astype(str)
    else:
        print("extracting TerraIncognita features (this may take several minutes)...")
        ds = TerraIncognitaDataset(manifest, args.image_dir, transform=build_transform(args.img_size))
        model = build_model(model_name=args.model_name, img_size=args.img_size,
                            device=args.device, weights_path=args.model_weights)
        f, y, idx = extract_features_from_dataset(
            ds, model, device=args.device, batch_size=args.batch_size,
            num_workers=0, verbose=True, normalize=True,
        )
        feats = manifest.iloc[idx].reset_index(drop=True)[["file_name", "location", "label"]].copy()
        feats["embedding"] = [np.asarray(x, dtype=np.float32) for x in f]
        cache.parent.mkdir(parents=True, exist_ok=True)
        feats.to_parquet(cache, index=False)
        meta = {"model": args.model_name, "weights": args.model_weights,
                "img_size": args.img_size, "normalization": "L2", "n": int(len(feats))}
        cache.with_suffix(".json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
        print("saved features:", cache)

    if args.common_min_count > 0:
        locs = [str(x) for x in (args.source_locations or [args.source_location])] + [str(t) for t in args.targets]
        sub = feats[feats["location"].isin(locs)]
        counts = sub.groupby(["location", "label"]).size().unstack(fill_value=0)
        keep = [int(c) for c in counts.columns if (counts[c] >= args.common_min_count).all()]
        feats = feats[feats["label"].isin(keep)].reset_index(drop=True)
        print(f"common_min_count={args.common_min_count} keep={keep} classes={[CATEGORIES[c] for c in keep]}")

    source_locs = [str(x) for x in (args.source_locations or [args.source_location])]
    src = feats[feats["location"].isin(source_locs)].reset_index(drop=True)
    tr, va = train_test_split(src, test_size=0.2, stratify=src["label"], random_state=args.seed)
    if args.min_source_count > 0:
        counts = tr["label"].value_counts()
        keep = [c for c in counts.index if counts[c] >= args.min_source_count]
        tr = tr[tr["label"].isin(keep)].reset_index(drop=True)
        va = va[va["label"].isin(keep)].reset_index(drop=True)
        print(f"min_source_count={args.min_source_count} keep={sorted(int(x) for x in keep)}")
    X_tr, y_tr = stack(tr), tr["label"].to_numpy()
    X_va, y_va = stack(va), va["label"].to_numpy()
    classes = np.unique(y_tr)
    print(f"sources L{'+'.join(source_locs)}: train={len(tr)} val={len(va)} classes={classes.tolist()}")

    scaler = StandardScaler()
    clf = LogisticRegression(max_iter=3000, C=args.C, class_weight="balanced")
    clf.fit(scaler.fit_transform(X_tr), y_tr)
    pred_va = clf.predict(scaler.transform(X_va))
    src_acc = float(accuracy_score(y_va, pred_va))
    src_f1 = float(f1_score(y_va, pred_va, average="macro"))
    print(f"source val acc={src_acc:.4f} macro-F1={src_f1:.4f}")

    all_rows = []
    per_class_frames = []
    prior_rows = []
    t0 = time.time()
    for target in args.targets:
        tg = feats[feats["location"] == str(target)].reset_index(drop=True)
        if args.min_source_count > 0:
            tg = tg[tg["label"].isin(classes)].reset_index(drop=True)
        if len(tg) == 0:
            print("skip empty target", target)
            continue
        X_t, y_t = stack(tg), tg["label"].to_numpy()
        probs = clf.predict_proba(scaler.transform(X_t))
        if args.prior_source == "uniform":
            pi_s = np.ones(len(clf.classes_), dtype=float) / len(clf.classes_)
        else:
            pi_s = np.array([(y_tr == c).mean() for c in clf.classes_], dtype=float)
        if args.prior_correction == "em":
            probs_adj, pi_t = em_prior_correction(probs, pi_s, n_iters=args.prior_iters)
            pred_t = clf.classes_[np.argmax(probs_adj, axis=1)]
        else:
            pi_t = probs.mean(axis=0)
            pred_t = clf.classes_[np.argmax(probs, axis=1)]
        for i, c in enumerate(clf.classes_):
            prior_rows.append({
                "target": target, "class": int(c), "category": CATEGORIES[int(c)],
                "source_prior": float(pi_s[i]), "est_target_prior": float(pi_t[i]),
            })
        acc = float(accuracy_score(y_t, pred_t))
        f1 = float(f1_score(y_t, pred_t, average="macro"))
        print(f"target L{target}: n={len(tg)} acc={acc:.4f} macro-F1={f1:.4f}")

        gamma = median_heuristic_gamma(X_va, X_t, seed=args.seed, max_samples=512)
        ws, _ = make_windows(X_tr, args.window, args.step)
        wt, _ = make_windows(X_t, args.window, args.step)
        m_s = [mmd_rbf(X_va, w, gamma) for w in ws]
        m_t = [mmd_rbf(X_va, w, gamma) for w in wt]
        delay, fpr, thr, _ = threshold_alarm(m_s, m_t, k=args.threshold_k)
        print(f"  drift: delay={delay} fpr={fpr:.3f} thr={thr:.5f} source_windows={len(m_s)} target_windows={len(m_t)}")

        pd_o = prototype_displacement(X_tr, y_tr, X_t, y_t, classes=classes)
        pd_p = prototype_displacement(X_tr, y_tr, X_t, pred_t, classes=classes)
        cmmd = class_conditional_mmd(X_tr, y_tr, X_t, y_t, gamma=gamma, classes=classes)
        src_c = per_class_acc(y_va, pred_va, classes)
        tgt_c = per_class_acc(y_t, pred_t, classes)
        pd_o_map = {r["class"]: r["pd"] for r in pd_o}
        pd_p_map = {r["class"]: r["pd"] for r in pd_p}
        cmmd_map = {r["class"]: r["mmd"] for r in cmmd}
        rows = []
        for c in classes:
            c = int(c)
            if c not in tgt_c:
                continue
            rows.append({
                "target": target, "class": c, "category": CATEGORIES[c],
                "pd_oracle": pd_o_map.get(c, np.nan),
                "pd_pseudo": pd_p_map.get(c, np.nan),
                "class_mmd": cmmd_map.get(c, np.nan),
                "source_acc": src_c.get(c, np.nan),
                "target_acc": tgt_c.get(c, np.nan),
                "acc_drop": src_c.get(c, np.nan) - tgt_c.get(c, np.nan),
            })
        pc = pd.DataFrame(rows)
        per_class_frames.append(pc)
        valid = pc.dropna(subset=["pd_oracle", "acc_drop"])
        rho_o = float(spearmanr(valid["pd_oracle"], valid["acc_drop"]).statistic) if len(valid) >= 3 else np.nan
        valid = pc.dropna(subset=["pd_pseudo", "acc_drop"])
        rho_p = float(spearmanr(valid["pd_pseudo"], valid["acc_drop"]).statistic) if len(valid) >= 3 else np.nan

        all_rows.append({
            "target": target,
            "n_target": int(len(tg)),
            "target_acc": acc,
            "target_macro_f1": f1,
            "mean_pd_oracle": float(pc["pd_oracle"].mean()),
            "mean_pd_pseudo": float(pc["pd_pseudo"].mean()),
            "spearman_oracle": rho_o,
            "spearman_pseudo": rho_p,
            "drift_delay": delay,
            "drift_fpr": fpr,
            "drift_threshold": thr,
            "n_source_windows": len(m_s),
            "n_target_windows": len(m_t),
        })

    metrics = pd.DataFrame(all_rows)
    metrics.to_csv(out / "per_target.csv", index=False)
    pd.DataFrame(prior_rows).to_csv(out / "prior_estimates.csv", index=False)
    if per_class_frames:
        pd.concat(per_class_frames, ignore_index=True).to_csv(out / "per_class.csv", index=False)
    summary = {
        "config": vars(args),
        "source": {"locations": source_locs, "n_train": len(tr), "n_val": len(va),
                   "acc": src_acc, "macro_f1": src_f1},
        "targets": metrics.to_dict(orient="records"),
        "elapsed_sec": time.time() - t0,
    }
    (out / "metrics.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2, default=float), encoding="utf-8")

    lines = [
        "# TerraIncognita MVP",
        "",
        f"- Source: locations {'+'.join(source_locs)}",
        f"- Targets: {args.targets}",
        f"- Backbone: DINOv2 ViT-S/14 @{args.img_size}, L2, C={args.C}",
        f"- Drift: threshold, window={args.window}, step={args.step}, k={args.threshold_k}",
        "",
        "## Source",
        "",
        f"- train={len(tr)}, val={len(va)}, acc={src_acc:.4f}, macro-F1={src_f1:.4f}",
        "",
        "## Targets",
        "",
        metrics.round(4).to_string(index=False),
    ]
    (out / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n", metrics.round(4).to_string(index=False))
    print("saved:", out)


if __name__ == "__main__":
    main()
