# -*- coding: utf-8 -*-
"""PACS MVP: DINOv2 linear probe + MMD/ADWIN drift + representation geometry."""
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
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.pacs import load_pacs_parquet
from src.diagnosis.geometry import (
    class_conditional_mmd,
    plot_pd_c,
    plot_umap,
    prototype_displacement,
)
from src.drift.detectors import (
    adwin_alarms,
    make_windows,
    median_heuristic_gamma,
    mmd_rbf,
    threshold_alarm,
)
from src.features.dinov2 import build_model, build_transform, extract_features


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--source", default="photo", choices=["photo", "art_painting", "cartoon", "sketch"])
    p.add_argument("--target", default="cartoon", choices=["photo", "art_painting", "cartoon", "sketch"])
    p.add_argument("--model-name", default="vit_base_patch14_dinov2.lvd142m")
    p.add_argument("--model-weights", default=str(ROOT / "data" / "vit_b_14" / "model.safetensors"))
    p.add_argument("--img-size", type=int, default=336)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--feature-norm", default="l2", choices=["l2", "raw"])
    p.add_argument("--window", type=int, default=256)
    p.add_argument("--step", type=int, default=128)
    p.add_argument("--detector", default="threshold", choices=["adwin", "threshold"])
    p.add_argument("--threshold-k", type=float, default=7.0)
    p.add_argument("--adwin-delta", type=float, default=0.002)
    p.add_argument("--C", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--max-umap-points", type=int, default=3000)
    p.add_argument("--force-features", action="store_true")
    p.add_argument("--num-workers", type=int, default=0)
    p.add_argument("--device", default="cuda" if __import__("torch").cuda.is_available() else "cpu")
    p.add_argument("--out-dir", default=str(ROOT / "results" / "pacs_mvp"))
    return p.parse_args()


def stack_embeddings(df: pd.DataFrame) -> np.ndarray:
    return np.vstack([np.asarray(x, dtype=np.float32) for x in df["embedding"].values])


def per_class_accuracy(y_true, y_pred, classes):
    out = {}
    for c in classes:
        m = y_true == c
        if m.sum() > 0:
            out[int(c)] = float((y_pred[m] == y_true[m]).mean())
    return out


def main():
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    feat_dir = ROOT / "data" / "features"
    feat_dir.mkdir(parents=True, exist_ok=True)
    if "small" in args.model_name:
        model_short = "vits14"
    elif "base" in args.model_name:
        model_short = "vitb14"
    else:
        model_short = args.model_name.split("_")[1]
    cache_path = feat_dir / f"pacs_{model_short}_{args.img_size}_{args.source}_{args.target}_{args.feature_norm}.parquet"
    meta_path = feat_dir / f"pacs_{model_short}_{args.img_size}_{args.source}_{args.target}_{args.feature_norm}.json"

    t0 = time.time()
    print("=" * 72)
    print("PACS MVP")
    print(f"source={args.source} target={args.target} model={args.model_name} img_size={args.img_size}")
    print("=" * 72)

    df = load_pacs_parquet()
    print("dataset:", df.shape, dict(df["domain"].value_counts()))

    source_df = df[df["domain"] == args.source].copy()
    target_df = df[df["domain"] == args.target].copy()
    train_df, val_df = train_test_split(
        source_df, test_size=0.2, stratify=source_df["label"], random_state=args.seed
    )
    train_df = train_df.copy(); train_df["split"] = "source_train"
    val_df = val_df.copy(); val_df["split"] = "source_val"
    target_df = target_df.copy(); target_df["split"] = "target_test"
    all_df = pd.concat([train_df, val_df, target_df], ignore_index=True)
    print("split:", {k: int((all_df["split"] == k).sum()) for k in ["source_train", "source_val", "target_test"]})

    feats_df = None
    if cache_path.exists() and not args.force_features:
        print("loading cached features:", cache_path)
        feats_df = pd.read_parquet(cache_path)
        cached_domains = set(feats_df["domain"].unique())
        expected_domains = {args.source, args.target}
        if cached_domains != expected_domains:
            print(f"cache domain mismatch: cached={sorted(cached_domains)} expected={sorted(expected_domains)}")
            print("re-extracting features...")
            feats_df = None
    if feats_df is None:
        print("extracting features (first run may take a few minutes)...")
        model = build_model(args.model_name, args.img_size, args.device, weights_path=args.model_weights)
        transform = build_transform(args.img_size)
        feats, labels, indices = extract_features(
            all_df, model, transform, device=args.device,
            batch_size=args.batch_size, num_workers=args.num_workers,
            normalize=(args.feature_norm == "l2"),
        )
        feats_df = all_df.iloc[indices].reset_index(drop=True)[["domain", "label", "split"]].copy()
        feats_df["embedding"] = [np.asarray(x, dtype=np.float32) for x in feats]
        feats_df.to_parquet(cache_path, index=False)
        meta = {
            "model": args.model_name, "img_size": args.img_size,
            "normalization": args.feature_norm,
            "n": int(len(feats_df)), "source": args.source, "target": args.target,
        }
        meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
        print("saved features:", cache_path)

    photo = feats_df[feats_df["domain"] == args.source].reset_index(drop=True)
    target = feats_df[feats_df["domain"] == args.target].reset_index(drop=True)
    tr, va = train_test_split(
        photo, test_size=0.2, stratify=photo["label"], random_state=args.seed
    )
    train = tr.copy()
    val = va.copy()
    print("split:", {"source_train": len(train), "source_val": len(val), "target_test": len(target)})
    X_train, y_train = stack_embeddings(train), train["label"].to_numpy()
    X_val, y_val = stack_embeddings(val), val["label"].to_numpy()
    X_target, y_target = stack_embeddings(target), target["label"].to_numpy()
    classes = np.unique(y_train)

    # ---------- linear probe ----------
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    clf = LogisticRegression(max_iter=3000, C=args.C, class_weight="balanced")
    clf.fit(X_train_s, y_train)
    pred_val = clf.predict(scaler.transform(X_val))
    pred_target = clf.predict(scaler.transform(X_target))
    acc_val = float(accuracy_score(y_val, pred_val))
    acc_target = float(accuracy_score(y_target, pred_target))
    f1_val = float(f1_score(y_val, pred_val, average="macro"))
    f1_target = float(f1_score(y_target, pred_target, average="macro"))
    print(f"linear probe: source_val acc={acc_val:.4f} f1={f1_val:.4f} | target acc={acc_target:.4f} f1={f1_target:.4f}")

    # ---------- drift detection ----------
    gamma = median_heuristic_gamma(X_val, X_target, seed=args.seed)
    ws, starts_s = make_windows(X_train, args.window, args.step)
    wt, starts_t = make_windows(X_target, args.window, args.step)
    mmd_s = [mmd_rbf(X_val, w, gamma) for w in ws]
    mmd_t = [mmd_rbf(X_val, w, gamma) for w in wt]
    series = np.array(mmd_s + mmd_t, dtype=float)
    transition = len(mmd_s)
    threshold = None
    if args.detector == "adwin":
        alarms = adwin_alarms(series, delta=args.adwin_delta)
        first_after = next((a for a in alarms if a >= transition), None)
        delay = None if first_after is None else int(first_after - transition)
        fpr = float(sum(1 for a in alarms if a < transition) / max(transition, 1))
        alarm_flags = [i in alarms for i in range(len(series))]
    else:
        delay, fpr, threshold, flags_t = threshold_alarm(mmd_s, mmd_t, k=args.threshold_k)
        alarm_flags = [False] * len(mmd_s) + [bool(x) for x in flags_t]
    print(f"drift({args.detector}): source_windows={len(mmd_s)} target_windows={len(mmd_t)} "
          f"delay={delay} fpr={fpr:.3f} threshold={threshold}")
    drift_df = pd.DataFrame({
        "index": np.arange(len(series)),
        "phase": ["source"] * len(mmd_s) + ["target"] * len(mmd_t),
        "window_start": starts_s + starts_t,
        "mmd": series,
        "alarm": alarm_flags,
    })
    drift_df.to_csv(out_dir / "drift_windows.csv", index=False)

    # ---------- geometry ----------
    pd_oracle = prototype_displacement(X_train, y_train, X_target, y_target, classes=classes)
    pd_pseudo = prototype_displacement(X_train, y_train, X_target, pred_target, classes=classes)
    cmmd = class_conditional_mmd(X_train, y_train, X_target, y_target, gamma=gamma, classes=classes)
    src_acc_c = per_class_accuracy(y_val, pred_val, classes)
    tgt_acc_c = per_class_accuracy(y_target, pred_target, classes)

    pd_oracle_map = {r["class"]: r["pd"] for r in pd_oracle}
    pd_pseudo_map = {r["class"]: r["pd"] for r in pd_pseudo}
    mmd_map = {r["class"]: r["mmd"] for r in cmmd}
    rows = []
    for c in classes:
        c = int(c)
        if c not in tgt_acc_c:
            continue
        rows.append({
            "class": c,
            "pd_oracle": pd_oracle_map.get(c, np.nan),
            "pd_pseudo": pd_pseudo_map.get(c, np.nan),
            "class_mmd": mmd_map.get(c, np.nan),
            "source_acc": src_acc_c.get(c, np.nan),
            "target_acc": tgt_acc_c.get(c, np.nan),
            "acc_drop": src_acc_c.get(c, np.nan) - tgt_acc_c.get(c, np.nan),
        })
    per_class = pd.DataFrame(rows).sort_values("class")
    per_class.to_csv(out_dir / "per_class.csv", index=False)

    valid = per_class.dropna(subset=["pd_oracle", "acc_drop"])
    rho_oracle = float(spearmanr(valid["pd_oracle"], valid["acc_drop"]).statistic) if len(valid) >= 3 else float("nan")
    valid_p = per_class.dropna(subset=["pd_pseudo", "acc_drop"])
    rho_pseudo = float(spearmanr(valid_p["pd_pseudo"], valid_p["acc_drop"]).statistic) if len(valid_p) >= 3 else float("nan")
    print(f"geometry: mean PD oracle={per_class['pd_oracle'].mean():.3f} pseudo={per_class['pd_pseudo'].mean():.3f}")
    print(f"geometry: Spearman(PD, acc_drop) oracle={rho_oracle:.3f} pseudo={rho_pseudo:.3f}")

    plot_pd_c(pd_oracle, out_dir / "pd_c_oracle.png", title=f"Prototype displacement: {args.source} -> {args.target}")
    plot_umap(
        np.vstack([X_train, X_target]),
        np.concatenate([y_train, y_target]),
        np.array([args.source] * len(X_train) + [args.target] * len(X_target)),
        out_dir / "umap.png",
        seed=args.seed,
        max_points=args.max_umap_points,
    )

    metrics = {
        "config": vars(args),
        "dataset": {
            "n_total": int(len(df)),
            "n_source_train": int(len(train)),
            "n_source_val": int(len(val)),
            "n_target": int(len(target)),
        },
        "linear_probe": {
            "source_val_acc": acc_val,
            "source_val_macro_f1": f1_val,
            "target_acc": acc_target,
            "target_macro_f1": f1_target,
            "C": args.C,
            "class_weight": "balanced",
            "feature_norm": args.feature_norm,
        },
        "drift": {
            "detector": args.detector,
            "threshold": threshold,
            "threshold_k": args.threshold_k if args.detector == "threshold" else None,
            "adwin_delta": args.adwin_delta if args.detector == "adwin" else None,
            "gamma": float(gamma),
            "window": args.window,
            "step": args.step,
            "n_source_windows": len(mmd_s),
            "n_target_windows": len(mmd_t),
            "alarm_indices": [int(i) for i, v in enumerate(alarm_flags) if v],
            "detection_delay_windows": delay,
            "false_positive_rate": fpr,
        },
        "geometry": {
            "spearman_pd_oracle_vs_acc_drop": rho_oracle,
            "spearman_pd_pseudo_vs_acc_drop": rho_pseudo,
            "mean_pd_oracle": float(per_class["pd_oracle"].mean()),
            "mean_pd_pseudo": float(per_class["pd_pseudo"].mean()),
        },
    }
    with open(out_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2, default=float)

    summary = f"""# PACS MVP

- Source → Target: **{args.source} → {args.target}**
- Backbone: `{args.model_name}` @ {args.img_size}, frozen, {args.feature_norm}-normalized
- Split: source_train={len(train)}, source_val={len(val)}, target={len(target)}
- Linear probe: source_val acc={acc_val:.4f}, macro-F1={f1_val:.4f}
- Target: acc={acc_target:.4f}, macro-F1={f1_target:.4f}
- Drift: window={args.window}, step={args.step}, detector={args.detector}
- Alarms: {[i for i, v in enumerate(alarm_flags) if v]}; detection delay={delay} windows; FPR={fpr:.3f}
- Geometry: mean PD_c oracle={per_class['pd_oracle'].mean():.3f}, pseudo={per_class['pd_pseudo'].mean():.3f}
- Spearman(PD_c, accuracy drop): oracle={rho_oracle:.3f}, pseudo={rho_pseudo:.3f}
- Elapsed: {time.time() - t0:.1f}s
"""
    (out_dir / "summary.md").write_text(summary, encoding="utf-8")
    print("\n" + summary)
    print("saved to:", out_dir)


if __name__ == "__main__":
    main()
