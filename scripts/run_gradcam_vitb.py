# -*- coding: utf-8 -*-
"""M3 P1: Grad-CAM on the main ViT-B/14 linear probe."""
import json
import sys
from io import BytesIO
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.data.pacs import PACSImageDataset, load_pacs_parquet  # noqa: E402
from src.features.dinov2 import build_model, build_transform  # noqa: E402

OUT = ROOT / "results" / "gradcam_vitb"
OUT.mkdir(parents=True, exist_ok=True)
CACHE = ROOT / "data" / "features" / "pacs_vitb14_336_photo_cartoon_l2.parquet"
WEIGHTS = ROOT / "data" / "vit_b_14" / "model.safetensors"
MODEL_NAME = "vit_base_patch14_dinov2.lvd142m"
IMG_SIZE = 336
DEVICE = "cuda"


class ViTWithProbe(nn.Module):
    def __init__(self, backbone, weight, bias):
        super().__init__()
        self.backbone = backbone
        self.head_weight = nn.Parameter(weight, requires_grad=False)
        self.head_bias = nn.Parameter(bias, requires_grad=False)

    def forward(self, x):
        f = self.backbone(x)
        f = F.normalize(f.float(), dim=1)
        return f @ self.head_weight.T + self.head_bias


def stratified_sample(df, n_per_class, seed=0):
    parts = []
    for _, g in df.groupby("label"):
        parts.append(g.sample(n=min(n_per_class, len(g)), random_state=seed))
    return pd.concat(parts, ignore_index=True)


def stack(df):
    return np.vstack([np.asarray(x, dtype=np.float32) for x in df["embedding"].values])


def main():
    feats = pd.read_parquet(CACHE)
    # cache order is [source_train, source_val, target], matching run_pacs_mvp.py
    df = load_pacs_parquet()
    source_df = df[df["domain"] == "photo"].copy()
    target_df = df[df["domain"] == "cartoon"].copy()
    train_df, val_df = train_test_split(
        source_df, test_size=0.2, stratify=source_df["label"], random_state=0
    )
    train_df = train_df.copy(); train_df["split"] = "source_train"
    val_df = val_df.copy(); val_df["split"] = "source_val"
    target_df = target_df.copy(); target_df["split"] = "target_test"
    all_df = pd.concat([train_df, val_df, target_df], ignore_index=True)
    assert len(all_df) == len(feats), (len(all_df), len(feats))
    assert (all_df["label"].astype(int).values == feats["label"].astype(int).values).all()
    feats = feats.copy()
    feats["image"] = all_df["image"].values

    photo = feats[feats.domain == "photo"].reset_index(drop=True)
    cart = feats[feats.domain == "cartoon"].reset_index(drop=True)
    tr = photo[photo.split == "source_train"].reset_index(drop=True)
    va = photo[photo.split == "source_val"].reset_index(drop=True)
    cartoon = cart
    X_tr, y_tr = stack(tr), tr["label"].to_numpy()
    X_va, y_va = stack(va), va["label"].to_numpy()
    scaler = StandardScaler().fit(X_tr)
    clf = LogisticRegression(max_iter=3000, C=1.0, class_weight="balanced")
    clf.fit(scaler.transform(X_tr), y_tr)
    src_val_acc = float(accuracy_score(y_va, clf.predict(scaler.transform(X_va))))

    coef = clf.coef_.astype(np.float32)
    intercept = clf.intercept_.astype(np.float32)
    scale = scaler.scale_.astype(np.float32)
    mean = scaler.mean_.astype(np.float32)
    W = coef / scale
    b = intercept - W @ mean
    head_w = torch.tensor(W, dtype=torch.float32, device=DEVICE)
    head_b = torch.tensor(b, dtype=torch.float32, device=DEVICE)
    backbone = build_model(MODEL_NAME, IMG_SIZE, DEVICE, str(WEIGHTS))
    model = ViTWithProbe(backbone, head_w, head_b).to(DEVICE)
    model.eval()

    # sanity check: reproduce cached-feature linear probe predictions on a batch
    tf = build_transform(IMG_SIZE)
    check_df = va.head(16).reset_index(drop=True)
    check_ds = PACSImageDataset(check_df, tf)
    with torch.no_grad():
        xb = torch.stack([check_ds[i][0] for i in range(len(check_ds))]).to(DEVICE)
        logits = model(xb)
        pred = logits.argmax(1).cpu().numpy()
    cached_logits = clf.decision_function(scaler.transform(X_va[:16]))
    cache_pred = cached_logits.argmax(1)
    match = float((pred == cache_pred).mean())
    print(f"source_val_acc={src_val_acc:.4f} wrapper_vs_cached_agreement={match:.3f}")

    # use the validation rows from the cache order for source sample
    src_sample = stratified_sample(va, 15, seed=0).reset_index(drop=True)
    tgt_sample = stratified_sample(cartoon, 30, seed=0).reset_index(drop=True)
    assert "image" in src_sample.columns and "image" in tgt_sample.columns

    from pytorch_grad_cam import GradCAM
    from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

    H = W_grid = IMG_SIZE // 14

    def reshape_transform(tensor):
        return tensor[:, 1:, :].reshape(tensor.size(0), H, W_grid, tensor.size(2)).permute(0, 3, 1, 2)

    cam = GradCAM(model=model, target_layers=[model.backbone.blocks[-1].norm1],
                  reshape_transform=reshape_transform)

    def run_sample(sample_df, name):
        ds = PACSImageDataset(sample_df, tf)
        loader = DataLoader(ds, batch_size=1, shuffle=False, num_workers=0)
        preds_all, correct_all, maps = [], [], []
        for x, y, _ in loader:
            x_dev = x.to(DEVICE)
            with torch.no_grad():
                logits = model(x_dev)
                p = int(logits.argmax(1).item())
            grayscale = cam(input_tensor=x, targets=[ClassifierOutputTarget(p)])
            maps.append(grayscale[0].astype(np.float32))
            preds_all.append(p)
            correct_all.append(int(p == int(y.item())))
        preds_all = np.asarray(preds_all)
        correct_all = np.asarray(correct_all)
        maps = np.stack(maps, axis=0)
        grid = maps.shape[1]
        yy, xx = np.mgrid[0:grid, 0:grid]
        center = np.zeros((grid, grid), dtype=bool)
        c0, c1 = grid // 4, grid - grid // 4
        center[c0:c1, c0:c1] = True
        yy = yy / max(grid - 1, 1)
        xx = xx / max(grid - 1, 1)
        rows = []
        for i, m in enumerate(maps):
            p = m / max(m.sum(), 1e-12)
            rows.append({
                "domain": name, "label": int(sample_df.iloc[i]["label"]),
                "pred": int(preds_all[i]), "correct": int(correct_all[i]),
                "a_center": float((p * center).sum()),
                "entropy": float(-(p * np.log(p + 1e-12)).sum() / np.log(grid * grid)),
                "com_dist": float(np.sqrt(((p * (yy - 0.5)).sum()) ** 2 + ((p * (xx - 0.5)).sum()) ** 2)),
            })
        return pd.DataFrame(rows), maps, preds_all, correct_all

    src_df, src_maps, _, _ = run_sample(src_sample, "source")
    tgt_df, tgt_maps, _, _ = run_sample(tgt_sample, "target")
    all_df = pd.concat([src_df, tgt_df], ignore_index=True)
    all_df.to_csv(OUT / "gradcam_metrics.csv", index=False)

    def summ(d, name):
        return {
            "name": name, "n": len(d),
            "a_center": float(d["a_center"].mean()),
            "entropy": float(d["entropy"].mean()),
            "com_dist": float(d["com_dist"].mean()),
            "acc": float(d["correct"].mean()) if len(d) else None,
        }

    summary = {
        "model": MODEL_NAME,
        "img_size": IMG_SIZE,
        "source_val_acc": src_val_acc,
        "wrapper_vs_cached_agreement": match,
        "source": summ(src_df, "source"),
        "target": summ(tgt_df, "target"),
        "target_correct": summ(tgt_df[tgt_df.correct == 1], "target_correct"),
        "target_incorrect": summ(tgt_df[tgt_df.correct == 0], "target_incorrect"),
        "cam_grid": int(src_maps.shape[1]),
        "note": "Grad-CAM target = predicted class; center = central 50% of CAM map; ViT-B/14 + frozen-feature linear probe",
    }
    (OUT / "gradcam_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    def load_img(row):
        return Image.open(BytesIO(row["image"]["bytes"])).convert("RGB").resize((IMG_SIZE, IMG_SIZE))

    def show_map(ax, img, m, title):
        ax.imshow(img)
        ax.imshow(m, cmap="jet", alpha=0.42, extent=(0, img.width, img.height, 0))
        ax.set_title(title, fontsize=8)
        ax.axis("off")

    tgt_order = list(tgt_df.sort_values("correct").index)[:4]
    src_order = list(src_df.index[:4])
    fig, axes = plt.subplots(2, 4, figsize=(13, 6.4), dpi=170)
    for j, idx in enumerate(src_order):
        show_map(axes[0, j], load_img(src_sample.iloc[idx]), src_maps[idx],
                 f"photo y={src_df.loc[idx,'label']} p={src_df.loc[idx,'pred']}\nA_c={src_df.loc[idx,'a_center']:.2f}")
    for j, idx in enumerate(tgt_order):
        show_map(axes[1, j], load_img(tgt_sample.iloc[idx]), tgt_maps[idx],
                 f"cartoon y={tgt_df.loc[idx,'label']} p={tgt_df.loc[idx,'pred']}\nA_c={tgt_df.loc[idx,'a_center']:.2f}")
    fig.suptitle("ViT-B/14 + linear probe Grad-CAM examples: photo vs cartoon", fontsize=11)
    fig.tight_layout()
    fig.savefig(OUT / "gradcam_examples.png", bbox_inches="tight")
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(8, 3.7), dpi=180)
    for ax, maps, title in [(axes[0], src_maps, "source photo (mean)"), (axes[1], tgt_maps, "target cartoon (mean)")]:
        im = ax.imshow(maps.mean(0), cmap="jet")
        ax.set_title(title)
        ax.axis("off")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.suptitle("Mean ViT-B Grad-CAM map", fontsize=11)
    fig.tight_layout()
    fig.savefig(OUT / "gradcam_mean_maps.png", bbox_inches="tight")
    plt.close(fig)

    lines = ["# M3 Grad-CAM (ViT-B/14 + linear probe, PACS)", "", json.dumps(summary, ensure_ascii=False, indent=2)]
    (OUT / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print("saved:", OUT)


if __name__ == "__main__":
    main()
