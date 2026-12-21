# -*- coding: utf-8 -*-
"""M3 attention rollout diagnosis on PACS (ViT-B/14)."""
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
import torch.nn.functional as F
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.pacs import PACSImageDataset, load_pacs_parquet
from src.features.dinov2 import build_model, build_transform

CACHE = ROOT / "data" / "features" / "pacs_vitb14_336_photo_cartoon_l2.parquet"
OUT = ROOT / "results" / "attention_mvp"
OUT.mkdir(parents=True, exist_ok=True)
WEIGHTS = r"D:\视觉大作业\data\vit_b_14\model.safetensors"


def stack(df):
    return np.vstack([np.asarray(x, dtype=np.float32) for x in df["embedding"].values])


def stratified_sample(df, n_per_class, seed=0):
    parts = []
    for _, group in df.groupby("label"):
        parts.append(group.sample(n=min(n_per_class, len(group)), random_state=seed))
    return pd.concat(parts, ignore_index=True)


def attention_rollout(attentions, device, discard_ratio=0.8):
    n = attentions[0].shape[-1]
    b = attentions[0].shape[0]
    eye = torch.eye(n, device=device).unsqueeze(0).expand(b, -1, -1)
    rollout = eye
    for attn in attentions:
        a = attn.mean(dim=1)  # B,N,N
        if discard_ratio > 0:
            flat = a.view(b, -1)
            k = max(1, int(flat.shape[1] * discard_ratio))
            threshold = flat.kthvalue(k, dim=1).values
            flat = flat.masked_fill(flat < threshold.unsqueeze(1), 0)
            a = flat.view_as(a)
        a = a + eye
        a = a / a.sum(dim=-1, keepdim=True)
        rollout = a @ rollout
    return rollout[:, 0, 1:]  # CLS -> patch tokens


def main():
    df = load_pacs_parquet()
    photo = df[df.domain == "photo"].reset_index(drop=True)
    cartoon = df[df.domain == "cartoon"].reset_index(drop=True)
    _, photo_val = train_test_split(photo, test_size=0.2, stratify=photo["label"], random_state=0)
    src_sample = stratified_sample(photo_val, 15, seed=0)
    tgt_sample = stratified_sample(cartoon, 30, seed=0)
    print("samples:", len(src_sample), len(tgt_sample))

    # classifier from cached features (same as main PACS MVP)
    feats = pd.read_parquet(CACHE)
    fphoto = feats[feats.domain == "photo"].reset_index(drop=True)
    ftr, _ = train_test_split(fphoto, test_size=0.2, stratify=fphoto["label"], random_state=0)
    Xtr, ytr = stack(ftr), ftr["label"].to_numpy()
    scaler = StandardScaler()
    clf = LogisticRegression(max_iter=3000, C=1.0, class_weight="balanced")
    clf.fit(scaler.fit_transform(Xtr), ytr)

    model = build_model("vit_base_patch14_dinov2.lvd142m", 336, "cuda", weights_path=WEIGHTS)
    transform = build_transform(336)
    device = "cuda"
    img_size = 336
    grid = img_size // 14
    n_tokens = 1 + grid * grid

    # hooks for each block's attention weights
    # timm's fused SDPA path bypasses attn_drop, so disable it for rollout.
    for block in model.blocks:
        block.attn.fused_attn = False
    attns = []
    hooks = []
    for block in model.blocks:
        hooks.append(block.attn.attn_drop.register_forward_hook(
            lambda m, i, o: attns.append(o.detach())
        ))

    src_ds = PACSImageDataset(src_sample, transform)
    tgt_ds = PACSImageDataset(tgt_sample, transform)
    src_maps = np.zeros((len(src_sample), grid, grid), dtype=np.float32)
    tgt_maps = np.zeros((len(tgt_sample), grid, grid), dtype=np.float32)
    src_pred = np.zeros(len(src_sample), dtype=int)
    tgt_pred = np.zeros(len(tgt_sample), dtype=int)
    src_feat = np.zeros((len(src_sample), 768), dtype=np.float32)
    tgt_feat = np.zeros((len(tgt_sample), 768), dtype=np.float32)

    def run_sample(ds, maps, preds, feat_out):
        loader = DataLoader(ds, batch_size=4, shuffle=False, num_workers=0)
        for x, y, idx in loader:
            x = x.to(device)
            attns.clear()
            with torch.no_grad():
                f = model(x)
                f = F.normalize(f.float(), dim=1)
                maps_b = attention_rollout(attns, device)
            maps_b = maps_b.view(len(x), grid, grid).cpu().numpy()
            maps[idx.numpy()] = maps_b
            feat_out[idx.numpy()] = f.cpu().numpy()
            probs = clf.predict_proba(scaler.transform(f.cpu().numpy()))
            preds[idx.numpy()] = clf.classes_[np.argmax(probs, axis=1)]
        for h in hooks:
            pass

    run_sample(src_ds, src_maps, src_pred, src_feat)
    run_sample(tgt_ds, tgt_maps, tgt_pred, tgt_feat)
    for h in hooks:
        h.remove()

    # metrics
    yy, xx = np.mgrid[0:grid, 0:grid]
    center = np.zeros((grid, grid), dtype=bool)
    c0, c1 = grid // 4, grid - grid // 4
    center[c0:c1, c0:c1] = True
    yy = yy / (grid - 1)
    xx = xx / (grid - 1)

    def metrics(maps, labels, preds):
        rows = []
        for i, m in enumerate(maps):
            m = m.astype(np.float64)
            s = m.sum()
            p = m / max(s, 1e-12)
            a_center = float((p * center).sum())
            ent = float(-(p * np.log(p + 1e-12)).sum() / np.log(grid * grid))
            # center of mass normalized to [-0.5, 0.5]
            cy = float((p * (yy - 0.5)).sum())
            cx = float((p * (xx - 0.5)).sum())
            com_dist = float(np.sqrt(cy * cy + cx * cx))
            rows.append({
                "domain": "source" if labels is None else "target",
                "label": int(labels[i]) if labels is not None else -1,
                "pred": int(preds[i]),
                "correct": int(preds[i] == labels[i]) if labels is not None else -1,
                "a_center": a_center,
                "entropy": ent,
                "com_dist": com_dist,
                "com_y": cy,
                "com_x": cx,
            })
        return pd.DataFrame(rows)

    src_labels = src_sample["label"].to_numpy()
    tgt_labels = tgt_sample["label"].to_numpy()
    src_df = metrics(src_maps, src_labels, src_pred)
    src_df["domain"] = "source"
    tgt_df = metrics(tgt_maps, tgt_labels, tgt_pred)
    tgt_df["domain"] = "target"
    all_df = pd.concat([src_df, tgt_df], ignore_index=True)
    all_df.to_csv(OUT / "attention_metrics.csv", index=False)

    def summarize(d, name):
        return {
            "name": name, "n": int(len(d)),
            "a_center": float(d["a_center"].mean()),
            "entropy": float(d["entropy"].mean()),
            "com_dist": float(d["com_dist"].mean()),
            "acc": float(d["correct"].mean()) if "correct" in d and (d["correct"] >= 0).all() else None,
        }

    summary = {
        "source_photo": summarize(src_df, "source_photo"),
        "target_cartoon": summarize(tgt_df, "target_cartoon"),
        "target_correct": summarize(tgt_df[tgt_df.correct == 1], "target_correct"),
        "target_incorrect": summarize(tgt_df[tgt_df.correct == 0], "target_incorrect"),
        "note": "center = central 50% of 24x24 patch grid, a proxy for foreground; not an object mask",
    }
    (OUT / "attention_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    # mean maps
    def mean_map(maps):
        m = maps.mean(axis=0)
        return m / max(m.sum(), 1e-12)

    fig, axes = plt.subplots(1, 2, figsize=(8, 3.7), dpi=180)
    for ax, maps, title in [(axes[0], src_maps, "source photo (mean)"), (axes[1], tgt_maps, "target cartoon (mean)")]:
        im = ax.imshow(mean_map(maps), cmap="inferno")
        ax.set_title(title)
        ax.axis("off")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.suptitle("Mean attention rollout map (24x24 patches)", fontsize=11)
    fig.tight_layout()
    fig.savefig(OUT / "attention_mean_maps.png", bbox_inches="tight")
    plt.close(fig)

    # example overlay: 4 source + 4 target (prefer target errors)
    def load_img(row):
        return Image.open(BytesIO(row["image"]["bytes"])).convert("RGB").resize((img_size, img_size))

    tgt_order = list(tgt_df.sort_values("correct").index)[:4]
    src_order = list(src_df.index[:4])
    fig, axes = plt.subplots(2, 4, figsize=(13, 6.4), dpi=170)
    for j, idx in enumerate(src_order):
        row = src_sample.iloc[idx]
        ax = axes[0, j]
        ax.imshow(load_img(row))
        ax.imshow(src_maps[idx], cmap="jet", alpha=0.42)
        ax.set_title(f"photo y={row['label']} p={src_pred[idx]}\nA_c={src_df.loc[idx,'a_center']:.2f}", fontsize=8)
        ax.axis("off")
    for j, idx in enumerate(tgt_order):
        row = tgt_sample.iloc[idx]
        ax = axes[1, j]
        ax.imshow(load_img(row))
        ax.imshow(tgt_maps[idx], cmap="jet", alpha=0.42)
        ax.set_title(f"cartoon y={row['label']} p={tgt_pred[idx]}\nA_c={tgt_df.loc[idx,'a_center']:.2f}", fontsize=8)
        ax.axis("off")
    fig.suptitle("Attention rollout examples: photo vs cartoon", fontsize=11)
    fig.tight_layout()
    fig.savefig(OUT / "attention_examples.png", bbox_inches="tight")
    plt.close(fig)

    lines = [
        "# M3 Attention Rollout (PACS, ViT-B/14 @336)",
        "",
        "Center = central 50% of the 24x24 patch grid (proxy for foreground).",
        "",
        "## Summary",
        "",
        json.dumps(summary, ensure_ascii=False, indent=2),
        "",
        "Files: attention_metrics.csv, attention_examples.png, attention_mean_maps.png",
    ]
    (OUT / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print("saved:", OUT)


if __name__ == "__main__":
    main()
