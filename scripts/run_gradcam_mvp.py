# -*- coding: utf-8 -*-
"""M3 Grad-CAM diagnosis on PACS with a ResNet-50 baseline."""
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
from PIL import Image
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader
from torchvision import models, transforms
from torchvision.models import ResNet50_Weights

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.data.pacs import PACSImageDataset, load_pacs_parquet

OUT = ROOT / "results" / "gradcam_mvp"
OUT.mkdir(parents=True, exist_ok=True)


def stratified_sample(df, n_per_class, seed=0):
    parts = []
    for _, g in df.groupby("label"):
        parts.append(g.sample(n=min(n_per_class, len(g)), random_state=seed))
    return pd.concat(parts, ignore_index=True)


def main():
    df = load_pacs_parquet()
    photo = df[df.domain == "photo"].reset_index(drop=True)
    cartoon = df[df.domain == "cartoon"].reset_index(drop=True)
    tr_df, va_df = train_test_split(photo, test_size=0.2, stratify=photo["label"], random_state=0)
    train_tf = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
    ])
    eval_tf = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
    ])
    device = "cuda"
    train_ds = PACSImageDataset(tr_df, train_tf)
    va_ds = PACSImageDataset(va_df, eval_tf)
    train_loader = DataLoader(train_ds, batch_size=32, shuffle=True, num_workers=0)
    va_loader = DataLoader(va_ds, batch_size=32, shuffle=False, num_workers=0)

    model = models.resnet50(weights=ResNet50_Weights.DEFAULT)
    model.fc = nn.Linear(model.fc.in_features, 7)
    model = model.to(device)
    criterion = nn.CrossEntropyLoss()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)

    best_acc = -1.0
    best_state = None
    for epoch in range(5):
        model.train()
        for x, y, _ in train_loader:
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            loss = criterion(model(x), y)
            loss.backward()
            opt.step()
        model.eval()
        correct = total = 0
        with torch.no_grad():
            for x, y, _ in va_loader:
                p = model(x.to(device)).argmax(1).cpu()
                correct += (p == y).sum().item()
                total += len(y)
        acc = correct / max(total, 1)
        print(f"epoch {epoch+1}: val_acc={acc:.4f}")
        if acc > best_acc:
            best_acc = acc
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    model.eval()

    src_sample = stratified_sample(va_df, 15, seed=0)
    tgt_sample = stratified_sample(cartoon, 30, seed=0)

    from pytorch_grad_cam import GradCAM
    from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

    cam = GradCAM(model=model, target_layers=[model.layer4[-1]])

    def run_sample(sample_df, name):
        ds = PACSImageDataset(sample_df, eval_tf)
        loader = DataLoader(ds, batch_size=8, shuffle=False, num_workers=0)
        preds_all, correct_all = [], []
        maps = []
        for x, y, _ in loader:
            x_dev = x.to(device)
            with torch.no_grad():
                logits = model(x_dev)
                preds = logits.argmax(1).cpu()
            grayscale = cam(input_tensor=x, targets=[ClassifierOutputTarget(int(p)) for p in preds])
            maps.append(grayscale.astype(np.float32))
            preds_all.append(preds.numpy())
            correct_all.append((preds == y).numpy())
        preds_all = np.concatenate(preds_all)
        correct_all = np.concatenate(correct_all)
        maps = np.concatenate(maps, axis=0)
        grid = maps.shape[1]
        yy, xx = np.mgrid[0:grid, 0:grid]
        center = np.zeros((grid, grid), dtype=bool)
        c0, c1 = grid // 4, grid - grid // 4
        center[c0:c1, c0:c1] = True
        yy = yy / (grid - 1); xx = xx / (grid - 1)
        rows = []
        for i, m in enumerate(maps):
            s = m.sum()
            p = m / max(s, 1e-12)
            rows.append({
                "domain": name, "label": int(sample_df.iloc[i]["label"]),
                "pred": int(preds_all[i]), "correct": int(correct_all[i]),
                "a_center": float((p * center).sum()),
                "entropy": float(-(p * np.log(p + 1e-12)).sum() / np.log(grid * grid)),
                "com_dist": float(np.sqrt(((p * (yy - 0.5)).sum()) ** 2 + ((p * (xx - 0.5)).sum()) ** 2)),
            })
        return pd.DataFrame(rows), maps, preds_all

    src_df, src_maps, src_pred = run_sample(src_sample, "source")
    tgt_df, tgt_maps, tgt_pred = run_sample(tgt_sample, "target")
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
        "resnet50_source_val_acc": float(best_acc),
        "source": summ(src_df, "source"),
        "target": summ(tgt_df, "target"),
        "target_correct": summ(tgt_df[tgt_df.correct == 1], "target_correct"),
        "target_incorrect": summ(tgt_df[tgt_df.correct == 0], "target_incorrect"),
        "note": "Grad-CAM target = predicted class; center = central 50% of 224x224 map",
    }
    (OUT / "gradcam_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    def load_img(row):
        return Image.open(BytesIO(row["image"]["bytes"])).convert("RGB").resize((224, 224))

    tgt_order = list(tgt_df.sort_values("correct").index)[:4]
    src_order = list(src_df.index[:4])
    fig, axes = plt.subplots(2, 4, figsize=(13, 6.4), dpi=170)
    for j, idx in enumerate(src_order):
        ax = axes[0, j]
        ax.imshow(load_img(src_sample.iloc[idx]))
        ax.imshow(src_maps[idx], cmap="jet", alpha=0.42)
        ax.set_title(f"photo y={src_df.loc[idx,'label']} p={src_df.loc[idx,'pred']}\nA_c={src_df.loc[idx,'a_center']:.2f}", fontsize=8)
        ax.axis("off")
    for j, idx in enumerate(tgt_order):
        ax = axes[1, j]
        ax.imshow(load_img(tgt_sample.iloc[idx]))
        ax.imshow(tgt_maps[idx], cmap="jet", alpha=0.42)
        ax.set_title(f"cartoon y={tgt_df.loc[idx,'label']} p={tgt_df.loc[idx,'pred']}\nA_c={tgt_df.loc[idx,'a_center']:.2f}", fontsize=8)
        ax.axis("off")
    fig.suptitle("ResNet-50 Grad-CAM examples: photo vs cartoon", fontsize=11)
    fig.tight_layout()
    fig.savefig(OUT / "gradcam_examples.png", bbox_inches="tight")
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(8, 3.7), dpi=180)
    for ax, maps, title in [(axes[0], src_maps, "source photo (mean)"), (axes[1], tgt_maps, "target cartoon (mean)")]:
        im = ax.imshow(maps.mean(0), cmap="jet")
        ax.set_title(title); ax.axis("off")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.suptitle("Mean Grad-CAM map (224x224)", fontsize=11)
    fig.tight_layout()
    fig.savefig(OUT / "gradcam_mean_maps.png", bbox_inches="tight")
    plt.close(fig)

    lines = ["# M3 Grad-CAM (ResNet-50, PACS)", "", json.dumps(summary, ensure_ascii=False, indent=2)]
    (OUT / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print("saved:", OUT)


if __name__ == "__main__":
    main()
