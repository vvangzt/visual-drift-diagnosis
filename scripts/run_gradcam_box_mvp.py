# -*- coding: utf-8 -*-
"""P1: Grad-CAM with detector-based foreground boxes on PACS."""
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
from torchvision.models.detection import fasterrcnn_resnet50_fpn_v2, FasterRCNN_ResNet50_FPN_V2_Weights

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.data.pacs import PACSImageDataset, load_pacs_parquet

OUT = ROOT / "results" / "gradcam_box_mvp"
OUT.mkdir(parents=True, exist_ok=True)


def stratified_sample(df, n_per_class, seed=0):
    parts = []
    for _, g in df.groupby("label"):
        parts.append(g.sample(n=min(n_per_class, len(g)), random_state=seed))
    return pd.concat(parts, ignore_index=True)


def main():
    torch.manual_seed(0)
    df = load_pacs_parquet()
    photo = df[df.domain == "photo"].reset_index(drop=True)
    cartoon = df[df.domain == "cartoon"].reset_index(drop=True)
    tr_df, va_df = train_test_split(photo, test_size=0.2, stratify=photo["label"], random_state=0)
    train_tf = transforms.Compose([
        transforms.Resize((224, 224)), transforms.RandomHorizontalFlip(),
        transforms.ToTensor(), transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
    ])
    eval_tf = transforms.Compose([
        transforms.Resize((224, 224)), transforms.ToTensor(),
        transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
    ])
    device = "cuda"
    train_loader = DataLoader(PACSImageDataset(tr_df, train_tf), batch_size=32, shuffle=True)
    va_loader = DataLoader(PACSImageDataset(va_df, eval_tf), batch_size=32, shuffle=False)
    model = models.resnet50(weights=ResNet50_Weights.DEFAULT)
    model.fc = nn.Linear(model.fc.in_features, 7)
    model = model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
    crit = nn.CrossEntropyLoss()
    best_acc, best_state = -1.0, None
    for epoch in range(5):
        model.train()
        for x, y, _ in train_loader:
            x, y = x.to(device), y.to(device)
            opt.zero_grad(); loss = crit(model(x), y); loss.backward(); opt.step()
        model.eval(); correct = total = 0
        with torch.no_grad():
            for x, y, _ in va_loader:
                p = model(x.to(device)).argmax(1).cpu()
                correct += (p == y).sum().item(); total += len(y)
        acc = correct / max(total, 1)
        print(f"epoch {epoch+1}: val_acc={acc:.4f}")
        if acc > best_acc:
            best_acc = acc
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state); model.eval()

    detector = fasterrcnn_resnet50_fpn_v2(weights=FasterRCNN_ResNet50_FPN_V2_Weights.DEFAULT).eval().to(device)
    from pytorch_grad_cam import GradCAM
    from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
    cam = GradCAM(model=model, target_layers=[model.layer4[-1]])
    src_sample = stratified_sample(va_df, 15, seed=0)
    tgt_sample = stratified_sample(cartoon, 30, seed=0)

    def run_sample(sample_df, name):
        ds = PACSImageDataset(sample_df, eval_tf)
        loader = DataLoader(ds, batch_size=8, shuffle=False)
        maps, preds, correct, boxes_ok = [], [], [], []
        for x, y, _ in loader:
            x_dev = x.to(device)
            with torch.no_grad():
                p = model(x_dev).argmax(1).cpu()
            grayscale = cam(input_tensor=x, targets=[ClassifierOutputTarget(int(v)) for v in p])
            maps.append(grayscale.astype(np.float32))
            preds.append(p.numpy()); correct.append((p == y).numpy())
            with torch.no_grad():
                det = detector(x_dev)
            for d in det:
                keep = d["scores"] > 0.5
                boxes_ok.append(bool(keep.any()))
        maps = np.concatenate(maps, axis=0)
        preds = np.concatenate(preds); correct = np.concatenate(correct); boxes_ok = np.array(boxes_ok)
        grid = maps.shape[1]
        yy, xx = np.mgrid[0:grid, 0:grid]
        center = np.zeros((grid, grid), dtype=bool)
        c0, c1 = grid // 4, grid - grid // 4
        center[c0:c1, c0:c1] = True
        # detector boxes in pixel coords (224x224), map to grid
        # re-run detection to obtain boxes aligned with sample order
        boxes_list = []
        loader2 = DataLoader(ds, batch_size=8, shuffle=False)
        for x, _, _ in loader2:
            with torch.no_grad():
                det = detector(x.to(device))
            for d in det:
                keep = d["scores"] > 0.5
                boxes_list.append(d["boxes"][keep].cpu().numpy())
        rows = []
        for i, m in enumerate(maps):
            p = m / max(m.sum(), 1e-12)
            mask_box = np.zeros((grid, grid), dtype=bool)
            for b in boxes_list[i]:
                x0, y0, x1, y1 = b / 224.0 * grid
                x0, y0 = max(0, int(np.floor(x0))), max(0, int(np.floor(y0)))
                x1, y1 = min(grid, int(np.ceil(x1))), min(grid, int(np.ceil(y1)))
                mask_box[y0:y1, x0:x1] = True
            if not mask_box.any():
                mask_box = center
            rows.append({
                "domain": name, "label": int(sample_df.iloc[i]["label"]),
                "pred": int(preds[i]), "correct": int(correct[i]),
                "a_center": float((p * center).sum()),
                "a_box": float((p * mask_box).sum()),
                "box_present": int(boxes_ok[i]),
                "entropy": float(-(p * np.log(p + 1e-12)).sum() / np.log(grid * grid)),
            })
        return pd.DataFrame(rows), maps, preds

    src_df, src_maps, src_pred = run_sample(src_sample, "source")
    tgt_df, tgt_maps, tgt_pred = run_sample(tgt_sample, "target")
    all_df = pd.concat([src_df, tgt_df], ignore_index=True)
    all_df.to_csv(OUT / "gradcam_box_metrics.csv", index=False)

    def summ(d, name):
        return {
            "name": name, "n": int(len(d)),
            "a_center": float(d["a_center"].mean()),
            "a_box": float(d["a_box"].mean()),
            "entropy": float(d["entropy"].mean()),
            "acc": float(d["correct"].mean()),
            "box_present_rate": float(d["box_present"].mean()),
        }

    summary = {
        "source_val_acc": float(best_acc),
        "source": summ(src_df, "source"),
        "target": summ(tgt_df, "target"),
        "target_correct": summ(tgt_df[tgt_df.correct == 1], "target_correct"),
        "target_incorrect": summ(tgt_df[tgt_df.correct == 0], "target_incorrect"),
        "detector": "FasterRCNN ResNet50 FPN v2, COCO weights, score>0.5",
    }
    (OUT / "gradcam_box_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    lines = ["# M3 Grad-CAM with detector boxes", "", json.dumps(summary, ensure_ascii=False, indent=2)]
    (OUT / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print("saved:", OUT)


if __name__ == "__main__":
    main()
