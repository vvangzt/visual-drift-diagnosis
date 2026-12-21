# -*- coding: utf-8 -*-
"""Extract DINOv2 ViT-B/14 features for real image corruptions on PACS source_val/cartoon."""
import argparse
import json
import sys
import time
from io import BytesIO
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageEnhance, ImageFilter
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset
from torchvision import transforms

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.data.pacs import load_pacs_parquet  # noqa: E402
from src.features.dinov2 import build_model, extract_features_from_dataset  # noqa: E402

WEIGHTS = ROOT / "data" / "vit_b_14" / "model.safetensors"
MODEL_NAME = "vit_base_patch14_dinov2.lvd142m"
CLEAN_CACHE = ROOT / "data" / "features" / "pacs_vitb14_336_photo_cartoon_l2.parquet"

SEV_PARAMS = {
    "gaussian_noise": {1: 0.05, 3: 0.12, 5: 0.22, 7: 0.35, 9: 0.50},
    "gaussian_blur": {1: 1.0, 3: 2.0, 5: 3.0, 7: 5.0, 9: 8.0},
    "jpeg": {1: 50, 3: 30, 5: 15, 7: 8, 9: 3},
    "contrast": {1: 0.60, 3: 0.40, 5: 0.25, 7: 0.15, 9: 0.08},
}


def corrupt_image(img, corruption, severity, idx, img_size):
    img = img.resize((img_size, img_size), Image.BILINEAR)
    if corruption == "gaussian_noise":
        sigma = SEV_PARAMS[corruption][severity]
        rng = np.random.default_rng(1000003 * idx + 17 * severity + 7)
        arr = np.asarray(img).astype(np.float32) / 255.0
        arr = np.clip(arr + rng.normal(0.0, sigma, arr.shape).astype(np.float32), 0.0, 1.0)
        return Image.fromarray((arr * 255.0).round().astype(np.uint8))
    if corruption == "gaussian_blur":
        radius = SEV_PARAMS[corruption][severity]
        return img.filter(ImageFilter.GaussianBlur(radius=radius))
    if corruption == "jpeg":
        quality = SEV_PARAMS[corruption][severity]
        buf = BytesIO()
        img.save(buf, format="JPEG", quality=quality)
        buf.seek(0)
        return Image.open(buf).convert("RGB")
    if corruption == "contrast":
        factor = SEV_PARAMS[corruption][severity]
        return ImageEnhance.Contrast(img).enhance(factor)
    raise ValueError(f"unknown corruption: {corruption}")


class CorruptedPACSImageDataset(Dataset):
    def __init__(self, df, corruption, severity, img_size=336):
        self.df = df.reset_index(drop=True)
        self.corruption = corruption
        self.severity = severity
        self.img_size = img_size
        self.tf = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ])

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img = Image.open(BytesIO(row["image"]["bytes"])).convert("RGB")
        img = corrupt_image(img, self.corruption, self.severity, idx, self.img_size)
        x = self.tf(img)
        return x, int(row["label"]), idx


def build_aligned_frames():
    df = load_pacs_parquet()
    source_df = df[df["domain"] == "photo"].copy()
    target_df = df[df["domain"] == "cartoon"].copy()
    _, val_df = train_test_split(
        source_df, test_size=0.2, stratify=source_df["label"], random_state=0
    )
    val_df = val_df.copy(); val_df["split"] = "source_val"
    target_df = target_df.copy(); target_df["split"] = "target_test"
    work = pd.concat([val_df[["image", "domain", "label", "split"]],
                      target_df[["image", "domain", "label", "split"]]], ignore_index=True)

    feats = pd.read_parquet(CLEAN_CACHE)
    f_val = feats[(feats.domain == "photo") & (feats.split == "source_val")].reset_index(drop=True)
    f_tgt = feats[feats.domain == "cartoon"].reset_index(drop=True)
    assert len(f_val) == len(val_df) and len(f_tgt) == len(target_df)
    assert (f_val["label"].astype(int).values == val_df["label"].astype(int).values).all()
    assert (f_tgt["label"].astype(int).values == target_df["label"].astype(int).values).all()
    return work


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--img-size", type=int, default=336)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--corruptions", type=str, default="gaussian_noise,gaussian_blur,jpeg,contrast")
    ap.add_argument("--severities", type=str, default="1,3,5")
    ap.add_argument("--out-dir", type=str, default=str(ROOT / "data" / "features" / "corruption_vitb14_336"))
    ap.add_argument("--limit-target", type=int, default=0, help="debug only: limit target rows")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    corruptions = args.corruptions.split(",")
    severities = [int(s) for s in args.severities.split(",")]
    work = build_aligned_frames()
    if args.limit_target > 0:
        sv = work[work.split == "source_val"]
        tg = work[work.split == "target_test"].iloc[:args.limit_target]
        work = pd.concat([sv, tg], ignore_index=True)

    model = build_model(MODEL_NAME, args.img_size, "cuda", str(WEIGHTS))
    meta_path = out_dir / "meta.json"
    if meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        meta["model"] = MODEL_NAME
        meta["img_size"] = args.img_size
    else:
        meta = {"model": MODEL_NAME, "img_size": args.img_size, "conditions": []}
    t_start = time.time()
    for corruption in corruptions:
        for sev in severities:
            out_path = out_dir / f"corr_{corruption}_s{sev}.parquet"
            if out_path.exists() and not args.force:
                print("skip existing:", out_path.name)
                cond = {"corruption": corruption, "severity": sev}
                if cond not in meta["conditions"]:
                    meta["conditions"].append(cond)
                continue
            t0 = time.time()
            parts = []
            for split in ["source_val", "target_test"]:
                sub = work[work.split == split].reset_index(drop=True)
                ds = CorruptedPACSImageDataset(sub, corruption, sev, args.img_size)
                feats, labels, indices = extract_features_from_dataset(
                    ds, model, device="cuda", batch_size=args.batch_size,
                    num_workers=0, verbose=True, normalize=True,
                )
                parts.append(pd.DataFrame({
                    "domain": sub.iloc[indices]["domain"].values,
                    "split": split,
                    "label": labels.astype(int),
                    "corruption": corruption,
                    "severity": sev,
                    "embedding": [np.asarray(x, dtype=np.float32) for x in feats],
                }))
            out_df = pd.concat(parts, ignore_index=True)
            out_df.to_parquet(out_path, index=False)
            cond = {"corruption": corruption, "severity": sev}
            if cond not in meta["conditions"]:
                meta["conditions"].append(cond)
            print(f"{corruption} s{sev}: n={len(out_df)} elapsed={time.time()-t0:.1f}s")
    (out_dir / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"done in {time.time()-t_start:.1f}s; saved: {out_dir}")


if __name__ == "__main__":
    main()
