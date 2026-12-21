# -*- coding: utf-8 -*-
"""Extract DINOv2 ViT-B/14 @336 L2 features for Office-Home."""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.data.pacs import PACSImageDataset  # noqa: E402
from src.features.dinov2 import build_model, build_transform, extract_features_from_dataset  # noqa: E402

DATA_DIR = ROOT / "data" / "office_home"
CACHE_DIR = ROOT / "data" / "features" / "office_home_vitb14_336_l2"
COMBINED = ROOT / "data" / "features" / "office_home_vitb14_336_l2.parquet"
WEIGHTS = ROOT / "data" / "vit_b_14" / "model.safetensors"
MODEL_NAME = "vit_base_patch14_dinov2.lvd142m"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--img-size", type=int, default=336)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    files = sorted(DATA_DIR.glob("*.parquet"))
    if not files:
        raise FileNotFoundError(f"no Office-Home parquet in {DATA_DIR}")
    model = None
    tf = build_transform(args.img_size)
    for path in files:
        part_path = CACHE_DIR / f"part_{path.stem}.parquet"
        if part_path.exists() and not args.force:
            print("skip existing:", part_path.name)
            continue
        t0 = time.time()
        df = pd.read_parquet(path)
        print(f"{path.name}: n={len(df)} columns={df.columns.tolist()} domains={df['domain'].unique().tolist()}")
        if model is None:
            model = build_model(MODEL_NAME, args.img_size, "cuda", str(WEIGHTS))
        ds = PACSImageDataset(df.reset_index(drop=True), tf)
        feats, labels, indices = extract_features_from_dataset(
            ds, model, device="cuda", batch_size=args.batch_size,
            num_workers=0, verbose=True, normalize=True,
        )
        out = df.iloc[indices][["domain", "label"]].reset_index(drop=True)
        out["embedding"] = [np.asarray(x, dtype=np.float32) for x in feats]
        out.to_parquet(part_path, index=False)
        print(f"saved {part_path.name}: n={len(out)} elapsed={time.time()-t0:.1f}s")
    parts = sorted(CACHE_DIR.glob("part_*.parquet"))
    combined = pd.concat([pd.read_parquet(p) for p in parts], ignore_index=True)
    combined.to_parquet(COMBINED, index=False)
    print("combined:", combined.shape, "domains:", combined["domain"].value_counts().to_dict())
    print("saved:", COMBINED)


if __name__ == "__main__":
    main()
