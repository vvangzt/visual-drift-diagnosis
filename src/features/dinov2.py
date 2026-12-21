# -*- coding: utf-8 -*-
"""Frozen DINOv2 feature extraction with timm."""
import numpy as np
import torch
import torch.nn.functional as F
import timm
from torch.utils.data import DataLoader
from torchvision import transforms

from src.data.pacs import PACSImageDataset


def build_transform(img_size: int = 224) -> transforms.Compose:
    return transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
    ])


def build_model(model_name: str = "vit_small_patch14_dinov2.lvd142m",
                img_size: int = 224, device: str = "cuda", weights_path: str = None):
    if weights_path:
        # Local DINOv2 checkpoints use 518-position embeddings; dynamic_img_size
        # lets us run at 224/336 without re-creating the model.
        model = timm.create_model(
            model_name, pretrained=False, num_classes=0,
            img_size=518, dynamic_img_size=True,
        )
        from safetensors.torch import load_file
        sd = load_file(weights_path)
        missing, unexpected = model.load_state_dict(sd, strict=False)
        print(f"loaded local weights: missing={missing} unexpected={unexpected}")
    else:
        model = timm.create_model(model_name, pretrained=True, num_classes=0, img_size=img_size)
    model.eval().to(device)
    return model


@torch.no_grad()
def extract_features_from_dataset(dataset, model, device: str = "cuda",
                                  batch_size: int = 32, num_workers: int = 0,
                                  verbose: bool = True, normalize: bool = True):
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False,
                        num_workers=num_workers, pin_memory=(device == "cuda"))
    feats, labels, indices = [], [], []
    for i, (x, y, idx) in enumerate(loader, start=1):
        x = x.to(device, non_blocking=True)
        f = model(x)
        f = f.float()
        if normalize:
            f = F.normalize(f, dim=1)
        feats.append(f.cpu().numpy().astype(np.float32))
        labels.append(y.numpy())
        indices.append(idx.numpy())
        if verbose and (i == 1 or i % 20 == 0 or i == len(loader)):
            print(f"  feature batch {i}/{len(loader)}")
    return np.concatenate(feats), np.concatenate(labels), np.concatenate(indices)


@torch.no_grad()
def extract_features(df, model, transform, device: str = "cuda",
                     batch_size: int = 32, num_workers: int = 0, verbose: bool = True,
                     normalize: bool = True):
    dataset = PACSImageDataset(df, transform=transform)
    return extract_features_from_dataset(
        dataset, model, device=device, batch_size=batch_size,
        num_workers=num_workers, verbose=verbose, normalize=normalize,
    )
