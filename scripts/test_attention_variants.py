import sys
from io import BytesIO
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader

sys.path.insert(0, r"D:\视觉大作业")
from src.data.pacs import PACSImageDataset, load_pacs_parquet
from src.features.dinov2 import build_model, build_transform

WEIGHTS = r"D:\视觉大作业\data\vit_b_14\model.safetensors"
df = load_pacs_parquet()
sample = df[df.domain == "cartoon"].head(8)
model = build_model("vit_base_patch14_dinov2.lvd142m", 336, "cuda", weights_path=WEIGHTS)
for b in model.blocks:
    b.attn.fused_attn = False
attns = []
hooks = []
for b in model.blocks:
    hooks.append(b.attn.attn_drop.register_forward_hook(lambda m, i, o: attns.append(o.detach())))
ds = PACSImageDataset(sample, build_transform(336))
x, y, idx = next(iter(DataLoader(ds, batch_size=8, shuffle=False)))
x = x.cuda()
attns.clear()
with torch.no_grad():
    f = model(x)
    maps = {}
    # last layer CLS attention
    last = attns[-1].mean(1)[:, 0, 1:]
    maps["last"] = last
    # rollout with discard
    for discard in [0.0, 0.5, 0.8]:
        n = attns[0].shape[-1]
        eye = torch.eye(n, device=x.device).unsqueeze(0).expand(len(x), -1, -1)
        R = eye
        for a in attns:
            A = a.mean(1)
            if discard > 0:
                flat = A.view(len(x), -1)
                k = max(1, int(flat.shape[1] * discard))
                th = flat.kthvalue(k, dim=1).values
                flat = flat.masked_fill(flat < th.unsqueeze(1), 0)
                A = flat.view_as(A)
            A = A + eye
            A = A / A.sum(-1, keepdim=True)
            R = A @ R
        maps[f"rollout_{discard}"] = R[:, 0, 1:]
grid = 336 // 14
center = torch.zeros(grid, grid, dtype=torch.bool, device=x.device)
center[grid//4:grid-grid//4, grid//4:grid-grid//4] = True
for name, v in maps.items():
    m = v.view(len(x), grid, grid)
    s = m.sum(dim=(1,2))
    p = m / s[:, None, None]
    ac = (p * center).sum(dim=(1,2))
    ent = -(p * torch.log(p + 1e-12)).sum(dim=(1,2)) / np.log(grid * grid)
    print(name, "A_center", round(float(ac.mean()), 3), "entropy", round(float(ent.mean()), 3))
for h in hooks:
    h.remove()
