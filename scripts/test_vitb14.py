import torch
import timm
from safetensors.torch import load_file

path = r"D:\视觉大作业\data\vit_b_14\model.safetensors"
model = timm.create_model("vit_base_patch14_dinov2.lvd142m", pretrained=False, num_classes=0,
                          img_size=518, dynamic_img_size=True)
sd = load_file(path)
missing, unexpected = model.load_state_dict(sd, strict=False)
print("missing:", missing)
print("unexpected:", unexpected)
model = model.cuda().eval()
for bs in [1, 2, 4, 8]:
    x = torch.randn(bs, 3, 336, 336, device="cuda")
    with torch.no_grad():
        y = model(x)
    print("bs", bs, "shape", tuple(y.shape), "mem_GB", round(torch.cuda.memory_allocated() / 1024**3, 2))
    del x, y
    torch.cuda.empty_cache()
