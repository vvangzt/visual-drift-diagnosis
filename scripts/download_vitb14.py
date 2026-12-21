import os
import traceback

os.environ["HF_HUB_DOWNLOAD_TIMEOUT"] = "180"
os.environ["HF_HUB_ETAG_TIMEOUT"] = "60"
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

from huggingface_hub import hf_hub_download

try:
    p = hf_hub_download(repo_id="timm/vit_base_patch14_dinov2.lvd142m", filename="model.safetensors")
    print("downloaded:", p)
except Exception as e:
    print("FAILED:", type(e).__name__, e)
    traceback.print_exc()
