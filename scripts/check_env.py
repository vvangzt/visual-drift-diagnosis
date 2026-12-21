# -*- coding: utf-8 -*-
"""Environment health check for the VisionDrift project."""
import importlib
import importlib.metadata as md
import os
import platform
import shutil
import subprocess
import sys


def line(title):
    print("\n" + "=" * 70)
    print(title)
    print("=" * 70)


def safe_version(pkg):
    try:
        return md.version(pkg)
    except Exception:
        return "NOT INSTALLED"


def try_import(module, attr=None):
    try:
        mod = importlib.import_module(module)
        if attr:
            getattr(mod, attr)
        return True, ""
    except Exception as e:
        return False, f"{type(e).__name__}: {e}"


line("1. Python / OS")
print("executable :", sys.executable)
print("version    :", sys.version.replace("\n", " "))
print("platform   :", platform.platform())
print("cwd        :", os.getcwd())

line("2. GPU / Driver")
try:
    out = subprocess.check_output(["nvidia-smi"], text=True, stderr=subprocess.STDOUT)
    for row in out.splitlines()[:12]:
        print(row)
except Exception as e:
    print("nvidia-smi failed:", e)

line("3. PyTorch / CUDA")
ok, ver = try_import("torch")
print("torch import:", ok, ver)
if ok:
    import torch
    print("torch version   :", torch.__version__)
    print("torch cuda ver  :", torch.version.cuda)
    print("cuda available  :", torch.cuda.is_available())
    print("cudnn available :", torch.backends.cudnn.is_available())
    if torch.cuda.is_available():
        print("device count    :", torch.cuda.device_count())
        for i in range(torch.cuda.device_count()):
            p = torch.cuda.get_device_properties(i)
            print(f"device {i}        : {p.name} | {p.total_memory / (1024**3):.1f} GB | sm_{p.major}{p.minor}")

line("4. Key packages")
packages = [
    ("torchvision", "torchvision"),
    ("timm", "timm"),
    ("numpy", "numpy"),
    ("pandas", "pandas"),
    ("scikit-learn", "sklearn"),
    ("umap-learn", "umap"),
    ("river", "river"),
    ("duckdb", "duckdb"),
    ("pyarrow", "pyarrow"),
    ("streamlit", "streamlit"),
    ("plotly", "plotly"),
    ("matplotlib", "matplotlib"),
    ("Pillow", "PIL"),
    ("opencv-python-headless", "cv2"),
    ("grad-cam", "pytorch_grad_cam"),
    ("wilds", "wilds"),
    ("faiss-cpu", "faiss"),
]
for pkg_name, mod_name in packages:
    ok, detail = try_import(mod_name)
    version = safe_version(pkg_name) if ok else detail
    print(f"{pkg_name:24s} import={str(ok):5s} version={version}")

line("5. PyTorch model sanity")
try:
    import timm
    models = timm.list_models("*dinov2*", pretrained=True)
    print("DINOv2 models:", len(models))
    for m in models[:8]:
        print("  -", m)
except Exception as e:
    print("timm model listing failed:", e)

line("6. pip dependency check")
try:
    out = subprocess.check_output([sys.executable, "-m", "pip", "check"], text=True, stderr=subprocess.STDOUT)
    print(out.strip() if out.strip() else "No broken requirements found.")
except Exception as e:
    print("pip check failed:", e)

line("7. Disk / project layout")
total, used, free = shutil.disk_usage("D:\\")
print(f"D: total {total/1024**3:.1f} GB | used {used/1024**3:.1f} GB | free {free/1024**3:.1f} GB")
root = r"D:\视觉大作业"
for name in [".venv", "docs", "scripts", "configs", "src", "data", "results", "checkpoints", "outputs"]:
    p = os.path.join(root, name)
    print(f"{name:12s} {'exists' if os.path.exists(p) else 'missing'}")
