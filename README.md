# VisionDrift — 视觉表征漂移诊断与预算约束修复

> 在真实部署漂移下诊断视觉表征失效，并用预算约束的少量标注修复模型。

**状态**：最终整合版（2026-12-21）  
**最终整合报告**：[results/FINAL_REPORT.md](results/FINAL_REPORT.md)  
**完整实验记录**：[results/RESULTS.md](results/RESULTS.md)  
**风险与边界审计**：[results/FINAL_AUDIT.md](results/FINAL_AUDIT.md)  
**关键指标总表**：[results/tables/final_key_metrics.csv](results/tables/final_key_metrics.csv)

> `docs/` 里的选题报告和 PPT 是早期材料，已冻结，不再维护。当前以 `scripts/`、`src/`、`results/` 为准。

## 核心结果

PACS `photo → cartoon`，DINOv2 ViT-B/14 @336，冻结特征，L2，C=1，3 seeds：

| 指标 | 值 |
|---|---:|
| target accuracy | **0.7526 ± 0.0004** |
| target macro-F1 | **0.7504 ± 0.0011** |
| non-person / person target acc | **0.9087 / 0.005** |
| Spearman(PD_c, accuracy drop), oracle | 1.0000 ± 0.0000 |
| Spearman(PD_c, accuracy drop), pseudo | **0.9762 ± 0.0206** |
| drift detection delay / FPR | 0 windows / 0.000 |

最终跨数据集与压力测试结论：

- **M1 漂移检测（最强模块）**：PACS 三目标域、PACS 20 个真实退化条件、Office-Home 9/9、Terra 均 `delay=0/FPR=0`；在同一源域校准阈值 k=7 下，abrupt / gradual / recovery 流式压力测试（2 数据集 × 3 目标域 × 3 seeds × 3 种窗口配置）检测率与恢复率均为 **100%**、源域误报接近 0；ADWIN delta=0.002 在短窗口序列上检测率 0%（负基线）。
- **M4 性能估计**：合成 feature-noise 下 ATC 严重过度自信（MAE 0.36–0.41），kNN MAE 0.0603；真实退化 20 条件：ATC-Entropy 0.0572、同族 pooled 组合 0.0472、严格留一退化族 LOCO 组合 **0.0390**；Office-Home kNN 0.0294；强噪声族 0.081 仍是边界。
- **M5 预算修复**：PACS 7 类 5% 预算恢复到 0.93–0.95，source drop ≤0.3pp；Office-Home 65 类 5% 约 0.84，25% 预算 Entropy **0.902** vs Random 0.880（base ~0.81，oracle ~0.91）。
- **M2 几何诊断**：PACS 7 类 PD_c 排序强（pseudo Spearman 0.976；真实退化 0.786–1.000）；Office-Home 65 类 PD 仅 0.227/0.146、Cosine 0.379/0.267；统一几何专题（795 点）表明几何更适合**风险类标记**（失败检测 AUROC：PACS 0.95–0.99，Office-Home Cosine 0.67–0.74），不适合宣称跨数据集精细类排序。
- **M3 注意力诊断**：ResNet-50 Grad-CAM 有 10.6pp 中心注意力差距，但 ViT-B 主模型仅 2.9pp 且无 source→target 下降；COCO 检测框覆盖率 37.1%；仅作为补充诊断/负结果。
- **TerraIncognita**：location shift 的 label shift + conditional shift 边界；漂移检测成立，geometry 不稳定；oracle target prior 仅 +3.3pp。

## 系统结构

```text
M1 漂移检测  →  M2 表征几何  →  M3 注意力补充诊断
        ↓                 ↓
M4 无标签性能估计  →  M5 预算约束修复  →  M6 Dashboard / 审计
```

| 模块 | 内容 | 核心实现 |
|---|---|---|
| M1 | 窗口 MMD + 源域校准阈值 k=7；ADWIN 对照；流式协议压力测试 | `src/drift/detectors.py`, `scripts/run_drift_protocol.py` |
| M2 | 类原型位移 PD_c、Cosine、Euclid、Fisher、类条件 MMD；风险 AUROC | `src/diagnosis/geometry.py`, `scripts/analyze_geometry_metrics.py` |
| M3 | ResNet-50 / ViT-B Grad-CAM、Attention Rollout、检测框 mask | `scripts/run_gradcam_mvp.py`, `run_gradcam_vitb.py`, `run_gradcam_box_mvp.py` |
| M4 | ATC-MSP/Entropy、温度缩放、kNN、真实退化校准、LOCO 组合 | `scripts/run_estimation_mvp.py`, `run_corruption_benchmark.py`, `run_estimation_v3.py` |
| M5 | 预算内目标标签 Linear Probe；Random / Entropy / Core-set / Slice-aware | `scripts/run_adaptation_v2.py`, `run_office_home_adapt.py` |
| M6 | Streamlit Dashboard、最终表/图、审计脚本 | `src/dashboard/app.py`, `scripts/audit_results.py` |

## 环境

- Python 3.13.9
- PyTorch 2.14.1+cu130
- GPU：NVIDIA GeForce RTX 4060 Laptop，8 GB
- 主要依赖：`timm`、`scikit-learn`、`umap-learn`、`river`、`pyarrow`、`streamlit`、`plotly`、`grad-cam`、`safetensors`

依赖文件：`requirements.txt`。环境自检：

```powershell
cd "D:\视觉大作业"
.venv\Scripts\activate
python scripts\check_env.py
```

## 快速开始

### 1. 复现主实验

```powershell
python scripts\run_pacs_mvp_multiseed.py
```

默认配置：ViT-B/14 本地权重、`img-size=336`、`C=1`、`threshold k=7`、`window=256`、`step=128`。

### 2. 运行核心扩展实验

```powershell
# M1 流式漂移压力测试
python scripts\run_drift_protocol.py

# M4 真实图像退化 + 无同族校准
python scripts\build_corruption_features.py
python scripts\run_corruption_benchmark.py
python scripts\run_estimation_v3.py

# Office-Home 外部验证
python scripts\build_office_home_features.py
python scripts\run_office_home_core.py
python scripts\run_office_home_adapt.py

# 几何专题
python scripts\analyze_geometry_metrics.py

# 最终表/图 + 自检
python scripts\build_final_assets.py
python scripts\audit_results.py
python scripts\check_dashboard_assets.py
```

### 3. 启动 Dashboard

```powershell
streamlit run src\dashboard\app.py
```

访问 `http://localhost:8501`；Dashboard 包含 8 个页签：总览、M1 漂移、M2 几何、M3 注意力、M4 性能估计、M5 预算适配、外部验证 / 真实退化、Terra / 限制。

## 数据与特征

- PACS：`data/pacs/data/train-00000-of-00001.parquet`
- Office-Home：`data/office_home/*.parquet`（15,588 张，4 域 65 类）
- TerraIncognita：`data/terra_incognita/manifest.csv` + `eccv_18_all_images_sm/`
- ViT-B/14 本地权重：`data/vit_b_14/model.safetensors`（下载脚本 `scripts/download_vitb14.py`，使用 `hf-mirror.com`）
- 特征缓存：`data/features/`（不纳入 git）

缓存键包含 `source_target` 与 `feature_norm`，避免切换目标域/归一化时误用旧缓存。

## 目录

```text
configs/       配置（空/预留）
src/
  data/        PACS / Terra 数据读取
  features/    DINOv2 特征提取
  drift/       MMD / ADWIN / threshold
  diagnosis/   表征几何 + UMAP
  estimation/  （扩展实验入口在 scripts/）
  adaptation/  （扩展实验入口在 scripts/）
  dashboard/   Streamlit Dashboard（最终整合版）
data/          数据与特征缓存（gitignore）
results/       指标、图表、最终报告与各实验输出
scripts/       主实验、扩展实验、参数扫描、最终整合与自检
docs/          早期选题报告 / PPT（冻结）
```

## 关键文档

- [results/FINAL_REPORT.md](results/FINAL_REPORT.md)：最终整合报告（主结果、负结果、边界、复现、简历 bullet）
- [results/RESULTS.md](results/RESULTS.md)：完整实验记录
- [results/FINAL_AUDIT.md](results/FINAL_AUDIT.md)：强结果 / 负结果 / 风险审计 / 最终表述
- [results/P0_FINAL_SUMMARY.md](results/P0_FINAL_SUMMARY.md)、[results/P1_OPTIMIZATION_SUMMARY.md](results/P1_OPTIMIZATION_SUMMARY.md)、[results/VALUE_UPGRADE_SUMMARY.md](results/VALUE_UPGRADE_SUMMARY.md)：阶段收尾
- [results/geometry_study/FINDINGS.md](results/geometry_study/FINDINGS.md)：几何专题
- [results/drift_protocol/FINDINGS.md](results/drift_protocol/FINDINGS.md)：M1 流式压力测试
- [results/estimation_v3/FINDINGS.md](results/estimation_v3/FINDINGS.md)：M4 无同族校准
- [results/tables/final_key_metrics.csv](results/tables/final_key_metrics.csv)：最终关键指标总表
- `results/figures/`：22 张最终图表副本

## 不能声称的结论

- pseudo PD 等于 oracle PD；
- PD_c 跨数据集精细排序每个类都有效；
- ATC 在视觉模型上普遍过度自信；
- M3 注意力是因果解释，或 ViT-B 主模型存在明显前景→背景漂移；
- Terra 上 geometry 诊断有效；
- 所有数据集 5% 预算都能修复到 0.93+；
- 主动采样在低预算总是优于 Random。
