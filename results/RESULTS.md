# Experiment Results

每个实验必须记录：数据集、source→target、backbone、分辨率、seed、命令、关键指标。
主表数字必须能从 `results/` 与脚本追溯到 config。

## Environment

- Python: 3.13.9
- PyTorch: 2.14.1+cu130
- CUDA: available, 13.0
- GPU: NVIDIA GeForce RTX 4060 Laptop GPU, 8 GB
- PACS: `data/pacs/data/train-00000-of-00001.parquet`
- TerraIncognita: `data/terra_incognita/manifest.csv` + `eccv_18_all_images_sm/`

## Chosen PACS MVP configuration

- Source → Target: **photo → cartoon**
- Backbone: **DINOv2 ViT-B/14** (`vit_base_patch14_dinov2.lvd142m`) @ **336**, frozen, L2-normalized
- Local weights: `data/vit_b_14/model.safetensors`（HF 镜像下载）
- Source split: 1,336 train / 334 val (80/20 stratified)
- Target: 2,344, labels used for evaluation only
- Linear probe: **C=1**, `class_weight=balanced`, StandardScaler
- Drift: **threshold**, window=256, step=128, **k=7**
- Seeds: 0/1/2

运行命令：

```powershell
cd "D:\视觉大作业"
.venv\Scripts\activate
python scripts\run_pacs_mvp_multiseed.py
```

## Main result (ViT-B/14, C=1, 3 seeds)

| Metric | Mean ± std |
|---|---:|
| source_val accuracy | 0.9970 ± 0.0000 |
| target accuracy | **0.7526 ± 0.0004** |
| target macro-F1 | **0.7504 ± 0.0011** |
| mean PD_c oracle | 0.9841 ± 0.0027 |
| mean PD_c pseudo | 0.9692 ± 0.0024 |
| Spearman(PD_c, accuracy drop), oracle | **1.0000 ± 0.0000** |
| Spearman(PD_c, accuracy drop), pseudo | **0.9762 ± 0.0206** |
| drift detection delay | **0.0 ± 0.0 windows** |
| drift FPR | **0.000 ± 0.000** |

`seed=0` 主结果（`results/pacs_mvp/`）：

| Metric | Value |
|---|---:|
| source_val accuracy | 0.9970 |
| target accuracy | 0.7526 |
| target macro-F1 | 0.7515 |
| mean PD_c oracle | 0.9814 |
| mean PD_c pseudo | 0.9668 |
| Spearman(oracle / pseudo) | 1.000 / 1.000 |
| drift threshold | 0.003504 |
| drift delay / FPR | 0 / 0.000 |

输出：

- `results/pacs_mvp_multiseed/per_seed.csv`
- `results/pacs_mvp_multiseed/per_class_by_seed.csv`
- `results/pacs_mvp_multiseed/per_class_mean.csv`
- `results/pacs_mvp_multiseed/seed_stability.png`
- `results/pacs_mvp_multiseed/summary.md`
- `results/pacs_mvp/metrics.json`
- `results/pacs_mvp/per_class.csv`
- `results/pacs_mvp/drift_windows.csv`
- `results/pacs_mvp/pd_c_oracle.png`
- `results/pacs_mvp/umap.png`

## Per-class geometry / accuracy (ViT-B/14, C=1, mean over 3 seeds)

| Class | PD_c oracle | PD_c pseudo | class MMD | source acc | target acc | acc drop |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 0.773 | 0.728 | 0.198 | 1.000 | 0.995 | 0.005 |
| 1 | 1.229 | 1.226 | 0.249 | 1.000 | 0.905 | 0.095 |
| 2 | 1.260 | 1.227 | 0.252 | 1.000 | 0.736 | 0.264 |
| 3 | 0.553 | 0.555 | 0.067 | 1.000 | 1.000 | 0.000 |
| 4 | 0.799 | 0.806 | 0.173 | 0.992 | 0.952 | 0.040 |
| 5 | 0.869 | 0.856 | 0.190 | 0.988 | 0.914 | 0.074 |
| 6 | 1.404 | 1.387 | 0.339 | 1.000 | 0.005 | 0.995 |

观察：

- person（class 6）仍然几乎完全失效；PD_c 最高（1.404），target acc 只有 0.005。
- guitar（class 3）保持 100%，PD_c 最低（0.553）。
- ViT-B 让七个类的排序与 accuracy drop 完全一致（oracle Spearman=1.0），但 person 仍是最明确的失败切片。

## Backbone comparison (336, 3 seeds)

| Backbone | Target acc | Macro-F1 | Pseudo Spearman | \|pseudo PD - oracle PD\| |
|---|---:|---:|---:|---:|
| ViT-S/14（C=10） | 0.7297 ± 0.0030 | 0.7087 ± 0.0026 | 0.9167 ± 0.0412 | 0.0044 |
| **ViT-B/14（C=1）** | **0.7526 ± 0.0004** | **0.7504 ± 0.0011** | **0.9762 ± 0.0206** | 0.0149 |

结论：ViT-B/14 在 PACS cartoon 上全面优于 ViT-S/14，且 8GB 显存可运行（batch 16）。主结果已切到 ViT-B/14。

- `results/backbone_comparison/backbone_comparison.png`
- `results/backbone_comparison/backbone_summary.csv`
- `results/backbone_comparison/summary.md`

## Parameter comparisons

### Resolution / C (ViT-S/14)

| Setting | Target acc | Macro-F1 | Pseudo Spearman | \|pseudo PD - oracle PD\| |
|---|---:|---:|---:|---:|
| 224 / C0.1 | 0.7274 ± 0.0097 | 0.7058 ± 0.0091 | 0.8810 ± 0.0206 | 0.0181 |
| 336 / C0.1 | 0.7197 ± 0.0007 | 0.7140 ± 0.0016 | 0.9405 ± 0.0206 | 0.0150 |
| 336 / C10 | 0.7297 ± 0.0030 | 0.7087 ± 0.0026 | 0.9167 ± 0.0412 | 0.0044 |

### L2 vs raw (ViT-S, 336, C=10)

| Norm | Target acc | Macro-F1 | Pseudo Spearman | \|pseudo PD - oracle PD\| |
|---|---:|---:|---:|---:|
| **L2** | 0.7297 ± 0.0030 | 0.7087 ± 0.0026 | **0.9167 ± 0.0412** | 0.0044 |
| raw | 0.7304 ± 0.0026 | 0.7089 ± 0.0038 | 0.9048 ± 0.0206 | **0.0020** |

结论：差异很小，保留 L2 作为主设定。

### Target domains (ViT-B/14, 336, C=1)

| Target | Target acc | Macro-F1 | Pseudo Spearman | Drift delay / FPR | \|pseudo PD - oracle PD\| |
|---|---:|---:|---:|---:|---:|
| cartoon | 0.7526 ± 0.0004 | 0.7504 ± 0.0011 | **0.9762 ± 0.0206** | 0 / 0 | **0.0149** |
| **art_painting** | 0.7630 ± 0.0033 | **0.7856 ± 0.0018** | 0.9524 ± 0.0206 | 0 / 0 | 0.0259 |
| sketch | **0.7907 ± 0.0021** | 0.7048 ± 0.0042 | 0.6571 ± 0.0990 | 0 / 0 | 0.0746 |

结论：

- 漂移检测泛化到三个目标域；
- art_painting 的 macro-F1 最高，cartoon 的 pseudo geometry 排序最好；
- sketch 的 target accuracy 最高，但 macro-F1 最低、pseudo Spearman 最弱（0.657），仍然是 pseudo-label geometry 的困难场景；
- 与 ViT-S 相比，ViT-B 把 sketch 的 pseudo Spearman 从 0.314 提升到 0.657，但仍需单独报告限制。

- `results/target_domain_comparison/target_domain_comparison.png`
- `results/target_domain_comparison/target_summary.csv`
- `results/target_domain_comparison/summary.md`

## M3 Attention diagnosis (PACS, ViT-B/14 and ResNet-50)

### ResNet-50 Grad-CAM (main M3 result)

训练：photo train 1336 张；source val acc 0.9910；target cartoon acc 0.324。

| Group | n | A_center | Entropy | COM dist | Acc |
|---|---:|---:|---:|---:|---:|
| source photo | 105 | 0.628 | 0.935 | 0.085 | 0.990 |
| target cartoon | 210 | 0.526 | 0.947 | 0.081 | 0.324 |
| target correct | 68 | 0.598 | 0.933 | 0.086 | 1.000 |
| target incorrect | 142 | **0.492** | **0.954** | 0.078 | 0.000 |

结论：

- 目标域中心注意力占比从 0.628 降到 0.526，错误样本只有 0.492；
- 正确样本 A_center=0.598，错误样本 A_center=0.492，差约 10.6pp；
- 错误样本的注意力熵更高（0.954 vs 0.933），说明注意力更弥散；
- 可视化中，源域 Grad-CAM 集中在动物主体，目标域错误样本的 CAM 落到背景/logo 等区域；
- 这支持 RQ2：**目标域分类错误与中心/前景注意力下降相关**。

注意：ResNet-50 target acc 只有 0.324，是弱 baseline；Grad-CAM 目标是预测类别，不是真实类别。

- `results/gradcam_mvp/gradcam_examples.png`
- `results/gradcam_mvp/gradcam_mean_maps.png`
- `results/gradcam_mvp/gradcam_metrics.csv`
- `results/gradcam_mvp/gradcam_summary.json`
- `results/gradcam_mvp/summary.md`

### DINOv2 Attention Rollout (supplementary, diffuse)

源域 photo vs 目标域 cartoon（discard ratio 0.8，中心 50% patch 区域为前景 proxy）：

| Group | n | A_center | Entropy | COM dist |
|---|---:|---:|---:|---:|
| source photo | 105 | 0.307 | 0.920 | 0.070 |
| target cartoon | 210 | 0.370 | 0.907 | 0.053 |
| target correct | 166 | 0.364 | 0.907 | 0.055 |
| target incorrect | 44 | 0.391 | 0.905 | 0.047 |

结论：DINOv2 attention rollout 即使加 discard 仍较弥散，且没有显示“前景→背景”的漂移；它更适合作为 supplementary，不作为 M3 主证据。M3 主结果采用 ResNet-50 Grad-CAM。

- `results/attention_mvp/attention_summary.json`
- `results/attention_mvp/attention_metrics.csv`
- `results/attention_mvp/attention_examples.png`
- `results/attention_mvp/attention_mean_maps.png`
- `results/attention_mvp/summary.md`

## M4 Label-free performance estimation (PACS, ViT-B/14)

Source val acc 0.9970；temperature scaling T=1.122。评估点为 3 个目标域 × 4 个 feature-noise severity（0/0.1/0.2/0.3），共 12 点。

| Method | MAE | RMSE |
|---|---:|---:|
| ATC-MSP | 0.4107 | 0.4608 |
| ATC-Entropy | 0.3583 | 0.4084 |
| Temperature-scaled ATC | 0.4136 | 0.4629 |
| **kNN feature distance** | **0.0603** | **0.0837** |
| Hybrid (ATC + kNN) | 0.0877 | 0.0918 |

关键现象：

- ATC-MSP / ATC-Entropy / Temp-ATC 在严重 OOD 下严重高估，且随 feature noise 加重，估计值反而上升（例如 cartoon true acc 从 0.753 降到 0.183，ATC-MSP 从 0.873 升到 0.815）；
- 温度缩放只在干净源域验证集上拟合（T=1.12），无法纠正 OOD 过度自信；
- kNN 特征距离能跟随真实 accuracy 下降，MAE 最低（0.0603）；
- 混合估计器没有超过 kNN（0.0877），说明在源域校准的条件下线性组合不一定更优；
- 这验证了 RQ3：**ATC 在视觉深度模型上会过度自信，必须配合特征距离/校准信号，并报告失败边界。**

- `results/estimation_mvp/estimation_curves.png`
- `results/estimation_mvp/mae_comparison.png`
- `results/estimation_mvp/estimation_table.csv`
- `results/estimation_mvp/mae_rmse.csv`
- `results/estimation_mvp/summary.md`
- `results/estimation_mvp/summary.json`

## M5 Budget-constrained adaptation (PACS cartoon, ViT-B/14)

Source train + selected target pool samples → Linear Probe；在 held-out target split 上评估；3 seeds；budget 为 target unlabeled pool 的 1%/5%/10%。

Base target acc 约 0.753–0.759；oracle target acc（用全部 target pool 标签）约 0.976–0.983；base source acc 0.997。

| Method | Budget | Target acc | Normalized recovery | Source drop |
|---|---:|---:|---:|---:|
| Random | 1% | **0.8706** | **0.5132** | 0.000 |
| Entropy | 1% | 0.7247 | -0.1343 | 0.000 |
| Core-set | 1% | 0.8339 | 0.3489 | 0.000 |
| Slice-aware | 1% | 0.8328 | 0.3455 | 0.001 |
| Random | 5% | **0.9488** | **0.8628** | 0.002 |
| Entropy | 5% | 0.8951 | 0.6262 | 0.003 |
| Core-set | 5% | 0.9261 | 0.7624 | 0.002 |
| Slice-aware | 5% | 0.9272 | 0.7665 | 0.003 |
| Random | 10% | 0.9608 | 0.9161 | 0.003 |
| Entropy | 10% | 0.9437 | 0.8398 | 0.003 |
| Core-set | 10% | 0.9539 | 0.8859 | 0.003 |
| **Slice-aware** | 10% | **0.9639** | **0.9302** | 0.003 |

结论：

- 5% 预算下目标域 accuracy 从 0.75 提升到 0.93–0.95，Linear Probe 非常有效；
- 源域保持很好：source drop 全部 ≤0.3pp，没有灾难性遗忘；
- **Random 是强基线**：1%/5% 预算下甚至略优于 Core-set 和 Slice-aware；
- Slice-aware 在 10% 时最好（0.9639，recovery 0.930），但优势不大；
- Entropy 在 1% 预算下会选择过难/噪声样本，导致负恢复（0.7247 < base 0.75）；
- 因此 M5 的诚实结论是：**Linear Probe + 少量标注非常有效，但 slice-aware 采样在极低预算下并不稳定优于 random；需要更强的切片/多样性设计或更大预算才能体现优势。**

- `results/adaptation_mvp/adaptation_curves.png`
- `results/adaptation_mvp/results_by_budget.csv`
- `results/adaptation_mvp/summary_by_budget.csv`
- `results/adaptation_mvp/summary.md`
- `results/adaptation_mvp/summary.json`

## M6 Dashboard (Streamlit)

- 入口：`src/dashboard/app.py`
- 运行：`streamlit run src/dashboard/app.py`
- 页面：总览 / M1-M2 漂移与几何 / M3 注意力 / M4 性能估计 / M5 预算适配 / Terra 限制
- 启动检查：`http://localhost:8501/_stcore/health` 返回 `ok`
- 读取：PACS 主结果、Grad-CAM、M4 估计曲线、M5 预算曲线、Terra 对比图

### M5 v2: stronger acquisition strategies

新增 `class_random`、`class_entropy`、`cluster_entropy`、`slice_aware_v2`（熵 + 多样性 + 切片覆盖 + 类别覆盖）。

| Method | 1% acc | 5% acc | 10% acc | 10% recovery |
|---|---:|---:|---:|---:|
| Random | **0.8706** | **0.9488** | 0.9608 | 0.9161 |
| Entropy | 0.7247 | 0.8951 | 0.9437 | 0.8398 |
| Core-set | 0.8339 | 0.9261 | 0.9539 | 0.8859 |
| Slice-aware (v1) | 0.8328 | 0.9272 | **0.9639** | **0.9302** |
| Class-random | 0.8595 | 0.9326 | 0.9582 | 0.9051 |
| Class-entropy | 0.7190 | 0.9002 | 0.9423 | 0.8338 |
| Cluster-entropy | 0.7204 | 0.8308 | 0.9608 | 0.9159 |
| Slice-aware v2 | 0.8291 | 0.9070 | 0.9556 | 0.8932 |

结论：

- 1%/5% 预算下 **Random 仍然最强**；class-balanced 和 slice-aware v2 都没有超过它；
- Entropy / class-entropy / cluster-entropy 在 1% 预算下会过采样难/噪声样本，出现负恢复；
- Slice-aware v1 在 10% 预算最好（0.9639，recovery 0.930），但优势小；
- 低预算 active learning 很难稳定超过 random；这是 M5 的诚实结论，建议保留 random 作为强基线并在报告中说明。

- `results/adaptation_v2/adaptation_v2_curves.png`
- `results/adaptation_v2/results_by_budget.csv`
- `results/adaptation_v2/summary_by_budget.csv`
- `results/adaptation_v2/summary.md`

## P1 optimization explorations (feasibility / effectiveness)

P1 目标是验证 M3/M4/M5 的可优化空间；三项探索均未改变 P0 主结论。汇总见 `results/P1_OPTIMIZATION_SUMMARY.md`。

### P1-1 M3: detector boxes instead of center mask (feasibility limited)

脚本：`scripts/run_gradcam_box_mvp.py`；输出：`results/gradcam_box_mvp/`。  
检测器：Faster R-CNN ResNet-50 FPN v2（COCO 权重，score > 0.5）；分类器仍为 ResNet-50 Grad-CAM，source val acc 0.9940。

| Group | n | A_center | A_box | Entropy | Box 覆盖率 |
|---|---:|---:|---:|---:|---:|
| source photo | 105 | 0.617 | 0.325 | 0.934 | 0.638 |
| target cartoon | 210 | 0.510 | 0.380 | 0.947 | 0.371 |
| target correct | 56 | 0.593 | 0.388 | 0.930 | 0.429 |
| target incorrect | 154 | 0.480 | 0.377 | 0.953 | 0.351 |

结论：

- COCO 检测器在 cartoon 上覆盖率仅 37.1%（source 63.8%），多数样本没有有效框；
- A_box 在 target correct/incorrect 间仅差 1.1pp（0.388 vs 0.377），远弱于 A_center 的 11.3pp（0.593 vs 0.480）；
- 检测框不是更好的 object mask；除非换 GroundingDINO/SAM 等 open-vocab 分割，否则保留 center proxy 并明确 limitation；
- 输出：`results/gradcam_box_mvp/gradcam_box_metrics.csv`、`results/gradcam_box_mvp/summary.md`。

### P1-2 M4: noisy-source temperature scaling (partial mitigation)

脚本：`scripts/run_estimation_v2.py`；输出：`results/estimation_v2/`。  
在 source val 上叠加 Gaussian feature noise（σ=0/0.1/0.2/0.3/0.5/0.8，3 seeds）拟合温度。

| Method | MAE | RMSE |
|---|---:|---:|
| clean temperature ATC | 0.4107 | 0.4608 |
| **noisy-source temperature ATC** | **0.3635** | **0.4126** |
| kNN feature distance（原最优） | **0.0603** | **0.0837** |

- T_clean=1.122 → T_noisy=3.232；MAE 仅下降 0.047，仍远差于 kNN 0.0603 和 hybrid 0.0877；
- 仍严重高估：cartoon severity=0.2 时 true acc 0.198 → 估计 0.734；art 0.222→0.713；sketch 0.221→0.733；
- 结论：noisy-source 温度校准只是有限缓解，不能解决 OOD 过度自信；保留为负结果对照，不作主方法。

### P1-3 M5: HDBSCAN slice-aware sampling (negative)

脚本：`scripts/run_adaptation_v3.py`；输出：`results/adaptation_v3/`。  
聚类诊断：PCA-32 + HDBSCAN 在三个 seed 均塌缩为 2 个簇（noise ≤0.7%）；UMAP-8 + HDBSCAN 可得到 5–6 个簇（noise 0）。

| Method | 1% acc | 5% acc | 10% acc |
|---|---:|---:|---:|
| Random | **0.8706** | **0.9488** | 0.9608 |
| Slice-aware v1 (KMeans) | 0.8328 | 0.9272 | **0.9639** |
| HDBSCAN-PCA32 slice | 0.8208 | 0.9155 | 0.9497 |
| HDBSCAN-UMAP8 slice | 0.8470 | 0.9127 | 0.9474 |

结论：

- HDBSCAN slice 在所有预算下均低于 random，也低于 KMeans slice-aware；
- 低预算下 random 仍是最强基线；HDBSCAN 聚类可行但采样无效，建议停止该方向；
- 输出：`results/adaptation_v3/adaptation_v3_curves.png`、`results/adaptation_v3/summary.md`、`results/adaptation_v3/hdbscan_clusters.csv`。

### P1-4 M3: ViT-B/14 + Linear Probe Grad-CAM (main-model check, weak effect)

脚本：`scripts/run_gradcam_vitb.py`；输出：`results/gradcam_vitb/`。  
主模型 DINOv2 ViT-B/14 @336 + frozen-feature Linear Probe（C=1）；source val acc 0.9970；wrapper 与缓存特征预测一致率 1.000。

| Group | n | A_center | Entropy | COM dist | Acc |
|---|---:|---:|---:|---:|---:|
| source photo | 105 | 0.375 | 0.932 | 0.087 | 1.000 |
| target cartoon | 210 | 0.409 | 0.912 | 0.087 | 0.790 |
| target correct | 166 | 0.415 | 0.912 | 0.090 | 1.000 |
| target incorrect | 44 | 0.386 | 0.914 | 0.077 | 0.000 |
| target correct（非 person） | 166 | 0.415 | 0.912 | 0.090 | 1.000 |
| target incorrect（非 person） | 14 | 0.356 | 0.917 | 0.074 | 0.000 |

结论：

- ViT-B 上 source→target A_center 没有下降（0.375→0.409）；
- target correct vs incorrect 仅差 2.9pp（0.415→0.386）；剔除 person 类后差 5.9pp（0.415→0.356）；
- 对比 ResNet-50 的 10.6pp，主模型上的注意力差异弱得多；
- M3 强结果只属于 ResNet-50 baseline；报告中应作为诊断补充/limitation，不能声称 ViT-B 主模型也存在明显前景→背景漂移。

## Real image-corruption benchmark (PACS photo → cartoon, ViT-B/14)

脚本：`scripts/build_corruption_features.py`、`scripts/run_corruption_benchmark.py`；完整汇总见 `results/VALUE_UPGRADE_SUMMARY.md`。  
20 个条件：contrast / gaussian_blur / gaussian_noise / jpeg 各 s1/3/5/7/9；每个条件 source_val 334 + target 2,344。probe 使用缓存 split（source val acc=0.9970）；clean target acc=0.7500（主协议 re-split 为 0.7526）。

### M1 / M2

- M1：**20/20** 条件 `delay=0`、`FPR=0`；target MMD 均值 0.16–0.20，阈值约 0.004；但 MMD 对 corruption severity 不敏感；
- M2：pseudo Spearman 0.786–1.000（均值 0.957）；person PD_c 1.35–1.41、target acc 0–0.09；在 PACS 7 类上几何排序对真实退化稳健（但见 Office-Home 的外部边界）。

### M4（20 个真实退化点）

| Method | MAE | RMSE | Bias |
|---|---:|---:|---:|
| **avg(ATC-Entropy, kNN-corr-pooled)** | **0.0472** | **0.0527** | +0.0469 |
| ATC-Entropy | 0.0572 | 0.0627 | +0.0286 |
| avg(ATC-MSP, kNN-corr-pooled) | 0.0647 | 0.0694 | +0.0647 |
| kNN-corr-pooled | 0.0652 | 0.0785 | +0.0652 |
| Temp-ATC-LOCO | 0.0654 | 0.0706 | +0.0569 |
| Temp-ATC (clean T) | 0.0672 | 0.0725 | +0.0567 |
| ATC-MSP | 0.0705 | 0.0767 | +0.0641 |
| kNN-corr-LOCO | 0.0871 | 0.1337 | +0.0871 |
| Hybrid-synth | 0.1414 | 0.1415 | -0.1414 |
| kNN-synth（原设定） | 0.1639 | 0.1642 | -0.1639 |

Clean target（true=0.750）：ATC-MSP 0.824、ATC-Entropy 0.799、Temp-ATC 0.821、kNN-synth 0.584、**kNN-corr-pooled 0.788**、avg(ATC-Entropy, kNN-corr-pooled) 0.793。  
强退化：blur9 true 0.541（ATC-MSP 0.669、kNN-corr-pooled 0.680）；noise9 true 0.383（ATC-MSP 0.325、ATC-Entropy 0.232、kNN-corr-pooled 0.565）；contrast 直到 s9 仍约 0.753。

结论：

- DINOv2 对 mild/moderate corruption 很稳健（多数 acc 0.70–0.76）；强噪声/模糊才明显掉点；contrast 几乎没有影响；
- 原 ATC 过度自信主要出现在合成 feature-noise 压力测试（MAE 0.36–0.41）；真实图像退化下 ATC-Entropy 表现好（MAE 0.057），强噪声下会低估；
- kNN-synth 系统性低估（bias -0.164）；用源域真实退化校准后，pooled kNN 将 clean target 从 0.584 修到 0.788（true 0.750）；
- 简单平均 avg(ATC-Entropy, kNN-corr-pooled) 在 20 个退化点上 MAE 0.0472，优于任一单方法；
- 但 pooled 使用与目标同族的退化校准；LOCO 排除目标退化族后 MAE 退化到 0.087，说明未见过的退化族仍是边界。

输出：`results/corruption_benchmark/`（summary.md/json、m4_estimation_by_condition.csv、m4_clean_estimation.csv、m4_mae_rmse.csv、m1_drift_by_condition.csv、m2_geometry_by_condition.csv、图）。

## Office-Home external validation (ViT-B/14)

脚本：`scripts/build_office_home_features.py`、`scripts/run_office_home_core.py`、`scripts/run_office_home_adapt.py`；完整汇总见 `results/VALUE_UPGRADE_SUMMARY.md`。  
数据：15,588 张、4 域（Real World/Product/Clipart/Art）、65 类；每域每类 ≥15 张。Source Real World → Art / Clipart / Product；3 seeds；C=1；L2；source_val acc=0.9266（3 seeds mean）；label-shift TV 0.144–0.180。

### M1 / M2 / 分类

| Target | n | Target acc | Macro-F1 | Drift delay/FPR | Oracle Spearman | Pseudo Spearman | mean PD oracle |
|---|---:|---:|---:|---:|---:|---:|---:|
| Art | 2,427 | 0.8195 ± 0.0041 | 0.7959 | 0 / 0 | 0.291 | 0.230 | 0.473 |
| Clipart | 4,365 | 0.7246 ± 0.0072 | 0.7369 | 0 / 0 | 0.153 | -0.013 | 0.717 |
| Product | 4,439 | 0.8952 ± 0.0010 | 0.8970 | 0 / 0 | 0.237 | 0.222 | 0.511 |

结论：

- **M1 强外推**：9/9 次运行全部 delay=0、FPR=0；
- **M2 类内排序不泛化**：65 类上 oracle Spearman 仅 0.15–0.29、pseudo 更低，远低于 PACS 7 类的 0.976；
- 域级别 mean PD 与 target acc 方向一致（Clipart PD 最高/acc 最低，Product PD 最低/acc 最高），说明 PD_c 捕捉了粗粒度域偏移量，但不能稳定排序 65 类中的具体失效类；
- PACS 高 Spearman 很大程度由 person 极端塌缩类驱动；M2 不能写成“跨数据集类排序通用有效”。

补充几何诊断（`scripts/analyze_office_home_geometry.py`、`results/office_home/geometry_diagnostics.csv`）：

- 零 drop 类比例：Art 17.4%、Clipart 12.8%、Product 49.7%；target 满分比例 2.6% / 3.6% / 25.6%；
- 原型余弦距离在 Office-Home 上优于 PD_c：all-class oracle 0.368/0.493/0.277 vs PD 0.291/0.152/0.236；pseudo 0.291/0.271/0.240 vs 0.230/-0.013/0.222；
- 去掉零 drop 类后余弦 oracle 0.454/0.584/0.569、pseudo 0.345/0.403/0.554，仍只是中等相关；
- 相反在 PACS 三目标域上 PD_c oracle 0.952–1.000，Cosine 仅 0.345–0.464（`results/geometry_metric_comparison/`）；
- 结论：没有单一几何指标在所有数据集上最优；M2 应定位为 PACS 7 类的塌缩类诊断，Office-Home 65 类只有粗粒度域级信号与中等且不稳定的类级排序。

### M4（clean + feature-noise severity × 3 seeds × 3 targets = 36 点）

| Method | MAE | RMSE | Bias |
|---|---:|---:|---:|
| **kNN** | **0.0294** | **0.0495** | +0.0207 |
| Hybrid | 0.0340 | 0.0605 | +0.0248 |
| ATC-MSP | 0.1121 | 0.1701 | -0.0903 |
| Temp-ATC | 0.1203 | 0.1816 | -0.1053 |
| ATC-Entropy | 0.1397 | 0.2034 | -0.1344 |

kNN 在 Office-Home 上明显优于 ATC 系列；Clipart 上仍高估（约 0.88 vs true 0.725），Art/Product 接近。

### M5 预算修复（3 targets × 3 seeds；budget 为 target pool 比例）

| Method | 1% | 5% | 10% | 25% |
|---|---:|---:|---:|---:|
| Random | 0.8224 | 0.8381 | 0.8558 | 0.8798 |
| Entropy | 0.8236 | 0.8501 | 0.8702 | **0.9020** |
| Core-set | 0.8204 | 0.8368 | 0.8533 | 0.8890 |

Base target acc 约 0.81；oracle 约 0.91；source drop ≤0.2pp。25% 预算下 Entropy recovery 0.923 vs random 0.672 vs core-set 0.774。  
结论：**低预算修复难度随类别数上升**：PACS 7 类 5% 达 0.93–0.95；Office-Home 65 类 5% 仅约 0.84，需要 25% 才接近 oracle；大预算下 entropy 明显优于 random。

输出：`results/office_home/`、`results/office_home_adapt/`。

## Geometry diagnostic study (unified metric comparison)

脚本：`scripts/analyze_geometry_metrics.py`；完整发现见 `results/geometry_study/FINDINGS.md`。  
795 个 class-condition 点：PACS clean 63 + PACS corruption 147 + Office-Home 585；比较 PD_c / Cosine / Euclid / Fisher / MMD。

### All-class mean Spearman (oracle / pseudo)

| Dataset | PD_c | Cosine | Euclid | Fisher | MMD |
|---|---:|---:|---:|---:|---:|
| PACS clean | **0.913 / 0.862** | 0.444 / 0.093 | 0.837 / 0.826 | 0.897 / 0.858 | 0.893 / **0.887** |
| PACS corruption | **0.980 / 0.955** | 0.383 / 0.085 | 0.891 / 0.907 | 0.942 / 0.934 | 0.891 / 0.936 |
| Office-Home | 0.227 / 0.146 | **0.379 / 0.267** | 0.314 / 0.232 | 0.174 / 0.120 | 0.280 / 0.226 |

### 机制与 AUROC

- PD 与 Cosine 的差异来自源域类内散度归一化：`rho(log(PD/Cos), log(source_intra))` 在三组数据分别为 -0.664 / -0.682 / -0.774；PACS 上 `rho(source_intra, acc_drop)` 为 -0.533 / -0.584（类内越紧越脆弱，PD 归一化有帮助），Office-Home 上为 0.069（无关系，归一化引入噪声）；
- Office-Home 去掉零 drop 类（acc_drop≥0.01）后 Cosine oracle 0.379→0.541、pseudo 0.267→0.437，天花板效应解释一部分弱相关；
- 失败检测 AUROC（acc_drop≥0.1，oracle/pseudo）：PACS clean PD 0.972/0.947、MMD 0.978/0.967；PACS corruption PD 0.990/0.952；Office-Home Cosine 0.735/0.670——几何更适合标记严重失效类，而非精细排序；
- Rank fusion：PACS 上 PD+MMD 最好（oracle 0.936/0.952，pseudo 0.923/0.954）；Office-Home 任何 fusion 都不如单用 Cosine（pseudo 0.267）。

输出：`results/geometry_study/`（FINDINGS.md、geometry_points.csv、summary_spearman.csv、summary_auroc.csv、summary_rank_fusion.csv、summary_metric_relations.csv、图）。

## M1 streaming drift protocol stress test

脚本：`scripts/run_drift_protocol.py`；发现：`results/drift_protocol/FINDINGS.md`。  
PACS + Office-Home，各 3 目标域 × 3 seeds；abrupt / gradual / recovery 三类流；w256/s128、w256/s256、w512/s256；阈值在独立源域校准流上取 `mean + k*std`（k=5/7）；对比 ADWIN（delta=0.002）。

- 阈值 k=7 与 k=5：所有场景/窗口/数据集 **检测率 100%**；recovery **恢复率 100%**；源域误报几乎全为 0（仅非重叠 abrupt + PACS 有 k=7 0.014 / k=5 0.028）；
- k=7 w256/s128：abrupt delay mean 142 样本（median 128）；gradual 从 onset 起 mean 775（median 640）、从 50% 混合点起 mean 142（median 128）；recovery 检测 mean 149、恢复 delay 256；
- 窗口：重叠 s128 对 gradual 更敏感；非重叠/大窗口 delay 对应一个 step/window；
- ADWIN delta=0.002 在短窗口 MMD 序列（16–47 点）上检测率 **0%**，作为负基线保留；
- 结论：M1 在渐进漂移、非重叠窗口与恢复场景下仍稳定，不再只是“构造窗口 delay=0”。

输出：`results/drift_protocol/`（summary.md/json、drift_trials.csv、summary_overall.csv、summary_by_setting.csv、drift_detection_rate.png、example_mmd_streams.png）。

## M4 unseen-corruption-family calibration (LOCO robustness)

脚本：`scripts/run_estimation_v3.py`；发现：`results/estimation_v3/FINDINGS.md`。  
严格留一退化族（LOCO）：评估某退化族时，校准只用 clean source_val + 其余 3 类退化 source_val + 合成 feature-noise，不使用目标标签或目标族 source 数据。

| Method | LOCO MAE | RMSE | Bias |
|---|---:|---:|---:|
| **avg(ATC-Entropy, kNN-aug-loco)** | **0.0390** | **0.0472** | -0.0390 |
| avg(ATC-Entropy, iso_dist) | 0.0444 | 0.0668 | +0.0444 |
| ATC-Entropy | 0.0572 | 0.0627 | +0.0286 |
| ATC-MSP | 0.0705 | 0.0767 | +0.0641 |
| lin(ATC, dist) | 0.0829 | 0.0914 | +0.0729 |
| knn-aug-loco | 0.1065 | 0.1075 | -0.1065 |
| knn-synth | 0.1600 | 0.1604 | -0.1600 |

- 分退化族 MAE：contrast 0.033、blur 0.019、jpeg 0.023、**noise 0.081**；
- clean target：true 0.750；ATC-Entropy 0.799；kNN-aug-all 0.646；avg(ATC-Entropy, kNN-aug-all) 0.722（-0.028）；avg(ATC-Entropy, iso_dist_all) 0.765（+0.015）；
- 结论：无同族校准下 `avg(ATC-Entropy, kNN-aug-loco)` MAE 0.039，优于同族 pooled 组合（0.047）与 ATC-Entropy（0.057）；noise 强退化族仍是边界。

输出：`results/estimation_v3/`（loco_predictions.csv、loco_mae_rmse.csv、loco_mae_by_family.csv、clean_prediction.csv、loco_mae.png）。

## TerraIncognita single-source result (negative, ViT-S and ViT-B)

- Source L100: 4,879 张；targets L38 9,767 / L43 4,019 / L46 6,119
- ViT-S/14 @336, C=10, threshold k=7

### Full label space

| Target | Target acc | Macro-F1 | PD oracle | PD pseudo | Spearman oracle | Spearman pseudo | Drift delay / FPR |
|---|---:|---:|---:|---:|---:|---:|---:|
| 38 | 0.2691 | 0.1895 | 0.988 | 0.944 | -0.438 | -0.213 | 0 / 0 |
| 43 | 0.2677 | 0.1710 | 1.172 | 1.133 | 0.236 | 0.067 | 0 / 0 |
| 46 | 0.3558 | 0.2212 | 1.014 | 1.017 | 0.515 | 0.418 | 0 / 0 |

Source L100 val: accuracy 0.9150，macro-F1 0.8745。

### Restricted label space (source support ≥100)

保留 6 类：cat、dog、empty、opossum、raccoon、squirrel。

| Target | Target acc | Macro-F1 | Spearman oracle | Spearman pseudo |
|---|---:|---:|---:|---:|
| 38 | 0.3444 | 0.2778 | -0.371 | -0.771 |
| 43 | 0.5150 | 0.3207 | 0.314 | -0.400 |
| 46 | 0.5994 | 0.3808 | 0.257 | 0.257 |

### ViT-B/14 follow-up

ViT-B/14 @336, C=1, 同一 source L100、同一 label shift。

Full label space（10 类）：

| Target | Target acc | Macro-F1 | Spearman oracle | Spearman pseudo | Drift delay / FPR |
|---|---:|---:|---:|---:|---:|
| 38 | 0.4851 | 0.3249 | 0.273 | -0.018 | 0 / 0.067 |
| 43 | 0.3894 | 0.2658 | 0.030 | 0.430 | 0 / 0.067 |
| 46 | 0.4115 | 0.2627 | 0.297 | 0.261 | 0 / 0.067 |

Restricted label space（source support ≥100，6 类）：

| Target | Target acc | Macro-F1 | Spearman oracle | Spearman pseudo | Drift delay / FPR |
|---|---:|---:|---:|---:|---:|
| 38 | 0.6115 | 0.4489 | 0.429 | 0.086 | 0 / 0 |
| 43 | 0.5992 | 0.3555 | -0.029 | 0.486 | 0 / 0 |
| 46 | 0.5777 | 0.3476 | 0.314 | 0.429 | 0 / 0 |

结论：

- ViT-B 显著提升了分类：full label space 从 ViT-S 的 0.27–0.36 提升到 0.39–0.49；restricted 6 类达到 0.58–0.61；
- 但 geometry 相关性仍然弱且不一致（oracle 有负值，pseudo 也不稳定）；
- 因此 backbone 升级能提升分类，**不能解决 label shift 对几何诊断的结构性破坏**；
- full-space ViT-B 在 k=7 下 FPR=0.067，说明阈值也需要按 backbone/数据重校准；restricted 6 类 FPR=0；
- 结论不变：TerraIncognita 单源实验的失败主因是 label shift，不是 backbone。

### Multi-source leave-one-location-out (ViT-B/14, C=1)

每个 fold 用 3 个 location 训练，留 1 个测试。

| Target | Target acc | Macro-F1 | Spearman oracle | Spearman pseudo | Drift delay / FPR |
|---|---:|---:|---:|---:|---:|
| 38 | 0.4770 | 0.2585 | 0.358 | 0.467 | 0 / 0 |
| 43 | 0.6188 | 0.4084 | 0.261 | 0.261 | 0 / 0 |
| 46 | 0.5166 | 0.3712 | 0.818 | 0.430 | 0 / 0 |
| 100 | 0.5356 | 0.3824 | 0.418 | 0.733 | 0 / 0 |

结论：

- 多源训练明显提升了 L43/L46 的分类（L43 0.39→0.62，L46 0.41→0.52）；L38 基本持平；
- 漂移检测四个 fold 全部 delay=0、FPR=0；
- geometry 相关性仍然不一致：L46 的 oracle 0.818、L100 的 pseudo 0.733 不错，但 L43 只有 0.261，L38 的 pseudo 0.467；
- 多源训练缓解了一部分 label shift，但没有让 geometry 诊断在所有 location 上稳定成立；
- 下一步应做 prior correction 或只保留共同类别，而不是继续堆 backbone。

- `results/terra_mos_comparison/terra_multisource_comparison.png`
- `results/terra_mos_comparison/single_vs_multi.csv`
- `results/terra_mos_comparison/summary.md`

### EM prior correction on multi-source folds (ViT-B/14)

| Target | Acc no prior | Acc EM | Macro no prior | Macro EM | Pseudo Spearman no prior | Pseudo Spearman EM |
|---|---:|---:|---:|---:|---:|---:|
| 38 | 0.4770 | 0.4807 | 0.2585 | 0.2500 | 0.467 | 0.467 |
| 43 | 0.6188 | 0.6238 | 0.4084 | 0.3896 | 0.261 | **0.455** |
| 46 | 0.5166 | 0.5169 | 0.3712 | 0.3798 | 0.430 | 0.455 |
| 100 | 0.5356 | **0.5515** | 0.3824 | 0.3907 | **0.733** | 0.697 |

结论：

- EM prior correction 只带来小幅收益：L100 accuracy +1.6pp，L43 +0.5pp，L38/L46 基本不变；
- L43 的 pseudo Spearman 从 0.261 提升到 0.455，但 L100 从 0.733 略降到 0.697，L38/L46 基本不变；
- macro-F1 在 L38/L43 反而下降；
- prior correction 是部分缓解，不是根治；geometry 仍然不稳定。

- `results/terra_mos_prior_comparison/prior_comparison.png`
- `results/terra_mos_prior_comparison/prior_comparison.csv`
- `results/terra_mos_prior_comparison/summary.md`

### Common 4-class experiment (multi-source ViT-B)

只保留四个 location 都 ≥50 张的类别：empty、opossum、rabbit、raccoon。

| Target | n | Target acc | Macro-F1 | Spearman oracle | Spearman pseudo | Drift delay / FPR |
|---|---:|---:|---:|---:|---:|---:|
| 38 | 6,288 | 0.4733 | 0.3669 | 1.000 | 0.400 | 0 / 0 |
| 43 | 1,802 | 0.7236 | 0.6256 | 0.400 | 0.400 | 0 / 0 |
| 46 | 4,093 | 0.5597 | 0.5318 | 0.000 | -0.600 | 0 / 0 |
| 100 | 3,814 | 0.6877 | 0.5212 | 0.400 | 0.800 | 0 / 0 |

结论：

- 统一到 4 个共同类别后，accuracy/macro-F1 明显提升（L43 0.72、L100 0.69）；
- 但 geometry 排序仍然不稳定：L46 的 oracle Spearman=0.000、pseudo=-0.600；
- 只有 4 个类时 Spearman 本身噪声很大，不能据此下强结论；
- 结合前面的 ViT-S/ViT-B、多源、restricted、EM prior 实验，TerraIncognita 的边界已经很清楚：**漂移检测稳定，但 geometry 诊断在 location label shift 下不可靠**；
- 不建议继续在 Terra 上调参或换 backbone。下一步应转向 iWildCam 子集，或把注意力/ATC/主动学习模块做完。

- `results/terra_mos_common_comparison/common_comparison.png`
- `results/terra_mos_common_comparison/common_comparison.csv`
- `results/terra_mos_common_comparison/summary.md`

### Label-shift-aware module (multi-source ViT-B, 4 folds mean)

| Method | Acc | Macro-F1 | Prior TV error | Pseudo Spearman |
|---|---:|---:|---:|---:|
| none | 0.5370 | 0.3551 | 0.2652 | 0.4727 |
| EM prior | 0.5432 | 0.3525 | 0.2689 | **0.5182** |
| EM + soft prototypes | 0.5432 | 0.3525 | 0.2689 | 0.4970 |
| BBSE prior | 0.5444 | 0.3432 | 0.2601 | 0.3429 |
| BBSE + soft prototypes | 0.5444 | 0.3432 | 0.2601 | 0.3512 |
| **Oracle target prior (upper bound)** | **0.5703** | **0.3697** | 0.0000 | 0.4697 |

结论：

- 真实目标 prior（oracle upper bound）只把 accuracy 提升 **+3.3pp**、macro-F1 +1.5pp，但 pseudo Spearman 基本不变（0.470 vs 0.473）；
- EM/BBSE 的 prior 估计误差仍有 0.26，估计器本身不够准；
- **即使直接给出真实目标 prior，geometry 排序也没有改善**，说明 label shift 只是问题的一部分；
- Terra 的 geometry 失效更主要来自**条件分布漂移**：同一类在不同 location 的背景、光照、相机视角也不同，单靠 prior correction 无法修复；
- 因此“先解决 label shift”有部分价值（classification 上限约 +3pp），但不能解决 geometry 诊断的核心问题。若要继续做 Terra，需要 test-time adaptation / 域不变特征等 conditional-shift 方法，而不仅是 prior correction。

- `results/terra_labelshift/labelshift_comparison.png`
- `results/terra_labelshift/per_target_method.csv`
- `results/terra_labelshift/summary.md`

Label shift TV：38=0.583，43=0.577，46=0.466。

结论：

- 漂移检测成立（三个 target 全部 delay=0/FPR=0）；
- 分类和几何诊断失败，主要因为 location 间严重 label shift（L100 以 raccoon/opossum 为主，L43/L46 以 bobcat/coyote 为主）；
- 这违反了“条件分布稳定”的假设，是方法的明确边界条件，不是代码 bug；
- 不能把 PACS 的结论直接推广到 TerraIncognita。

输出：

- `results/terra_mvp/per_target.csv`
- `results/terra_mvp/per_class.csv`
- `results/terra_mvp/metrics.json`
- `results/terra_mvp/label_shift.json`
- `results/terra_mvp_min100/summary.md`
- `results/terra_mvp_vitb14/per_target.csv`
- `results/terra_mvp_vitb14/per_class.csv`
- `results/terra_mvp_vitb14/summary.md`
- `results/terra_mvp_vitb14_min100/per_target.csv`
- `results/terra_mvp_vitb14_min100/summary.md`
- `results/terra_comparison/terra_comparison.png`
- `results/terra_comparison/summary.md`
- `results/terra_mos_comparison/terra_multisource_comparison.png`
- `results/terra_mos_comparison/summary.md`
- `results/terra_mos_prior_comparison/prior_comparison.png`
- `results/terra_mos_prior_comparison/summary.md`
- `results/terra_mos_common_comparison/common_comparison.png`
- `results/terra_mos_common_comparison/summary.md`
- `results/terra_labelshift/labelshift_comparison.png`
- `results/terra_labelshift/summary.md`

## TODO

- Terra 暂不再调参：label shift 已做 EM/BBSE/oracle 上限；geometry 失效主因是 conditional shift
- 若要继续 Terra：test-time adaptation / 域不变特征，而不是 prior correction
- 下一步优先 iWildCam 子集或注意力/ATC/主动学习模块
- P1 已完成：M3 检测框（覆盖率低、效果弱）、M3 ViT-B Grad-CAM（主模型无 source→target 下降，correct/incorrect 仅差 2.9pp）、M4 noisy-source 温度（有限缓解）、M5 HDBSCAN（低于 random）；汇总见 `results/P1_OPTIMIZATION_SUMMARY.md`
- 若继续优化：M3 换 GroundingDINO/SAM 且仅作补充；M4 做 kNN bias correction；M5 不再追 HDBSCAN，重点保留 random 强基线和 Linear Probe 修复结论
- 价值提升阶段（已完成）：PACS 真实图像退化基准 20/20 条件、Office-Home 外部验证（M1/M2/M4 + M5）、几何指标诊断与 M4 组合估计；汇总见 `results/VALUE_UPGRADE_SUMMARY.md`
- 更新后的关键边界：M1 跨 PACS/Office-Home 稳定（PACS 退化 20/20、Office-Home 9/9 delay=0/FPR=0）；M4 Office-Home kNN MAE 0.029、真实退化组合 avg(ATC-Entropy, kNN-corr) MAE 0.047；M2 在 Office-Home 65 类上类内排序仅 0.15–0.29（余弦 0.28–0.49），不能宣称通用；M5 在 65 类需 25% 预算，entropy 才明显胜 random
- 后续压力测试（已完成）：M1 流式协议（abrupt/gradual/recovery，阈值 k=7 检测/恢复率 100%，ADWIN delta=0.002 检测率 0%）；M4 无同族 LOCO 校准（avg(ATC-Entropy, kNN-aug-loco) LOCO MAE 0.0390；noise 族 0.081 仍是边界）
- 后续可选：第二外部数据集（DomainNet 子集）或 M5 25%/50% 预算扩展；当前无暂停/运行中实验
