# VisionDrift 最终整合报告

**项目名称**：VisionDrift — 真实部署漂移下的视觉表征失效诊断与预算约束自适应  
**报告日期**：2026-12-21  
**代码与结果**：`D:\视觉大作业`

---

## 摘要

VisionDrift 面向视觉模型部署中的分布漂移问题，构建了一条从**漂移检测 → 表征几何诊断 → 注意力补充诊断 → 无标签性能估计 → 预算约束修复 → Dashboard 展示**的完整实验链路，并在 PACS、Office-Home、TerraIncognita 以及 PACS 真实图像退化基准上进行了系统审计。

主要结论：

1. **M1 漂移检测是跨数据集最稳的模块**：PACS 三目标域、PACS 20 个真实退化条件、Office-Home 三目标域与 TerraIncognita 均保持 `delay=0 / FPR=0`；在 abrupt / gradual / recovery 流式压力测试（3 种窗口配置、2 个数据集）中，阈值 `k=7` 检测率与恢复率均为 100%，源域误报接近 0。
2. **M4 性能估计呈现条件性结论**：合成 feature-noise 压力测试下 ATC 严重过度自信（MAE 0.36–0.41），kNN 特征距离 MAE 0.0603；真实图像退化下 ATC-Entropy 为 0.0572，依赖同族校准的组合为 0.0472；在严格留一退化族（LOCO）协议下，`avg(ATC-Entropy, kNN-aug-loco)` 达到 **MAE 0.0390**；Office-Home 外部验证中 kNN MAE **0.0294** 最优。强噪声族仍是边界。
3. **M5 预算修复有效但受类别数影响**：PACS 7 类任务 5% 预算即可把 target accuracy 从约 0.75 提升到 0.93–0.95，源域 drop ≤0.3pp；Office-Home 65 类任务 5% 仅约 0.84，需要 25% 预算且 Entropy 采样（0.902）优于 Random（0.880）。
4. **M2 类条件几何更适合“风险类标记”而非跨数据集精细排序**：PACS 7 类上 PD_c 与 accuracy drop 的 pseudo Spearman 达 0.976，真实退化下保持 0.786–1.000；但 Office-Home 65 类上 PD 仅 0.227/0.146（oracle/pseudo），原型 Cosine 为 0.379/0.267，且存在明显天花板效应。统一几何专题显示，失败检测 AUROC 在 PACS 为 0.95–0.99、Office-Home Cosine 为 0.67–0.74，明显高于精细排序相关。
5. **M3 只能作为补充诊断/负结果**：ResNet-50 Grad-CAM 上 source→target 的 A_center 从 0.628 降到 0.526（correct 0.598 vs incorrect 0.492，差 10.6pp），但主模型 ViT-B 上仅差 2.9pp 且 source→target 未下降；COCO 检测框在 cartoon 上覆盖率仅 37.1%，不能替代中心 mask。
6. **TerraIncognita 是明确的边界条件**：location shift 同时包含严重 label shift（TV 0.47–0.58）与 conditional shift；漂移检测成立，但 geometry 诊断不稳定；即使给 oracle target prior 也仅提升 accuracy +3.3pp，pseudo geometry 排序基本不变。

---

## 1. 研究问题与系统设计

项目围绕四个核心问题展开：

| 模块 | 问题 | 方法 | 主要输出 |
|---|---|---|---|
| M1 漂移检测 | 目标分布是否发生漂移？ | DINOv2 特征 + 窗口 RBF-MMD + 源域校准阈值（k=7）；ADWIN 对照 | 检测延迟、误报率 |
| M2 表征几何 | 哪些类别失效更严重？ | 类原型位移 PD_c、原型 Cosine、Euclid、Fisher、类条件 MMD；风险类 AUROC | per-class 几何/排序/风险标记 |
| M3 注意力诊断 | 错误是否伴随注意力区域变化？ | ResNet-50 Grad-CAM、ViT-B Grad-CAM、DINOv2 Attention Rollout、检测框 mask | A_center、熵、定位距离 |
| M4 性能估计 | 无标签时目标准确率是多少？ | ATC-MSP / ATC-Entropy / 温度缩放 / kNN 特征距离 / 组合校准 | MAE、RMSE、Bias |
| M5 预算修复 | 少量目标标签能否修复模型？ | 源域 + 预算内目标样本训练 Linear Probe；预算 1/5/10/25% | target acc、recovery、source drop |
| M6 系统 | 结果能否复现与展示？ | Streamlit Dashboard + 审计脚本 + 特征缓存 | 可启动看板、一致性审计 |

核心设定：

- **Backbone**：DINOv2 ViT-B/14（`vit_base_patch14_dinov2.lvd142m`）@ 336，冻结特征，L2 归一化；
- **Linear Probe**：StandardScaler + LogisticRegression，`C=1`，`class_weight=balanced`；
- **主数据**：PACS photo → cartoon（另含 art_painting / sketch 验证）；
- **外部验证**：Office-Home（Real World → Art / Clipart / Product）；
- **边界数据**：TerraIncognita（location shift）；
- **真实退化基准**：PACS target 上 4 类 corruption × 5 个 severity，共 20 条件；
- **Seeds**：0/1/2。

---

## 2. 主结果：PACS 漂移诊断

### 2.1 主结果（ViT-B/14 @336, C=1, 3 seeds）

| Metric | Mean ± std |
|---|---:|
| source_val accuracy | 0.9970 ± 0.0000 |
| target accuracy | **0.7526 ± 0.0004** |
| target macro-F1 | **0.7504 ± 0.0011** |
| mean PD_c oracle | 0.9841 ± 0.0027 |
| mean PD_c pseudo | 0.9692 ± 0.0024 |
| Spearman(PD_c, accuracy drop), oracle | 1.0000 ± 0.0000 |
| Spearman(PD_c, accuracy drop), pseudo | **0.9762 ± 0.0206** |
| drift detection delay | 0.0 ± 0.0 windows |
| drift FPR | 0.000 ± 0.000 |

### 2.2 Per-class 结果与 person 类塌缩

| Class | Target acc |
|---|---:|
| dog | 0.995 |
| elephant | 0.905 |
| giraffe | 0.736 |
| guitar | 1.000 |
| horse | 0.952 |
| house | 0.914 |
| **person** | **0.005** |
| **Overall** | **0.7526** |
| **Non-person** | **0.9087** |

person 类占目标域 17.3%，几乎全错，拉低 overall accuracy 约 15.6pp；原因是源域 person 为同一人的室内头像，目标域是全身多画风卡通人物，属于风格/构图 mismatch。person 同时是 PD_c 最高的类（约 1.404），是 M2 在 PACS 上高 Spearman 的重要来源，必须在报告中单独说明。

### 2.3 Backbone / 参数消融

| Setting | Target acc | Macro-F1 | Pseudo Spearman |
|---|---:|---:|---:|
| ViT-S/14 336 C=10 | 0.7297 ± 0.0030 | 0.7087 ± 0.0026 | 0.9167 ± 0.0412 |
| **ViT-B/14 336 C=1** | **0.7526 ± 0.0004** | **0.7504 ± 0.0011** | **0.9762 ± 0.0206** |

- 分辨率/C 对照（ViT-S）：224/C0.1 0.7274、336/C0.1 0.7197、336/C10 0.7297；ViT-B 336 C=1 全面最优；
- L2 vs raw 差异很小（ViT-S 336 C10：0.7297 vs 0.7304），保留 L2；
- 漂移阈值稳定性：k=5 在 seed 2 出现 FPR 0.4，k=7 在全部种子稳定（FPR=0），因此主设定取 k=7。

### 2.4 三目标域结果（ViT-B/14）

| Target | Target acc | Macro-F1 | Pseudo Spearman | Drift delay / FPR |
|---|---:|---:|---:|---:|
| cartoon | 0.7526 ± 0.0004 | 0.7504 ± 0.0011 | **0.9762 ± 0.0206** | 0 / 0 |
| art_painting | 0.7630 ± 0.0033 | **0.7856 ± 0.0018** | 0.9524 ± 0.0206 | 0 / 0 |
| sketch | **0.7907 ± 0.0021** | 0.7048 ± 0.0042 | 0.6571 ± 0.0990 | 0 / 0 |

---

## 3. M1 漂移检测：跨数据集与流式压力测试

### 3.1 跨数据集结果

- PACS 三目标域：delay=0、FPR=0；
- PACS 真实图像退化 20 条件：**20/20** delay=0、FPR=0；
- Office-Home 三目标域 × 3 seeds：**9/9** delay=0、FPR=0；
- TerraIncognita 三 target：delay=0、FPR=0（ViT-B full space FPR=0.067；restricted/common 为 0，阈值需按数据重校准）。

### 3.2 流式协议压力测试

脚本：`scripts/run_drift_protocol.py`；完整发现：`results/drift_protocol/FINDINGS.md`。

协议：PACS + Office-Home 各 3 目标域 × 3 seeds；每个设置 18 trials；阈值在**独立源域校准流**上校准（`mean + k*std`）。

- `abrupt`：2048 source → 4096 target；
- `gradual`：1024 source → 2048 线性混合 → 2048 target；
- `recovery`：1024 source → 2048 target → 1024 source；
- 窗口：`w256/s128`、`w256/s256`、`w512/s256`；
- 对比：阈值 k=5 / k=7、ADWIN（delta=0.002，沿用主实验配置）。

**结果（threshold k=7 与 k=5）：**

- 所有场景、窗口配置、数据集上 **检测率 100%**；recovery **恢复率 100%**；
- 源域误报几乎全为 0；仅非重叠 abrupt + PACS 出现 k=7 0.014 / k=5 0.028 的轻微误报；
- k=7、`w256/s128` 的样本级延迟：

| Scenario | Delay from onset (mean / median) | Delay from 50% mixture | Recovery delay |
|---|---:|---:|---:|
| abrupt | 142 / 128 | — | — |
| gradual | 775 / 640 | 142 / 128 | — |
| recovery | 149 / 128 | — | 256 |

- 窗口敏感性：重叠 `s128` 对 gradual 更敏感；非重叠/大窗口的延迟对应一个 step/window 的边界对齐；
- **ADWIN（delta=0.002）** 在短窗口 MMD 序列（16–47 个点）上检测率 **0%**，作为负基线保留（不据此否定 ADWIN 在更长流或调参下的表现）。

---

## 4. M2 表征几何：从类排序到风险标记

### 4.1 PACS 上 PD_c 的表现

- clean PACS cartoon：pseudo Spearman 0.976（3 seeds）；art_painting 0.952；sketch 0.657；
- 20 个真实图像退化条件：pseudo Spearman 0.786–1.000（均值 0.957），oracle 均值 0.979；
- 强退化下 person 的 PD_c 仍约 1.35–1.41，target acc 0–0.09。

### 4.2 统一几何专题（795 个 class-condition 点）

脚本：`scripts/analyze_geometry_metrics.py`；完整发现：`results/geometry_study/FINDINGS.md`。  
点集：PACS clean 63 + PACS corruption 147 + Office-Home 585；比较 PD_c、原型 Cosine、Euclid、Fisher、类条件 MMD。

**All-class mean Spearman（oracle / pseudo）：**

| Dataset | PD_c | Cosine | Euclid | Fisher | MMD |
|---|---:|---:|---:|---:|---:|
| PACS clean | **0.913 / 0.862** | 0.444 / 0.093 | 0.837 / 0.826 | 0.897 / 0.858 | 0.893 / **0.887** |
| PACS corruption | **0.980 / 0.955** | 0.383 / 0.085 | 0.891 / 0.907 | 0.942 / 0.934 | 0.891 / 0.936 |
| Office-Home | 0.227 / 0.146 | **0.379 / 0.267** | 0.314 / 0.232 | 0.174 / 0.120 | 0.280 / 0.226 |

**机制解释：**

- PD/cosine 的差异来自源域类内散度归一化：`rho(log(PD/Cosine), log(source_intra))` 在三组数据分别为 -0.664 / -0.682 / -0.774；
- PACS 上 `rho(source_intra, acc_drop)` 为 **-0.533 / -0.584**（源域类内越紧的类越脆弱，PD 的归一化强化了这些类）；
- Office-Home 上该相关性只有 **0.069**（归一化只引入类别特定噪声），所以 Cosine 更好；
- 因此 PD_c 的优势是**数据相关的归纳偏置**，不是跨数据集普适更优。

**天花板效应：** Office-Home 中 Product 约 49.7% 类别 accuracy drop 接近 0（target 满分比例 25.6%）；去掉零 drop 类后，Office-Home Cosine oracle 从 0.379 提升到 **0.541**，pseudo 从 0.267 提升到 **0.437**，但仍只是中等相关。

**失败检测 AUROC（acc_drop ≥ 0.1，oracle / pseudo）：**

| Dataset | PD_c | Cosine | MMD |
|---|---:|---:|---:|
| PACS clean | 0.972 / 0.947 | 0.815 / 0.630 | **0.978 / 0.967** |
| PACS corruption | **0.990 / 0.952** | 0.640 / 0.506 | 0.948 / 0.925 |
| Office-Home | 0.618 / 0.563 | **0.735 / 0.670** | 0.661 / 0.629 |

**Rank fusion：** PACS 上 `PD + MMD` 最好（oracle 0.936 / 0.952，pseudo 0.923 / 0.954）；Office-Home 上任何 fusion 都不如单用 Cosine（pseudo 0.267）。

### 4.3 M2 最终定位

- PACS 7 类：继续用 PD_c（可加入 MMD）；
- 多类 Office-Home：原型 Cosine 更稳，但只能作为**风险类排序/风险标记**；
- 报告方式：同时报告 Spearman（排序）+ AUROC（严重失效标记）+ 零 drop 类比例；
- **不能声称**：PD_c 能在跨数据集上精细排序每个类；PACS 0.976 很大程度由 person 极端塌缩类驱动。

---

## 5. M3 注意力诊断：补充与负结果

### 5.1 ResNet-50 Grad-CAM（原 M3 主结果）

source_val acc 0.9940；target cartoon acc 0.324。

| Group | n | A_center | Entropy | Acc |
|---|---:|---:|---:|---:|
| source photo | 105 | 0.628 | 0.935 | 0.990 |
| target cartoon | 210 | 0.526 | 0.947 | 0.324 |
| target correct | 68 | 0.598 | 0.933 | 1.000 |
| target incorrect | 142 | **0.492** | **0.954** | 0.000 |

### 5.2 主模型 ViT-B/14 对照

- source A_center 0.375 → target 0.409（**未下降**）；
- target correct 0.415 vs incorrect 0.386，仅差 **2.9pp**（剔除 person 后 5.9pp）；
- ResNet-50 的 10.6pp 注意力下降不能外推到主模型。

### 5.3 检测框 mask 可行性

- Faster R-CNN COCO 检测框在 cartoon 覆盖率仅 37.1%（source 63.8%）；
- A_box 在 target correct/incorrect 仅差 1.1pp（0.388 vs 0.377），远弱于 A_center 的 11.3pp；
- 需要 GroundingDINO/SAM 等 open-vocab 分割才可能改进。

**结论**：M3 仅作为补充诊断与 limitation，不能作为核心因果证据；DINOv2 Attention Rollout 也偏弥散，仅 supplementary。

---

## 6. M4 无标签性能估计

### 6.1 合成 feature-noise 压力测试（原始 M4）

评估点为 3 个目标域 × 4 个 feature-noise severity（0/0.1/0.2/0.3）。

| Method | MAE | RMSE |
|---|---:|---:|
| ATC-MSP | 0.4107 | 0.4608 |
| ATC-Entropy | 0.3583 | 0.4084 |
| Temperature-scaled ATC | 0.4136 | 0.4629 |
| **kNN feature distance** | **0.0603** | **0.0837** |
| Hybrid (ATC + kNN) | 0.0877 | 0.0918 |

关键现象：ATC 系列随 feature noise 加重反而上升（如 cartoon true acc 0.753→0.183，ATC-MSP 0.873→0.815）；温度缩放只在干净源域拟合（T=1.122）无法修复 OOD 过度自信；kNN 能跟随下降但低估高准确率域。

### 6.2 真实图像退化基准（20 条件）

脚本：`scripts/build_corruption_features.py`、`scripts/run_corruption_benchmark.py`；汇总：`results/corruption_benchmark/`。  
条件：contrast / gaussian_blur / gaussian_noise / jpeg 各 s1/3/5/7/9；每个条件 source_val 334 + target 2344；clean target acc 0.7500（缓存 split 协议；主协议 0.7526）。

| Method | MAE | RMSE | Bias |
|---|---:|---:|---:|
| **avg(ATC-Entropy, kNN-corr-pooled)** | **0.0472** | **0.0527** | +0.0469 |
| ATC-Entropy | 0.0572 | 0.0627 | +0.0286 |
| kNN-corr-pooled | 0.0652 | 0.0785 | +0.0652 |
| Temp-ATC-LOCO | 0.0654 | 0.0706 | +0.0569 |
| ATC-MSP | 0.0705 | 0.0767 | +0.0641 |
| kNN-corr-LOCO | 0.0871 | 0.1337 | +0.0871 |
| kNN-synth（原设定） | 0.1639 | 0.1642 | -0.1639 |

- DINOv2 对 mild/moderate corruption 很稳健（多数 0.70–0.76）；强退化掉点明显（blur9 0.541、noise7 0.561、noise9 0.383）；contrast 直到 s9 仍约 0.753；
- clean target（true 0.750）：kNN-synth 0.584 → 源域真实退化校准 kNN-corr-pooled **0.788**；组合估计 0.793；ATC-MSP 0.824；
- **ATC 过度自信主要是合成 feature-noise 压力测试下的现象**；真实图像退化下 ATC-Entropy 反而最好；强噪声下 ATC 会低估（noise9 true 0.383 → 0.232）。

### 6.3 无同族退化校准（LOCO 稳健性）

脚本：`scripts/run_estimation_v3.py`；发现：`results/estimation_v3/FINDINGS.md`。  
严格留一退化族：评估某退化族时，校准只用 clean source_val + 其余 3 类退化 source_val + 合成 feature-noise（sigma 0–0.8），不使用目标标签或目标族 source 数据。

| Method | LOCO MAE | RMSE | Bias |
|---|---:|---:|---:|
| **avg(ATC-Entropy, kNN-aug-loco)** | **0.0390** | **0.0472** | -0.0390 |
| avg(ATC-Entropy, iso_dist) | 0.0444 | 0.0668 | +0.0444 |
| ATC-Entropy | 0.0572 | 0.0627 | +0.0286 |
| ATC-MSP | 0.0705 | 0.0767 | +0.0641 |
| lin(ATC, dist) | 0.0829 | 0.0914 | +0.0729 |
| kNN-aug-loco | 0.1065 | 0.1075 | -0.1065 |
| kNN-synth | 0.1600 | 0.1604 | -0.1600 |

- 分退化族 MAE：contrast 0.033、blur 0.019、jpeg 0.023、**noise 0.081**；
- clean target：true 0.750；组合 0.722（-0.028）；`avg(ATC-Entropy, iso_dist_all)` 0.765（+0.015）；
- 条件级线性/isotonic 回归不稳定，不作主方法。

### 6.4 Office-Home 外部验证（36 点：3 targets × 3 seeds × 4 severities）

| Method | MAE | RMSE | Bias |
|---|---:|---:|---:|
| **kNN** | **0.0294** | **0.0495** | +0.0207 |
| Hybrid | 0.0340 | 0.0605 | +0.0248 |
| ATC-MSP | 0.1121 | 0.1701 | -0.0903 |
| Temp-ATC | 0.1203 | 0.1816 | -0.1053 |
| ATC-Entropy | 0.1397 | 0.2034 | -0.1344 |

### 6.5 M4 最终建议

- 若目标退化族未知：优先使用 `avg(ATC-Entropy, kNN-aug-loco)`（LOCO MAE 0.039）；
- 若目标为真实图像退化且能补充源域退化校准：用 `avg(ATC-Entropy, kNN-corr)`（MAE 0.047）；
- 若为 Office-Home 类多类风格任务：kNN（MAE 0.029）最稳；
- 强噪声/未见退化族仍是边界；不能把“ATC 普遍过度自信”或“kNN 永远最优”写成普适结论。

---

## 7. M5 预算约束修复

### 7.1 PACS 7 类（3 seeds；budget 为 target unlabeled pool 比例）

Base target acc 约 0.753–0.759；oracle（全 pool 标签）约 0.976–0.983；source val acc 0.997。

| Method | 1% | 5% | 10% |
|---|---:|---:|---:|
| Random | **0.8706** | **0.9488** | 0.9608 |
| Entropy | 0.7247 | 0.8951 | 0.9437 |
| Core-set | 0.8339 | 0.9261 | 0.9539 |
| Slice-aware (KMeans) | 0.8328 | 0.9272 | **0.9639** |
| Class-random | 0.8595 | 0.9326 | 0.9582 |
| Class-entropy | 0.7190 | 0.9002 | 0.9423 |
| Cluster-entropy | 0.7204 | 0.8308 | 0.9608 |
| Slice-aware v2 | 0.8291 | 0.9070 | 0.9556 |

- 5% 预算即可恢复 0.93–0.95；source drop ≤0.3pp；
- 1%/5% 下 Random 是强基线；Entropy 在 1% 会过采样难/噪声样本，出现负恢复；
- 10% 下 KMeans slice-aware 略优（0.9639）；
- HDBSCAN slice 的 P1 研究：PCA-32 塌缩为 2 簇、UMAP 5–6 簇，但各预算均低于 Random（5% 0.913 vs 0.949），为负结果，已停止该方向。

### 7.2 Office-Home 65 类外部验证（3 targets × 3 seeds）

Base target acc 约 0.81；oracle 约 0.91。

| Method | 1% | 5% | 10% | 25% |
|---|---:|---:|---:|---:|
| Random | 0.8224 | 0.8381 | 0.8558 | 0.8798 |
| Entropy | 0.8236 | 0.8501 | 0.8702 | **0.9020** |
| Core-set | 0.8204 | 0.8368 | 0.8533 | 0.8890 |

- 65 类任务中 5% 仅提升约 2–4pp，需要 25% 才接近 oracle；
- 25% 预算下 Entropy recovery 0.923 vs Random 0.672 vs Core-set 0.774；
- source drop 全部 ≤0.2pp；
- 结论：**预算需求随类别数显著增加；大预算、多类场景下 Entropy 采样更有价值**。

---

## 8. TerraIncognita：label shift / conditional shift 边界

- 数据：source L100；targets L38 9,767 / L43 4,019 / L46 6,119；
- label shift TV：L38 0.583、L43 0.577、L46 0.466；
- 漂移检测：三个 target 全部 delay=0/FPR=0；
- 分类与几何：ViT-B full label space target acc 0.39–0.49、restricted 6 类 0.58–0.61，但 geometry Spearman 弱且不一致；
- Label-shift 模块（4 folds mean）：none acc 0.5370、EM 0.5432、BBSE 0.5444、oracle target prior 0.5703（+3.3pp）；oracle prior 下 pseudo Spearman 0.4697 vs none 0.4727，基本不变；
- 结论：Terra 的 geometry 失效主要来自 conditional shift（同类别在不同 location 的背景、光照、相机视角不同），prior correction 无法根治；作为明确边界条件报告，不再调参。

---

## 9. 负结果与失败边界汇总

| 方向 | 结果 | 定位 |
|---|---|---|
| M3 注意力 | ResNet-50 有 10.6pp 差距，但 ViT-B 仅 2.9pp 且无 source→target 下降；检测框覆盖率 37.1% | 补充诊断 / 负结果 |
| M4 ATC | 合成 feature-noise 下 MAE 0.36–0.41；真实退化下 ATC-Entropy 0.057 | 条件性结论，不能泛化为“ATC 普遍过度自信” |
| M4 校准覆盖 | 无同族退化族 LOCO 下组合 0.039，但 noise 族 0.081；强噪声仍是边界 | 明确退化覆盖限制 |
| M5 主动采样 | PACS 1%/5% Random 最强；HDBSCAN 全预算低于 Random | 负结果；5% 修复结论以 Linear Probe 为主 |
| M2 类排序 | PACS 7 类 0.976；Office-Home 65 类 PD 0.227、Cosine 0.379；存在天花板效应 | 降级为风险类标记/粗粒度诊断 |
| Terra | 漂移检测成立，geometry 不稳定；oracle prior 仅 +3.3pp | 边界条件 |
| ADWIN | 短窗口 MMD 序列上 delta=0.002 检测率 0% | 负基线；更长流/调参另论 |

---

## 10. 项目价值评估与简历表述

### 10.1 价值判断

- 作为**课程大作业 / 简历作品集**：约 **8/10**。工程链路完整，跨 PACS/Office-Home/Terra 三数据集，包含真实退化基准、流式漂移压力测试、无同族校准、795 点几何专题、负结果审计与 Dashboard；可复现性好。
- 作为**研究论文**：约 **5/10**。主要贡献是系统实证审计与边界分析，而非新算法；若投论文还需第二外部数据集、更多 baseline 与更强方法创新。

### 10.2 简历 bullet（可直接改写）

- 构建 VisionDrift 视觉表征漂移诊断系统：覆盖漂移检测、类条件几何、注意力诊断、无标签性能估计与预算约束修复，基于 DINOv2 ViT-B/14 + 线性探针，在 PACS / Office-Home / TerraIncognita 上完成系统验证。
- 漂移检测在 PACS 20 个真实图像退化条件、Office-Home 9/9 运行与流式 abrupt/gradual/recovery 压力测试中保持 100% 检测且源域误报接近 0；无标签性能估计在严格留一退化族协议下 MAE 0.039、Office-Home kNN MAE 0.029。
- 5% 目标领域标签即可将 PACS 7 类任务准确率从 0.75 修复至 0.93–0.95；在 65 类 Office-Home 上揭示预算需求随类别数上升（25% 预算 Entropy 0.902 vs Random 0.880），并通过 795 点几何研究指出类级排序的外部边界（失败检测 AUROC 0.67–0.99）。

### 10.3 不能声称的内容

- pseudo PD 等于 oracle PD；
- PD_c 跨数据集精细排序每个类都有效；
- ATC 在视觉模型上普遍过度自信；
- M3 注意力是因果解释或 ViT-B 主模型存在明显前景→背景漂移；
- Terra 上 geometry 诊断有效；
- 所有数据集 5% 预算都能修复到 0.93+；
- 主动采样在低预算总是优于 Random。

---

## 11. 局限性

1. 主数据集仍以 PACS 为核心，外部验证目前只有 Office-Home 一个数据集；
2. 使用冻结 DINOv2 + Linear Probe，未与全量微调/LoRA/TTA 等强 baseline 系统对比；
3. 真实退化基准为图像级 corruption，非完整真实部署流；强噪声族仍是 M4 边界；
4. M1 流式协议在特征空间合成流，未做真实在线流系统部署；
5. PACS 只有 7 类，Office-Home 65 类存在 ceiling/并列值问题；
6. Terra 仅作为边界条件，未尝试 conditional-shift 方法（TTA/域不变训练）；
7. 模型选择与阈值调参基于有限 seeds（3 个），统计功效有限。

---

## 12. 复现指南

环境：Python 3.13.9，PyTorch 2.14.1+cu130，RTX 4060 Laptop 8GB；依赖见 `README.md`。

```powershell
cd "D:\视觉大作业"
.venv\Scripts\activate

# 主实验与 M1/M2
python scripts\run_pacs_mvp_multiseed.py

# M3
python scripts\run_attention_mvp.py
python scripts\run_gradcam_mvp.py
python scripts\run_gradcam_box_mvp.py
python scripts\run_gradcam_vitb.py

# M4 合成压力 / 真实退化 / LOCO
python scripts\run_estimation_mvp.py
python scripts\run_estimation_v2.py
python scripts\build_corruption_features.py
python scripts\run_corruption_benchmark.py
python scripts\run_estimation_v3.py

# M5
python scripts\run_adaptation_v2.py
python scripts\run_adaptation_v3.py

# Office-Home 外部验证
python scripts\build_office_home_features.py
python scripts\run_office_home_core.py
python scripts\run_office_home_adapt.py

# 几何专题
python scripts\analyze_office_home_geometry.py
python scripts\compare_geometry_metrics.py
python scripts\analyze_geometry_metrics.py

# M1 流式压力测试
python scripts\run_drift_protocol.py

# Dashboard 与最终自检
python scripts\build_final_assets.py
streamlit run src\dashboard\app.py
python scripts\audit_results.py
python scripts\check_dashboard_assets.py
```

---

## 13. 关键文档与产物索引

文档：

- `README.md`：项目总入口与运行说明
- `results/RESULTS.md`：完整实验记录
- `results/FINAL_AUDIT.md`：强结果 / 负结果 / 风险与最终表述
- `results/P0_FINAL_SUMMARY.md`、`results/P1_OPTIMIZATION_SUMMARY.md`、`results/VALUE_UPGRADE_SUMMARY.md`：阶段性收尾
- `results/geometry_study/FINDINGS.md`：几何专题
- `results/drift_protocol/FINDINGS.md`：M1 流式压力测试
- `results/estimation_v3/FINDINGS.md`：M4 无同族校准

表格与图：

- `results/tables/final_key_metrics.csv`：最终关键指标总表
- `results/tables/`：各模块最终表
- `results/figures/`：22 张最终图表副本
- `results/corruption_benchmark/`、`results/office_home/`、`results/office_home_adapt/`、`results/geometry_study/`、`results/drift_protocol/`、`results/estimation_v3/`：各实验完整输出

系统：

- `src/`：数据、特征、漂移、诊断、适配、Dashboard
- `scripts/`：全部实验与自检脚本
- `src/dashboard/app.py`：M6 Streamlit Dashboard
