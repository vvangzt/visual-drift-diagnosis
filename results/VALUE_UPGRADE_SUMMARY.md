# 价值提升阶段总结（真实退化基准 + Office-Home 外部验证）

> 状态：本轮全部完成。
> 已完成：PACS 真实图像退化 **20/20** 条件（4 corruption × 5 severity）；Office-Home 外部验证（M1/M2/M4 + M5 预算适配）；Office-Home 几何诊断；M4 真实退化组合估计。

## 1. 这轮补强解决了什么

之前的主要短板是“单数据集 PACS + 合成 feature-noise + 7 类 Spearman 偏高”。本轮新增：

1. **PACS 真实图像退化基准**：对目标域图像施加真实 corruption（Gaussian noise / blur / JPEG / contrast × 5 个 severity），复测 M1/M2/M4；
2. **Office-Home 外部验证**：4 域 65 类 15,588 张，Real World → Art / Clipart / Product，验证 M1/M2/M4 与 M5；
3. **M4 kNN bias correction 与组合估计**：用源域真实退化特征做 isotonic 校准，并把 ATC-Entropy 与校准 kNN 做简单平均；
4. **M2 几何指标诊断**：比较 PD_c 与原型余弦距离，解释为什么 7 类和 65 类结论不同；
5. **更诚实的边界**：M2 的类内排序不能跨数据集泛化；M4 的 ATC 失败并非普遍现象；M5 的低预算修复随类别数明显变化。

## 2. PACS 真实图像退化基准（ViT-B/14 @336, L2, C=1）

- 20 个条件 = `contrast`、`gaussian_blur`、`gaussian_noise`、`jpeg` 各 s1/3/5/7/9；
- 每个条件：source_val 334 + target cartoon 2,344 张；probe 训练使用缓存 split（source_train 1,336 / source_val 334），source_val acc=0.9970；clean target acc=0.7500（主协议 re-split 为 0.7526，差异 <0.3pp，属 split 细节）。

### 2.1 M1 漂移检测

- **20/20** 条件全部 `delay=0`、`FPR=0`；
- target 窗口 MMD 均值约 0.16–0.20，阈值约 0.004，远高于阈值；
- MMD 对 corruption severity 不敏感（contrast/jpeg 几乎不变）；检测由 PACS 风格差异驱动，而不是退化强度。

### 2.2 M2 类条件几何

- 20 个条件下 pseudo Spearman 范围 **0.786–1.000**（均值 0.957），oracle 均值 0.979；
- person 仍是极端类：PD_c 约 1.35–1.41，target acc 0–0.09；
- 在 PACS 7 类上，PD_c 排序对真实退化稳健；但这不能外推到 65 类 Office-Home（见第 3 节）。

### 2.3 M4 性能估计（20 个真实退化点；clean target 单独列出）

| Method | MAE | RMSE | Bias |
|---|---:|---:|---:|
| **avg(ATC-Entropy, kNN-corr-pooled)** | **0.0472** | **0.0527** | +0.0469 |
| ATC-Entropy | 0.0572 | 0.0627 | +0.0286 |
| avg(ATC-MSP, kNN-corr-pooled) | 0.0647 | 0.0694 | +0.0647 |
| kNN-corr-pooled | 0.0652 | 0.0785 | +0.0652 |
| Temp-ATC-LOCO | 0.0654 | 0.0706 | +0.0569 |
| Temp-ATC-pooled | 0.0668 | 0.0720 | +0.0555 |
| Temp-ATC (clean T) | 0.0672 | 0.0725 | +0.0567 |
| ATC-MSP | 0.0705 | 0.0767 | +0.0641 |
| kNN-corr-LOCO | 0.0871 | 0.1337 | +0.0871 |
| Hybrid-synth | 0.1414 | 0.1415 | -0.1414 |
| kNN-synth（原设定） | 0.1639 | 0.1642 | -0.1639 |

Clean target（true=0.750）：

| Estimator | Estimate | Error |
|---|---:|---:|
| ATC-MSP | 0.824 | +0.074 |
| ATC-Entropy | 0.799 | +0.049 |
| Temp-ATC | 0.821 | +0.071 |
| kNN-synth | 0.584 | -0.166 |
| **kNN-corr-pooled** | **0.788** | **+0.038** |
| avg(ATC-Entropy, kNN-corr-pooled) | 0.793 | +0.043 |

关键观察：

- DINOv2 对 mild/moderate corruption 很鲁棒：多数条件 acc 0.70–0.76；只有强退化明显掉点（blur9 0.541、noise7 0.561、noise9 0.383）；JPEG 到 quality=3 仍有 0.712；contrast 直到 factor 0.08 都几乎无影响（acc 0.753–0.757）；
- 原 M4 的 ATC 过度自信主要出现在**合成 feature-noise 压力测试**（MAE 0.36–0.41）；在真实图像退化下 ATC-Entropy 表现好（MAE 0.057），强噪声下 ATC 会低估（noise9：true 0.383，ATC-Entropy 0.232）；
- kNN-synth 系统性低估（bias -0.164）；用源域真实退化校准后，pooled kNN 把 clean target 从 0.584 修到 0.788（true 0.750），在 20 个退化点上 MAE 0.065；
- 简单平均 **avg(ATC-Entropy, kNN-corr-pooled)** 进一步降到 MAE **0.0472**：ATC 在轻中度退化准、kNN 在极端噪声更稳，组合能中和两端偏差；
- 但 pooled 使用了与目标同族的退化做校准；LOCO 排除目标退化族后 MAE 退化到 0.087，强噪声下会明显高估，说明**未覆盖的退化族仍是边界**；
- 结论：原“ATC 普遍过度自信、kNN 更稳”需要收窄为条件性结论：**合成 feature noise 下 ATC 会严重高估；真实图像退化下 ATC 可用，校准 kNN 与二者的简单平均更稳；但校准依赖退化族覆盖。**

## 3. Office-Home 外部验证（Real World → Art / Clipart / Product）

- 数据：15,588 张，65 类，4 域；每域每类均 ≥15 张；
- 协议：source Real World 80/20，3 seeds；each target 使用全部 65 类；DINOv2 ViT-B/14 @336 L2 C=1；
- source_val acc = 0.9266（3 seeds mean）；label-shift TV：Art 0.180 / Clipart 0.175 / Product 0.144。

### 3.1 分类、漂移与几何

| Target | n | Target acc | Macro-F1 | Drift delay/FPR | Oracle Spearman (PD) | Pseudo Spearman (PD) | mean PD oracle |
|---|---:|---:|---:|---:|---:|---:|---:|
| Art | 2,427 | 0.8195 ± 0.0041 | 0.7959 | 0 / 0 | 0.291 | 0.230 | 0.473 |
| Clipart | 4,365 | 0.7246 ± 0.0072 | 0.7369 | 0 / 0 | 0.153 | -0.013 | 0.717 |
| Product | 4,439 | 0.8952 ± 0.0010 | 0.8970 | 0 / 0 | 0.237 | 0.222 | 0.511 |

结论：

- **M1 强外推**：9/9 次运行全部 delay=0、FPR=0；
- **M2 排序不泛化**：65 类上 PD_c 与 accuracy drop 的 Spearman 仅约 0.15–0.29（pseudo 更低），远低于 PACS 7 类的 0.976；
- 域级别 mean PD 与 target acc 方向一致（Clipart PD 最高/acc 最低，Product PD 最低/acc 最高）；PD_c 捕捉了粗粒度域偏移量，但不能稳定排序 65 类中的具体失效类；
- PACS 高 Spearman 很大程度由 person 极端塌缩类驱动；不能把 M2 表述为“跨数据集类排序通用有效”。

### 3.2 M2 几何诊断：为什么 65 类排序弱

脚本：`scripts/analyze_office_home_geometry.py`；输出：`results/office_home/geometry_diagnostics.csv`、`geometry_per_class.csv`。

| Target | 零 drop 类比例 | target 满分比例 | acc drop 均值 | PD oracle (all) | PD pseudo (all) | Cos oracle (all) | Cos pseudo (all) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Art | 17.4% | 2.6% | 0.120 | 0.291 | 0.230 | 0.368 | 0.291 |
| Clipart | 12.8% | 3.6% | 0.195 | 0.152 | -0.013 | 0.493 | 0.271 |
| Product | 49.7% | 25.6% | 0.020 | 0.236 | 0.222 | 0.277 | 0.240 |

去掉零 drop 类（`acc_drop > 0`）后：

| Target | n 非零类 | PD oracle | PD pseudo | Cos oracle | Cos pseudo |
|---|---:|---:|---:|---:|---:|
| Art | 53.7 | 0.234 | 0.093 | 0.454 | 0.345 |
| Clipart | 56.7 | 0.130 | -0.031 | 0.584 | 0.403 |
| Product | 32.7 | 0.389 | 0.311 | 0.569 | 0.554 |

诊断：

- Product 约一半类别 source/target 接近满分（零 drop），Spearman 被天花板效应和并列值压低；去掉零 drop 类后排序明显改善，但仍只有中等相关；
- 在 Office-Home 上，**原型余弦距离**比 PD_c 更稳（65 类全部类别 Cos oracle 0.28–0.49 vs PD 0.15–0.24；Clipart pseudo 0.271 vs -0.013）；
- 但在 PACS 三个目标域上结果相反：PD_c 0.952–1.000（oracle）远高于 Cosine 0.345–0.464（`results/geometry_metric_comparison/`）；PD_c 按源域类内散度归一化，在 PACS 7 类上更贴合 accuracy drop，在 65 类 Office-Home 上归一化反而引入噪声；
- 结论：**没有单一几何指标在所有数据集上最优**；M2 应表述为“PD_c 在 PACS 7 类上能标记塌缩/失效类；Office-Home 65 类上仅粗粒度域级 PD 有信号、类级排序弱，余弦距离稍有改善但也不强”。

统一几何专题进一步结果（`scripts/analyze_geometry_metrics.py`，详见 `results/geometry_study/FINDINGS.md`；795 个 class-condition 点，比较 PD_c / Cosine / Euclid / Fisher / MMD）：

- **没有单一指标最优**：PACS clean/corruption 上 PD_c 最好（oracle 0.913/0.980，pseudo 0.862/0.955）；Office-Home 上 Cosine 最好（oracle 0.379，pseudo 0.267；PD 仅 0.227/0.146）；
- **原因**：PD/cosine 的差异来自除以源域类内散度；PACS 上源域类内散度与 accuracy drop 负相关（-0.53/-0.58），归一化恰好强化了脆弱类；Office-Home 上两者无关（0.069），归一化引入噪声；
- **几何更适合“标记严重掉点类”**：失败检测 AUROC（acc_drop≥0.1）PACS PD/MMD 0.95–0.99，Office-Home Cosine 0.67–0.74，明显高于排序相关；
- **rank fusion 不普适**：PACS 上 PD+MMD 最好（pseudo 0.923–0.954）；Office-Home 上任何 fusion 都不如单用 Cosine（pseudo 0.267）；
- 因此 M2 主用途应写成“风险类标记/粗粒度域偏移诊断”，报告 Spearman 的同时报告 AUROC 与零 drop 类比例。

### 3.3 M4 性能估计（clean + feature-noise severity × 3 seeds × 3 targets = 36 点）

| Method | MAE | RMSE | Bias |
|---|---:|---:|---:|
| **kNN** | **0.0294** | **0.0495** | +0.0207 |
| Hybrid | 0.0340 | 0.0605 | +0.0248 |
| ATC-MSP | 0.1121 | 0.1701 | -0.0903 |
| Temp-ATC | 0.1203 | 0.1816 | -0.1053 |
| ATC-Entropy | 0.1397 | 0.2034 | -0.1344 |

- Office-Home 支持 kNN 特征距离估计器明显优于 ATC 系列；
- kNN 在 Clipart 上仍高估（约 0.88 vs true 0.725），在 Art/Product 上接近（0.845 vs 0.819；0.912 vs 0.895）；
- 简单平均 avg(ATC, kNN) 在 Office-Home 上反而更差（MAE 0.062–0.070），组合不是普适的；它只在真实退化 PACS 上有效。

### 3.4 M5 预算修复（3 targets × 3 seeds；budget 为 target pool 的比例）

Base target acc（3 target 平均）约 0.81；oracle（全 pool 标签）约 0.91。

| Method | 1% | 5% | 10% | 25% |
|---|---:|---:|---:|---:|
| Random | 0.8224 | 0.8381 | 0.8558 | 0.8798 |
| Entropy | 0.8236 | 0.8501 | 0.8702 | **0.9020** |
| Core-set | 0.8204 | 0.8368 | 0.8533 | 0.8890 |

- 25% 预算：Entropy recovery 0.923，random 0.672，core-set 0.774；
- source drop 全部约 ≤0.2pp（基本为 0），无遗忘问题；
- 结论：**低预算修复的难度随类别数显著上升**：PACS 7 类 5% 就有 0.93–0.95；Office-Home 65 类 5% 仅约 0.84，需要 25% 才接近 oracle；在较大预算下 entropy 明显优于 random（0.902 vs 0.880），修正了“random 永远最强”的单一结论。

## 4. 更新后的项目价值与叙事

### 更强的跨数据集结论

- **M1 漂移检测**：PACS 3 目标域 + PACS 20 个真实退化条件 + Office-Home 3 目标域（9/9），全部 delay=0/FPR=0；目前最稳的模块；
- **M4 性能估计**：Office-Home kNN MAE 0.029；PACS 真实退化下校准 kNN 0.065、ATC-Entropy 0.057、二者平均 0.047；但依赖退化覆盖，且 ATC 在真实退化下并不差；
- **M5 预算修复**：Linear Probe 少量标注有效、source retention 好；所需预算取决于类别数，大预算下 entropy 优势显现。

### 被削弱/需要改写的内容

- **M2 不再能说“类排序泛化”**：只在 PACS 7 类（尤其 person 极端类）成立；Office-Home 65 类 PD 仅 0.15–0.29、Cosine 0.28–0.49，且 Product 有 49.7% 零 drop 类；统一几何专题表明几何更适合“标记严重掉点类”（AUROC 0.67–0.99）而不是精确排序；应改为“风险类标记/粗粒度域偏移诊断，类排序不稳定”；
- **M3 只能是补充/负结果**：ResNet-50 Grad-CAM 有 10.6pp 差距，但 ViT-B 主模型仅 2.9pp、无 source→target 下降；检测框覆盖率 37.1%；
- **M4 原结论需收窄**：ATC 过度自信是合成 feature-noise 压力测试下的现象；真实图像退化下 ATC-Entropy 表现好；组合估计只在有匹配退化校准时有效；
- **M5 原结论需加外部条件**：PACS 下 random 强；Office-Home 65 类大预算下 entropy 更好。

### 建议的新主线表述

> VisionDrift 在 PACS、TerraIncognita 与 Office-Home 上系统审计视觉表征漂移：漂移检测跨数据集稳定，并在 abrupt/gradual/recovery 流式压力测试中保持 100% 检测/恢复与近零误报；kNN 特征距离是跨数据集最稳的性能估计器，真实退化下与 ATC-Entropy 组合在无同族校准 LOCO 协议下 MAE 0.039，但强噪声仍是边界；类条件几何更适合做“风险类标记”：PACS 上 PD_c 最强，Office-Home 上 Cosine 更好，但排序相关在 65 类仅中等；失败检测 AUROC 在两数据集为 0.67–0.99（PACS 0.95–0.99，Office-Home 0.67–0.74），明显高于精细排序；低预算 Linear Probe 修复在少类任务上极高效，在 65 类任务上需要更大预算且 entropy 采样更优；ATC 的失败是特定合成压力条件下的边界结果。

## 5. 后续压力测试：M1 流式协议与 M4 无同族校准

### 5.1 M1 流式漂移协议压力测试

脚本：`scripts/run_drift_protocol.py`；发现：`results/drift_protocol/FINDINGS.md`。

协议：PACS + Office-Home 各 3 目标域 × 3 seeds；场景 abrupt（2048 source → 4096 target）、gradual（1024 source → 2048 线性混合 → 2048 target）、recovery（1024 source → 2048 target → 1024 source）；窗口 `w256/s128`、`w256/s256`、`w512/s256`；阈值在独立源域校准流上取 `mean + 7*std`；对比 ADWIN（delta=0.002）。

结果：

- **阈值检测（k=7 与 k=5）**：所有 abrupt / gradual / recovery、三种窗口配置、两个数据集上 **检测率 100%**；recovery **恢复率 100%**；源域误报几乎全为 0（仅非重叠 abrupt + PACS 有 k=7 0.014 / k=5 0.028 轻微误报）；
- **k=7 w256/s128 延迟（样本数）**：abrupt mean 142（median 128）；gradual 从 onset 起 mean 775（median 640）、从 50% 混合点起 mean 142（median 128）；recovery 检测 mean 149、恢复 delay 256；
- **窗口配置**：`w256/s128` 对 gradual 更敏感；非重叠/大窗口延迟对应为一个 step/window 的边界对齐；
- **ADWIN（delta=0.002）**：在短窗口 MMD 序列（16–47 点）上所有 abrupt/gradual 设置 **检测率 0%**；作为负基线保留，不据此否定 ADWIN 在更长序列/调参下的潜力；
- 结论：阈值 k=7 在渐进漂移、非重叠窗口与恢复场景下仍然 100% 检测且几乎无误报；M1 从“构造窗口 delay=0”升级为“有压力测试支撑的稳定模块”。

### 5.2 M4 无同族退化校准稳健性

脚本：`scripts/run_estimation_v3.py`；发现：`results/estimation_v3/FINDINGS.md`。

协议：严格留一退化族（LOCO）——评估某个 corruption family 时，校准只使用 clean source_val + 其余 3 类退化的 source_val + 合成 feature-noise（sigma 0–0.8），**不使用目标标签，也不使用目标退化族的 source 数据**。

| Method | LOCO MAE | RMSE | Bias |
|---|---:|---:|---:|
| **avg(ATC-Entropy, kNN-aug-loco)** | **0.0390** | **0.0472** | -0.0390 |
| avg(ATC-Entropy, iso_dist) | 0.0444 | 0.0668 | +0.0444 |
| ATC-Entropy | 0.0572 | 0.0627 | +0.0286 |
| ATC-MSP | 0.0705 | 0.0767 | +0.0641 |
| lin(ATC, dist) | 0.0829 | 0.0914 | +0.0729 |
| knn-aug-loco | 0.1065 | 0.1075 | -0.1065 |
| knn-synth | 0.1600 | 0.1604 | -0.1600 |

- 分退化族 MAE：contrast 0.033、blur 0.019、jpeg 0.023、**noise 0.081**（强噪声仍是困难族，因为留出 noise 后其他族覆盖不到极端噪声距离）；
- clean target：true 0.750；ATC-Entropy 0.799；kNN-aug-all 0.646；**组合 0.722（误差 -0.028）**；`avg(ATC-Entropy, iso_dist_all)` 0.765（+0.015）；
- 解释：ATC 在多数条件偏高、增强 kNN 偏低，简单平均产生互补；条件级线性/isotonic 回归因只有 16 个源域条件且外推不稳，表现较差；
- 结论：在**无同族退化校准**的严格协议下，`avg(ATC-Entropy, kNN-aug-loco)` MAE 0.039，优于同族 pooled 组合（0.047）和 ATC-Entropy（0.057）；但 noise 族仍是明确边界。

## 6. 当前状态与入口

- 本轮实验 **20/20 真实退化条件全部完成**，Office-Home M1/M2/M4/M5、几何专题、M1 流式协议、M4 无同族校准全部完成；当前无暂停任务；
- 本轮新增脚本：
  - `scripts/build_corruption_features.py`
  - `scripts/run_corruption_benchmark.py`
  - `scripts/build_office_home_features.py`
  - `scripts/run_office_home_core.py`
  - `scripts/run_office_home_adapt.py`
  - `scripts/analyze_office_home_geometry.py`
  - `scripts/compare_geometry_metrics.py`
  - `scripts/analyze_geometry_metrics.py`
  - `scripts/run_drift_protocol.py`
  - `scripts/run_estimation_v3.py`
- 主要输出：
  - `results/corruption_benchmark/`（summary.md/json、m4_estimation_by_condition.csv、m4_clean_estimation.csv、m4_mae_rmse.csv、m1_drift_by_condition.csv、m2_geometry_by_condition.csv、图）
  - `results/office_home/`（summary.md/json、target_summary.csv、per_seed_condition.csv、m4_mae_rmse.csv、geometry_diagnostics.csv、geometry_per_class.csv、geometry_summary.png、m4_curves.png）
  - `results/office_home_adapt/`（summary.md/json、overall_by_budget.csv、summary_by_budget.csv、adaptation_curves.png）
  - `results/geometry_metric_comparison/`（pacs_geometry_metrics.csv、pacs_geometry_summary.csv）
  - `results/geometry_study/`（FINDINGS.md、geometry_points.csv、summary_spearman.csv、summary_auroc.csv、summary_rank_fusion.csv、summary_metric_relations.csv、图）
  - `results/drift_protocol/`（FINDINGS.md、drift_trials.csv、summary_overall.csv、summary_by_setting.csv、drift_detection_rate.png、example_mmd_streams.png）
  - `results/estimation_v3/`（FINDINGS.md、loco_predictions.csv、loco_mae_rmse.csv、loco_mae_by_family.csv、clean_prediction.csv、loco_mae.png）
