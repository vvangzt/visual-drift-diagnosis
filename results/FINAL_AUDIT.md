# VisionDrift 实验收尾审计

> P0 收尾已完成：见 `results/P0_FINAL_SUMMARY.md`（主结论范围、per-class/person、backbone 标注、limitations、Dashboard 检查）。  
> P1 优化探索见 `results/P1_OPTIMIZATION_SUMMARY.md`：M3 检测框、M4 noisy-source 温度、M5 HDBSCAN 均为有限/负结果，未改变主结论。  
> 价值提升阶段见 `results/VALUE_UPGRADE_SUMMARY.md`：PACS 真实图像退化基准（20/20 条件）与 Office-Home 外部验证（65 类）；M1 强外推，M2 类排序在 65 类不泛化（余弦距离部分改善但仍中等），M4 真实退化组合估计 MAE 0.047、Office-Home kNN 0.029，M5 65 类需更大预算。

## 1. 总结论

项目主线在 **PACS 风格/协变量漂移** 上成立：

- Backbone: DINOv2 ViT-B/14 @336，L2，C=1
- 3 seeds：target accuracy **0.7526 ± 0.0004**，target macro-F1 **0.7504 ± 0.0011**
- geometry pseudo Spearman **0.9762 ± 0.0206**
- drift detection：delay=0，FPR=0

但必须把结论限定在 **covariate/style shift**。TerraIncognita 的 location shift 同时包含严重 label shift 与 conditional shift，geometry 诊断不稳定，是明确边界条件，不是可忽略的噪声。

## 2. 能写进简历/报告的核心结果

| 模块 | 结果 | 证据 |
|---|---|---|
| PACS 主结果 | target acc 0.7526，macro-F1 0.7504，pseudo Spearman 0.9762 | ViT-B/14 336 C=1，3 seeds |
| M1 漂移检测 | PACS 三目标域、PACS 20 个真实退化条件、Office-Home 3 目标域（9/9）均 delay=0/FPR=0；流式压力测试（abrupt/gradual/recovery × 3 窗口 × 2 数据集）阈值 k=7 检测/恢复率 100%，源域误报 ~0；ADWIN delta=0.002 检测率 0% | PACS/Office-Home/Terra + `results/drift_protocol/FINDINGS.md` |
| M2 表征几何 | PACS 7 类 PD_c 强（clean/corruption oracle 0.913/0.980）；Office-Home 65 类 PD 仅 0.227/0.146、Cosine 0.379/0.267；失败检测 AUROC（drop≥0.1）PACS 0.95–0.99、Office-Home Cosine 0.67–0.74 | `results/geometry_study/FINDINGS.md` |
| M3 注意力诊断 | ResNet-50：source A_center 0.628→0.526，correct 0.598 vs incorrect 0.492；ViT-B 主模型仅 correct 0.415 vs incorrect 0.386，无 source→target 下降 | ResNet-50 Grad-CAM + ViT-B 对照 |
| M4 性能估计 | 合成 feature-noise：ATC MAE 0.36–0.41，kNN 0.0603；Office-Home：kNN 0.0294 vs ATC 0.11–0.14；PACS 真实退化同族 pooled：avg 0.0472；无同族 LOCO：avg(ATC-Entropy, kNN-aug) **0.0390**（ATC-Entropy 0.0572） | PACS/Office-Home × severity + `results/estimation_v3/FINDINGS.md` |
| M5 预算修复 | PACS 7 类 5% target acc 0.93–0.95；Office-Home 65 类 5% 约 0.84、25% entropy 0.902（random 0.880）；source drop ≤0.3pp | Linear Probe，3 seeds |
| M6 系统 | Streamlit Dashboard 可启动，接入 M1–M5/Terra | `src/dashboard/app.py` |

## 3. 哪些结果是“强”的，哪些只是“启发式/负结果”

### 强结果

- PACS ViT-B/14 主结果（3 seeds 方差很小）；
- M1 漂移检测：PACS 三目标域、PACS 20 个真实退化条件、Office-Home 3 目标域（9/9）均 delay=0/FPR=0；流式压力测试（abrupt/gradual/recovery × 3 窗口 × 2 数据集）阈值 k=7 检测/恢复率 100%，源域误报接近 0（abrupt mean 142 样本、gradual 50% 混合点后 mean 142 样本）；ADWIN delta=0.002 在短窗口序列检测率 0%；Terra 也成立，是目前跨数据集最稳的模块；
- M2 geometry 在 PACS cartoon / 真实退化上的排序能力（PACS 7 类 pseudo Spearman 0.89–1.00；但 Office-Home 65 类不成立，见下）；
- M4 性能估计：Office-Home 外部验证 kNN MAE 0.0294（ATC 0.11–0.14）；PACS 真实退化同族 pooled：avg(ATC-Entropy, kNN-corr) MAE 0.0472，ATC-Entropy 0.0572，kNN-corr 0.0652；严格留一退化族 LOCO：avg(ATC-Entropy, kNN-aug-loco) MAE **0.0390**（优于 ATC-Entropy 0.0572；noise 族 0.081 仍是边界）；
- M4 的合成 feature-noise 负结果：真 accuracy 下降时 ATC 估计反而上升（MAE 0.36–0.41），是清晰的 stress-test 边界；
- M5 Linear Probe 修复能力：PACS 7 类 5% 恢复到 0.93–0.95；Office-Home 65 类 25% entropy 达到 0.902（random 0.880），source retention 均很好。

### 需要谨慎表述的结果

- **M3 Grad-CAM**：A_center 是中心 50% 区域 proxy，不是真实 object mask；ResNet-50 target acc 只有 0.324，是弱 baseline。结论应写成“中心/前景注意力下降与错误相关”，不要写成严格因果。
- **M3 ViT-B 主模型对照 P1**：ViT-B + Linear Probe Grad-CAM 上 source→target A_center 反而 0.375→0.409；target correct vs incorrect 仅 0.415 vs 0.386（2.9pp；非 person 5.9pp）。ResNet-50 的 10.6pp 注意力下降不能外推到主模型；M3 只能作为诊断补充/limitation。
- **M3 检测框 P1**：COCO Faster R-CNN 在 cartoon 覆盖率仅 37.1%，A_box correct/incorrect 只差 1.1pp；检测框目前不能替代 center proxy。
- **M2 类排序不泛化，但失效率标记有效**：统一几何专题（795 点）显示 PACS clean/corruption 上 PD_c oracle 0.913/0.980、pseudo 0.862/0.955；Office-Home 65 类 PD 仅 0.227/0.146、Cosine 0.379/0.267（去零 drop 类后 Cosine oracle 0.541/pseudo 0.437，仍中等）。机制上 PD 靠源域类内散度归一化：PACS 上 source_intra 与 acc_drop 负相关（-0.53/-0.58），Office-Home 上无关（0.069），故 Cosine 在 Office-Home 更好。失败检测 AUROC（acc_drop≥0.1）：PACS PD/MMD 0.95–0.99，Office-Home Cosine 0.67–0.74，明显高于排序相关。结论：M2 主用途是风险类标记/粗粒度域偏移诊断，不能声称细粒度类排序跨数据集通用。
- **M4 kNN**：MAE 最低，但在高准确率域会系统性低估（cartoon 0.581 vs true 0.753；art 0.605 vs 0.762；sketch 0.673 vs 0.792）。Office-Home 外部验证 MAE 0.0294 优于 ATC；PACS 真实退化下原 kNN-synth MAE 0.164，源域退化校准后 pooled kNN 0.0652 且把 clean target 0.584→0.788；但 LOCO 排除目标退化族后 MAE 退化到 0.087，强噪声下仍会高估。应报告低估偏差与校准覆盖边界。
- **M4 noisy-source 温度 P1**：T 从 1.122 升到 3.232，MAE 0.4107→0.3635，仍远差于 kNN 0.0603；是有限缓解，不是解决方案。
- **M4 ATC 边界**：合成 feature-noise 压力测试下严重过度自信（MAE 0.36–0.41）；真实图像退化下 ATC-Entropy MAE 0.0572，与校准 kNN 的简单平均 MAE 0.0472 最好，强噪声下 ATC 会低估（noise9 true 0.383 → 0.232）。不能写成“ATC 普遍过度自信”。
- **M5 slice-aware**：1%/5% 预算下没有超过 random；10% 略优（0.9639 vs 0.9608）。不能声称 slice-aware 在低预算稳定优于 random。
- **M5 HDBSCAN P1**：PCA-32 下塌缩为 2 簇，UMAP-8 下 5–6 簇但各预算都低于 random（5% 0.913 vs 0.949）；HDBSCAN 方向为负结果。
- **M5 entropy**：1% 预算负恢复，说明低预算下不确定性采样会过采样难/噪声样本。
- **DINOv2 Attention Rollout**：即使加 discard 仍偏弥散，只作为 supplementary，不作为 M3 主证据。
- **TerraIncognita**：label shift + conditional shift 下 geometry 不稳定；应作为边界条件/负结果，不要作为主成功案例。

## 4. 重大问题 / 风险审计

| 问题 | 证据 | 严重度 | 影响 | 建议 |
|---|---|---|---|---|
| M3 中心 mask 是前景 proxy | source A_center 0.628、target 0.526；Faster R-CNN 框覆盖率 cartoon 37.1%，A_box 差异仅 1.1pp | 中 | 老师可能质疑“前景”定义；检测框未能替代 | 已测检测框；下一步只能换 GroundingDINO/SAM 或 ViT-B saliency |
| M3 baseline 较弱 / 主模型复现弱 | ResNet-50 target acc 0.324、A_center 差 10.6pp；ViT-B 主模型 Grad-CAM 差 2.9pp（非 person 5.9pp）且 source→target 未下降 | 高 | 注意力结论不能外推到主模型，不能作为核心因果证据 | 明确 M3 是 ResNet baseline 诊断；报告把 M3 降级为补充/limitation，主贡献放在 M1/M2/M4/M5 |
| M2 类排序不成立（外部） | Office-Home 65 类 Spearman 0.15–0.29 vs PACS 7 类 0.976；PACS 高值由 person 极端类驱动 | 高 | 不能宣称几何排序通用；核心贡献削弱 | 把 M2 改为“粗粒度域偏移/塌缩类诊断”，明确 65 类负结果 |
| M4 校准用了合成 feature noise | 原 M4 severity=0/0.1/0.2/0.3 + source noise calibration；真实退化下 ATC-Entropy 0.057、同族 pooled 组合 0.047；无同族 LOCO 组合 0.039（noise 族 0.081 仍弱） | 中 | 原 ATC 过度自信结论不能泛化到真实图像退化；LOCO 下 noise 强退化仍是边界 | 报告中区分 synthetic feature-noise、同族 pooled 与 LOCO 三种协议；已补 20 条件真实退化基准和 LOCO 实验 |
| M4 temperature scaling 在干净源域拟合 | T=1.122，合成噪声下仍过度自信；noisy-source T=3.232 后 MAE 0.3635；真实退化下 ATC-Entropy 0.057，kNN-corr 0.065，组合 0.047 | 低 | 校准方法依赖 OOD 类型 | 保留为条件性结论；补退化覆盖边界 |
| M5 slice-aware 是 KMeans 聚类 | 已补 HDBSCAN：PCA 塌缩为 2 簇、UMAP 5–6 簇但全预算低于 random | 中 | “slice-aware”命名偏强 | 改称 cluster-aware；不再把 HDBSCAN 作为优化点 |
| M5 random 强基线 | 1%/5% random 最好 | 中 | 主动学习贡献不成立 | 诚实报告；但 Office-Home 65 类 25% 下 entropy 0.902 vs random 0.880，说明大预算/多类时主动学习仍有价值 |
| M5 source retention 接近饱和 | source val 0.997，drop ≤0.3pp | 低 | retention 指标不敏感 | 补 source corruption/更难 source val |
| PACS person 类塌缩 | ViT-B person target acc ≈ 0.005 | 中 | 拉低 overall/macro-F1 | per-class 报告；说明是风格/构图 mismatch |
| PACS 三目标域 backbone 混用风险 | ViT-S 的 resolution/L2 表与 ViT-B 主表不同 | 低 | 容易被误读 | 所有表标注 backbone；主表只放 ViT-B |
| 特征缓存行序影响复现 | split 在缓存顺序上做 | 低 | 重新提特征可能改变 split | 后续给 cache 加 image_id；当前 cache 固定 |
| Terra label shift | TV 0.47–0.58；oracle prior 只 +3.3pp acc | 高（若声称真实部署） | geometry 结论不能推广 | 写成边界条件；不要继续调参 |

未发现数据泄漏：

- M5 的 target 被划为 pool/test，选样只从 pool 取，test 独立评估；
- M4 目标域标签只用于计算 true accuracy，不参与校准；
- M3 用预测类别做 Grad-CAM，真实标签只用于统计正确/错误；
- Terra source/target 按 location 互斥。

## 5. 优化点优先级

### P0（收尾必须做）

1. 报告主结论时明确限定：**PACS 风格/协变量漂移**；Terra 是边界条件。
2. 报告中放 per-class 结果，避免 only overall accuracy；说明 person 类塌缩。
3. 标注 backbone：主表 ViT-B/14；ViT-S 的 resolution/L2/attention/Terra 表明确标注。
4. 在 Dashboard 中确认 M3/M4/M5/Terra 图加载正常。
5. 写清楚 M3 的 center proxy 和 M4 的 synthetic noise 是 limitation。

### P1（已完成可行性探索）

1. M3：检测框已测（`run_gradcam_box_mvp.py`）→ 覆盖率 37.1%、A_box 差异弱，不可行；ViT-B Grad-CAM 已测（`run_gradcam_vitb.py`）→ 无 source→target 下降、correct/incorrect 仅差 2.9pp；剩余可选项 GroundingDINO/SAM，但 M3 不再作为核心贡献。
2. M4：noisy-source temperature 已测（`run_estimation_v2.py`）→ MAE 0.411→0.364，有限缓解；剩余可选项 kNN bias correction、更真实 OOD 校准集。
3. M5：HDBSCAN slice 已测（`run_adaptation_v3.py`）→ PCA 塌缩、UMAP 后可分簇但低于 random，停止该方向；可保留 random 强基线结论。
4. 可选：补 1 个 compact 的最终结果表（主表 + 负结果表 + limitations）。

### P2（不建议现在做）

- Terra 的 conditional-shift 方法（TTA/域不变训练）：工作量大，超出当前收尾范围；
- iWildCam 全量扩展；
- 大规模 LoRA/多 backbone 扩展。

## 6. 建议的最终表述

可以写：

> 在 PACS 风格漂移上，ViT-B/14 + threshold k=7 达到 target acc 0.7526、macro-F1 0.7504；M1 漂移检测在 PACS、Office-Home 及真实退化条件下均稳定（delay=0/FPR=0），并在 abrupt/gradual/recovery 流式压力测试中保持 100% 检测/恢复、源域误报接近 0（k=7；ADWIN delta=0.002 在短窗口序列检测率 0%）。M2 的 PD_c 在 PACS 7 类上与 accuracy drop 的 Spearman 达 0.976，并在真实退化下保持 0.89–1.00，但在 Office-Home 65 类上只有 0.15–0.29，说明它更适合粗粒度域偏移/明显塌缩类诊断，而非通用类排序。M4 在合成 feature-noise 下显示 ATC 严重过度自信（MAE 0.36–0.41），而真实图像退化下 ATC-Entropy（MAE 0.057）与源域退化校准的 kNN（0.065）均可用；同族 pooled 平均为 0.047，严格留一退化族（LOCO）下 `avg(ATC-Entropy, kNN-aug-loco)` 进一步降到 0.039（noise 族仍为 0.081 的边界）；Office-Home 外部验证 kNN MAE 0.029 最优。M5 在 PACS 7 类 5% 预算即可恢复到 0.93–0.95；Office-Home 65 类需要 25% 预算，entropy 达到 0.902（random 0.880）。TerraIncognita 暴露 label shift + conditional shift 边界：漂移检测成立，但 geometry 诊断不稳定。

不要写：

- “pseudo PD 等于 oracle PD”；
- “PD_c 能在跨数据集的每个类上稳定排序失效”；
- “temperature scaling 解决了 OOD 过度自信”；
- “ATC 在视觉模型上普遍过度自信”（真实退化下 ATC 可以最好）；
- “slice-aware / HDBSCAN 显著优于 random”；
- “Terra 上 geometry 诊断有效”；
- “M3 注意力是因果解释”或“ViT-B 主模型有明显前景→背景漂移”；
- “所有数据集 5% 预算都能修复到 0.93+”。

## 7. 复现入口

```powershell
cd "D:\视觉大作业"
.venv\Scripts\activate
python scripts\run_pacs_mvp_multiseed.py
python scripts\run_attention_mvp.py
python scripts\run_gradcam_mvp.py
python scripts\run_gradcam_box_mvp.py
python scripts\run_gradcam_vitb.py
python scripts\run_estimation_mvp.py
python scripts\run_estimation_v2.py
python scripts\run_adaptation_v2.py
python scripts\run_adaptation_v3.py
python scripts\build_corruption_features.py
python scripts\run_corruption_benchmark.py
python scripts\build_office_home_features.py
python scripts\run_office_home_core.py
python scripts\run_office_home_adapt.py
python scripts\analyze_office_home_geometry.py
python scripts\compare_geometry_metrics.py
python scripts\analyze_geometry_metrics.py
python scripts\run_drift_protocol.py
python scripts\run_estimation_v3.py
streamlit run src\dashboard\app.py
```

审计脚本：`scripts/audit_results.py`。

价值提升阶段已完成：PACS 真实退化 20/20 条件、Office-Home M1/M2/M4/M5 与几何诊断全部完成；当前无暂停任务。

