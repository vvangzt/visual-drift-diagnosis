# P1 优化方向探索总结

> 目标：验证 M3/M4/M5 的可优化空间，判断哪些方向值得继续、哪些应停止。
> 结论先行：四项 P1 探索均未改变主结论；当前主结果仍由 P0 设定支撑。

## 1. M3：检测框替代中心 mask

脚本：`scripts/run_gradcam_box_mvp.py`  
输出：`results/gradcam_box_mvp/`

- 检测器：Faster R-CNN ResNet-50 FPN v2（COCO 权重，score > 0.5）
- 分类器：ResNet-50 Grad-CAM，source val acc = 0.9940

| Group | n | A_center | A_box | Entropy | Box 覆盖率 |
|---|---:|---:|---:|---:|---:|
| source photo | 105 | 0.617 | 0.325 | 0.934 | 0.638 |
| target cartoon | 210 | 0.510 | 0.380 | 0.947 | 0.371 |
| target correct | 56 | 0.593 | 0.388 | 0.930 | 0.429 |
| target incorrect | 154 | 0.480 | 0.377 | 0.953 | 0.351 |

结论：

- COCO 检测器在 PACS cartoon 上覆盖率只有 **37.1%**，源域也只有 63.8%，多数样本无有效框；
- A_box 在 target correct/incorrect 间只差 1.1pp（0.388 vs 0.377），远弱于 A_center 的 11.3pp（0.593 vs 0.480）；
- 检测框方案**目前不可行**：不是更好的 object mask；除非换 GroundingDINO/SAM 等 open-vocab 分割，否则继续保留 center proxy 并明确其 limitation；
- 本次结果不推翻 M3 主结论，但进一步说明“前景”定义是弱点。

## 2. M4：noisy-source temperature scaling

脚本：`scripts/run_estimation_v2.py`  
输出：`results/estimation_v2/`

- 在 source val 上叠加 Gaussian feature noise（σ = 0/0.1/0.2/0.3/0.5/0.8，3 seeds）拟合温度；
- T_clean = 1.122 → T_noisy = **3.232**。

| Method | MAE | RMSE |
|---|---:|---:|
| clean temperature ATC | 0.4107 | 0.4608 |
| **noisy-source temperature ATC** | **0.3635** | **0.4126** |
| kNN feature distance（原最优） | **0.0603** | **0.0837** |

- 仍严重高估：例如 cartoon severity=0.2 时 true acc 0.198，noisy-temp 估计 0.734；art 0.222→0.713；sketch 0.221→0.733；
- 结论：noisy-source 校准只带来有限缓解（MAE -0.047），仍远不如 kNN 与 hybrid；ATC 过度自信的负结果更稳固，不建议把温度校准作为主方法。

## 3. M5：HDBSCAN slice-aware 采样

脚本：`scripts/run_adaptation_v3.py`  
输出：`results/adaptation_v3/`

聚类诊断：

- PCA-32 + HDBSCAN：三个 seed 都塌缩成 **2 个簇**，noise ratio ≤0.7%；
- UMAP-8 + HDBSCAN：得到 **5–6 个簇**，noise ratio = 0。

| Method | 1% acc | 5% acc | 10% acc |
|---|---:|---:|---:|
| Random | **0.8706** | **0.9488** | 0.9608 |
| Slice-aware v1 (KMeans) | 0.8328 | 0.9272 | **0.9639** |
| HDBSCAN-PCA32 slice | 0.8208 | 0.9155 | 0.9497 |
| HDBSCAN-UMAP8 slice | 0.8470 | 0.9127 | 0.9474 |

- 结论：HDBSCAN slice 在所有预算下都低于 random，也低于 KMeans slice-aware；低预算下 random 仍是最强基线；
- 聚类可行不代表采样有效：HDBSCAN 簇更粗，叠加 entropy/class 奖励后仍没有选到更高价值样本；
- 建议停止 HDBSCAN 优化，把 M5 贡献定位为“Linear Probe 少量标注修复能力 + random 强基线/主动学习负结果”。

## 4. M3：ViT-B/14 + Linear Probe Grad-CAM（主模型对照）

脚本：`scripts/run_gradcam_vitb.py`  
输出：`results/gradcam_vitb/`

- 主模型：DINOv2 ViT-B/14 @336 + frozen-feature Linear Probe（C=1）；
- source val acc = 0.9970；wrapper 与缓存特征预测一致率 1.000；
- Grad-CAM 目标层为最后一层 Transformer block 的 norm1，目标类别为预测类别。

| Group | n | A_center | Entropy | COM dist | Acc |
|---|---:|---:|---:|---:|---:|
| source photo | 105 | 0.375 | 0.932 | 0.087 | 1.000 |
| target cartoon | 210 | 0.409 | 0.912 | 0.087 | 0.790 |
| target correct | 166 | 0.415 | 0.912 | 0.090 | 1.000 |
| target incorrect | 44 | **0.386** | 0.914 | 0.077 | 0.000 |
| target correct（非 person） | 166 | 0.415 | 0.912 | 0.090 | 1.000 |
| target incorrect（非 person） | 14 | 0.356 | 0.917 | 0.074 | 0.000 |

结论：

- 在主模型 ViT-B 上，source→target 的 A_center **没有下降**（0.375→0.409）；
- target correct vs incorrect 只差 **2.9pp**（0.415 vs 0.386）；剔除 person 类后差 5.9pp（0.415 vs 0.356）；
- 与 ResNet-50 的 10.6pp 差距相比，ViT-B 的注意力差异弱得多；
- 因此 M3 结论应限定为 **ResNet-50 baseline 上的中心注意力下降**；不能声称“主模型 ViT-B 也存在明显 foreground→background 漂移”；
- 这降低了 M3 作为主贡献的权重，建议在报告中作为诊断补充与 limitation，而不是核心因果证据。

## 5. P1 后的判断

| 优化方向 | 可行性 | 有效性 | 决策 |
|---|---|---|---|
| M3 检测框 mask | 低（覆盖率 37%） | 低 | 停止；除非换 open-vocab 分割 |
| M3 ViT-B Grad-CAM | 高 | 弱（correct/incorrect 差 2.9pp，无 source→target 下降） | 保留为主模型对照/limitation，不拔高为贡献 |
| M4 noisy-source 温度 | 高 | 有限（MAE 0.411→0.364） | 保留作负结果对照，不作主方法 |
| M5 HDBSCAN slice | 中（UMAP 可聚类） | 低（低于 random） | 停止 |

复现：

```powershell
cd "D:\视觉大作业"
.venv\Scripts\activate
python scripts\run_gradcam_box_mvp.py
python scripts\run_gradcam_vitb.py
python scripts\run_estimation_v2.py
python scripts\run_adaptation_v3.py
```
