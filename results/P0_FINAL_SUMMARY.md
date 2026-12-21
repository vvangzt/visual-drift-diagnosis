# VisionDrift P0 收尾摘要

> 后续补强说明：`results/VALUE_UPGRADE_SUMMARY.md` 新增了 PACS 真实图像退化基准与 Office-Home 65 类外部验证。M2 的类内排序在 Office-Home 上仅 0.15–0.29，不能按 P0 时期的口径宣称“跨数据集通用”；M4 的 ATC 过度自信也仅适用于合成 feature-noise 压力测试。主结论请以 `results/VALUE_UPGRADE_SUMMARY.md` 与 `results/FINAL_AUDIT.md` 的最新边界为准。

## 1. 主结论（限定范围）

主结果只在 **PACS 风格/协变量漂移** 上成立：

- Backbone：DINOv2 ViT-B/14 @336，L2，C=1
- 3 seeds：target accuracy **0.7526 ± 0.0004**，macro-F1 **0.7504 ± 0.0011**
- geometry pseudo Spearman **0.9762 ± 0.0206**
- drift detection：delay=0，FPR=0

**TerraIncognita 是边界条件，不是主成功案例**：location shift 同时包含严重 label shift 与 conditional shift，漂移检测成立，但 geometry 诊断不稳定。

## 2. Per-class 结果与 person 类说明

PACS photo → cartoon，ViT-B/14，3 seeds 平均：

| Class | Target acc |
|---:|---:|
| 0 (dog) | 0.995 |
| 1 (elephant) | 0.905 |
| 2 (giraffe) | 0.736 |
| 3 (guitar) | 1.000 |
| 4 (horse) | 0.952 |
| 5 (house) | 0.914 |
| 6 (person) | **0.005** |
| **Overall** | **0.7526** |
| **Non-person** | **0.9087** |

- person 占目标域 17.3%，基本全错，拉低 overall accuracy 约 15.6pp；
- 原因是源域 person 为同一人的室内头像，目标域是全身多画风卡通人物，属于风格/构图 mismatch；
- 所有结论都必须同时看 per-class 或 non-person，不能只报 overall。

## 3. Backbone 标注

| 内容 | Backbone |
|---|---|
| PACS 主结果 / per-class / M2 / M4 / M5 | **ViT-B/14 @336** |
| PACS 三目标域（cartoon/art/sketch） | **ViT-B/14 @336** |
| M3 Grad-CAM | **ResNet-50**（弱 baseline，仅用于注意力诊断） |
| DINOv2 Attention Rollout | ViT-B/14（弥散，supplementary） |
| 224 vs 336、L2 vs raw | ViT-S/14 ablation |
| Terra（单源/多源/prior/common-class） | ViT-S 与 ViT-B 分开标注 |

## 4. 必须写进 limitations 的内容

1. **M3 前景 mask 是 center proxy**：中心 50% 区域不是真实 object mask；ResNet-50 target acc 0.324，是弱 baseline；结论只能说“中心注意力下降与错误相关”，不能说因果。
2. **M4 kNN 校准用了合成 feature noise**：kNN MAE 0.0603 最低，但在高准确率域会低估（cartoon 0.581 vs true 0.753）；temperature scaling 只在干净源域拟合，不能代表所有校准方法。
3. **M5 slice-aware 实际是 KMeans cluster-aware**，不是 HDBSCAN/attention slice；1%/5% 预算 random 强于 slice-aware；entropy 在 1% 会负恢复。
4. **M5 source retention 接近饱和**：source val 0.997，drop ≤0.3pp，区分度有限。
5. **Terra label shift + conditional shift**：label shift 只占一部分；oracle target prior 也只能 +3.3pp accuracy，geometry pseudo Spearman 基本不变。
6. **PACS person 类塌缩**：见上表；不能把 overall accuracy 当作所有类都工作。
7. **backbone 混用**：主表只放 ViT-B；ViT-S 只作为 ablation。
8. **没有发现数据泄漏**：M5 target pool/test 分离；M4 目标标签只用于评估；M3 真实标签只用于 correct/incorrect 统计；Terra source/target 按 location 互斥。

## 5. P0 收尾检查清单

- [x] 主结论限定在 PACS 风格/协变量漂移；Terra 写成边界条件
- [x] 报告 per-class 结果，并解释 person 类塌缩
- [x] 所有结果表标注 backbone；主表只有 ViT-B
- [x] Dashboard 资源检查：16/16 文件存在；`streamlit run` 启动健康检查返回 `ok`
- [x] M3/M4/M5/Terra 的 limitations 写入文档
- [x] 负结果与不能声称的结论单独列出

## 6. 不能声称的结论

- “pseudo PD 等于 oracle PD”；
- “temperature scaling 解决了 OOD 过度自信”；
- “slice-aware 显著优于 random”；
- “Terra 上 geometry 诊断有效”；
- “M3 注意力是因果解释”；
- “overall accuracy 0.7526 代表所有类别都工作良好”。

## 7. 入口文件

- `results/FINAL_AUDIT.md`：完整审计
- `results/RESULTS.md`：实验记录
- `README.md`：运行说明与状态
- `src/dashboard/app.py`：M6 Dashboard
- `scripts/audit_results.py`：结果一致性检查
- `scripts/check_dashboard_assets.py`：Dashboard 资源检查
