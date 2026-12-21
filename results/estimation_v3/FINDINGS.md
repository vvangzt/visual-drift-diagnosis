# M4 无同族退化校准稳健性：发现

脚本：`scripts/run_estimation_v3.py`

## 协议

- 数据：PACS photo→cartoon，ViT-B/14 @336 L2，C=1；20 个真实退化条件（4 corruption × 5 severity）；
- **留一退化族（LOCO）**：评估某个 corruption family 时，校准集只包含 clean source_val + 其余 3 类退化的 source_val，**不使用目标域标签，也不使用目标退化族的 source 数据**；
- 对比方法：
  - `ATC-Entropy` / `ATC-MSP`：只用 clean source_val 阈值；
  - `kNN-synth`：原始合成 feature-noise 校准；
  - `kNN-aug-loco`：用“其余退化族 source_val + 合成 feature-noise（sigma 0–0.8）”拟合 isotonic；
  - `lin_atc_ent_dist` / `lin_atc_msp_dist`：在源域条件级特征（ATC + 平均原型距离）上拟合线性回归；
  - `iso_cond_atc_ent` / `iso_cond_dist`：条件级 isotonic；
  - `avg_atc_ent_knn_aug`：`ATC-Entropy` 与 `kNN-aug-loco` 的简单平均；
  - `avg_atc_ent_iso_dist`：`ATC-Entropy` 与条件级距离 isotonic 的简单平均。

## 结果

### LOCO 20 条件 MAE / RMSE / Bias

| Method | MAE | RMSE | Bias |
|---|---:|---:|---:|
| **avg_atc_ent_knn_aug** | **0.0390** | **0.0472** | -0.0390 |
| avg_atc_ent_iso_dist | 0.0444 | 0.0668 | +0.0444 |
| ATC-Entropy | 0.0572 | 0.0627 | +0.0286 |
| ATC-MSP | 0.0705 | 0.0767 | +0.0641 |
| lin_atc_msp_dist | 0.0787 | 0.0870 | +0.0729 |
| lin_atc_ent_dist | 0.0829 | 0.0914 | +0.0729 |
| iso_cond_dist | 0.0865 | 0.1623 | +0.0602 |
| knn_aug_loco | 0.1065 | 0.1075 | -0.1065 |
| iso_cond_atc_ent | 0.1516 | 0.1867 | +0.1516 |
| knn_synth | 0.1600 | 0.1604 | -0.1600 |
| ridge_quad_atc_dist | 0.1649 | 0.2047 | +0.1649 |

### 分退化族 MAE（held-out family）

| Held-out family | ATC-Entropy | knn_aug_loco | avg_atc_ent_knn_aug | avg_atc_ent_iso_dist |
|---|---:|---:|---:|---:|
| contrast | 0.048 | 0.114 | **0.033** | 0.012 |
| gaussian_blur | 0.061 | 0.099 | **0.019** | 0.025 |
| gaussian_noise | 0.057 | 0.104 | 0.081 | 0.116 |
| jpeg | 0.063 | 0.109 | **0.023** | 0.024 |

### Clean target（true acc = 0.750）

| Estimator | Estimate | Error |
|---|---:|---:|
| ATC-Entropy | 0.799 | +0.049 |
| ATC-MSP | 0.824 | +0.074 |
| kNN-synth | 0.588 | -0.162 |
| kNN-aug-all | 0.646 | -0.104 |
| avg(ATC-Entropy, kNN-aug-all) | 0.722 | -0.028 |
| avg(ATC-Entropy, iso_dist_all) | 0.765 | +0.015 |

## 解释

- 在不看目标退化族的前提下，`ATC-Entropy` 单独已经是较强的基准（MAE 0.057）；之前依赖同族退化校准的 `avg(ATC-Entropy, kNN-corr-pooled)` 虽然更好（0.047），但使用了同族校准信息；
- `kNN-aug-loco` 单独偏低（bias -0.107），但和 ATC-Entropy 的简单平均产生互补：ATC 在大多数条件偏高，增强 kNN 偏低，平均后 LOCO MAE **0.039**，优于所有单方法和条件级回归/isotonic；
- 分退化族看，组合在 contrast / blur / jpeg 上 MAE 0.019–0.033；gaussian_noise 仍是困难族（0.081），因为强噪声（severity 7/9）远超其他退化族覆盖的分布范围，留出 noise 族后校准无法覆盖该极端区间；
- 条件级线性回归/isotonic 在源域条件上样本少（16 个条件）且源域 acc 跨度/距离关系与目标域不完全一致，外推到 held-out 族时不稳定，不作为主方法；
- 结论：**“ATC-Entropy + 合成/跨族增强校准 kNN”的简单平均，在无同族退化校准下 LOCO MAE 0.039，是当前最稳的 M4 估计器**；clean target 也保持在 0.722（true 0.750，误差 -0.028）。

输出：`results/estimation_v3/loco_mae_rmse.csv`、`loco_mae_by_family.csv`、`loco_predictions.csv`、`clean_prediction.csv`、`loco_mae.png`、`summary.md/json`。
