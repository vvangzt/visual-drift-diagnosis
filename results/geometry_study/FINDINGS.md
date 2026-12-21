# 几何分析发现（Geometry Study Findings）

脚本：`scripts/analyze_geometry_metrics.py`  
数据点：795 个 class-condition 点 = PACS clean 63（3 targets × 3 seeds × 7 类）+ PACS corruption 147（21 条件 × 7 类）+ Office-Home 585（3 targets × 3 seeds × 65 类）。

## 指标定义

- **PD_c**：`||mu_T - mu_S|| / mean_s ||x - mu_S||`，即类原型位移除以源域类内平均距离；
- **Cosine**：`1 - cos(mu_T, mu_S)`，不计类内散度；
- **Euclid**：原始原型欧氏距离；
- **Fisher**：`||mu_T - mu_S|| / sqrt(0.5 * (var_S + var_T))`，用源/目标方差联合归一化；
- **MMD**：类条件 RBF MMD（源域类样本 vs 目标域类样本）。

## 发现 1：PD_c 在 PACS 上强，Cosine 在 Office-Home 上更好，没有单一最优指标

All-class mean Spearman（oracle / pseudo）：

| Dataset | PD_c | Cosine | Euclid | Fisher | MMD |
|---|---:|---:|---:|---:|---:|
| PACS clean | **0.913 / 0.862** | 0.444 / 0.093 | 0.837 / 0.826 | 0.897 / 0.858 | 0.893 / **0.887** |
| PACS corruption | **0.980 / 0.955** | 0.383 / 0.085 | 0.891 / 0.907 | 0.942 / 0.934 | 0.891 / 0.936 |
| Office-Home | 0.227 / 0.146 | **0.379 / 0.267** | 0.314 / 0.232 | 0.174 / 0.120 | 0.280 / 0.226 |

注意：PACS 上 Cosine 很差，尤其是 pseudo（0.085–0.093）；Office-Home 上 Cosine 最好，PD_c 与 Fisher 反而较弱。

## 发现 2：PD_c 与 Cosine 的差异来自“源域类内散度是否与失效相关”

| Dataset | rho(PD, Cosine) | rho(log(PD/Cos), log(source_intra)) | rho(source_intra, acc_drop) |
|---|---:|---:|---:|
| PACS clean | 0.452 | -0.664 | **-0.533** |
| PACS corruption | 0.425 | -0.682 | **-0.584** |
| Office-Home | 0.661 | -0.774 | **0.069** |

解释：

- `PD/cosine` 的差异来自除以源域类内平均距离；源域类内散度越小，PD 相对 Cosine 被放大得越多；
- 在 PACS 上，源域类内散度越小，accuracy drop 越大（负相关 -0.53/-0.58），所以 PD 的归一化恰好强化了“小而脆”的类，排序效果好；
- 在 Office-Home 上，源域类内散度与 accuracy drop 基本无关（0.069），归一化只是引入类别特定噪声，Cosine 更稳；
- 这是一个**数据相关的归纳偏置**，不是 PD_c 本身普遍更优。

## 发现 3：Office-Home 的天花板效应显著

去掉 `acc_drop < 0.01` 的零变化类后，Oracle / Pseudo Spearman：

| Dataset | n 非零类 | PD_c | Cosine | MMD |
|---|---:|---:|---:|---:|
| Office-Home | 46.9 | 0.258 / 0.125 | **0.541 / 0.437** | 0.420 / 0.310 |

- Office-Home 中 Product 约 49.7% 类别零 drop；大量并列值会显著压低 Spearman；
- 去掉零 drop 类后 Cosine 提升明显（oracle 0.379→0.541，pseudo 0.267→0.437），但仍只是中等相关；
- 因此 M2 的弱外推部分是评测结构（天花板/并列）导致，部分确实是指标无法捕捉细粒度失效。

## 发现 4：几何指标更擅长“标记严重掉点类”，而不是精细排序

失败检测 AUROC（`acc_drop >= 0.1`，oracle / pseudo）：

| Dataset | PD_c | Cosine | MMD |
|---|---:|---:|---:|
| PACS clean | 0.972 / 0.947 | 0.815 / 0.630 | **0.978 / 0.967** |
| PACS corruption | **0.990 / 0.952** | 0.640 / 0.506 | 0.948 / 0.925 |
| Office-Home | 0.618 / 0.563 | **0.735 / 0.670** | 0.661 / 0.629 |

- PACS 上 PD_c/MMD 对严重失效类的检测 AUROC 接近 0.95–0.99；
- Office-Home 上 Cosine 仍有 0.67–0.74，虽然排序相关只有 0.27–0.38；
- 实际诊断中，**“高亮 top-k 风险类交给人工检查”比“精确恢复完整类排序”更现实**；报告 M2 时应同时报告 AUROC 和 Spearman。

## 发现 5：多指标 rank fusion 不普适

Oracle mean Spearman：

| Dataset | PD | Cosine | MMD | PD+Cosine | PD+MMD | PD+Cosine+MMD |
|---|---:|---:|---:|---:|---:|---:|
| PACS clean | 0.913 | 0.444 | 0.893 | 0.788 | **0.936** | 0.879 |
| PACS corruption | 0.980 | 0.383 | 0.891 | 0.793 | **0.952** | 0.886 |
| Office-Home | 0.227 | **0.379** | 0.280 | 0.361 | 0.265 | 0.332 |

- PACS 上 `PD + MMD` rank fusion 最好（pseudo 也达 0.923–0.954）；
- Office-Home 上任何 fusion 都没超过最佳单指标 Cosine（pseudo 0.267 vs 最好 fusion 0.249）；
- 不建议固定写死一个 fusion；应根据类别数量/任务先验选择，或者把多指标当作“证据面板”而不是自动加权。

## 对 M2 的最终建议

1. **指标**：PACS 7 类诊断继续用 PD_c（可选加 MMD）；多类 Office-Home 等场景用原型 Cosine 更稳；
2. **任务定位**：M2 的主用途是“风险类标记 / 粗粒度域偏移诊断”，不是精确的类排序；
3. **报告方式**：同时报告 Spearman（排序）和 AUROC（并标出失败阈值），并报告零 drop 类比例；Office-Home 多类场景必须注明天花板效应；
4. **禁止过度声称**：不能写“PD_c 跨数据集排序通用有效”，也不能只看 PACS person 极端类的高 Spearman。

## 输出

- `results/geometry_study/geometry_points.csv`：795 个点的逐类指标（oracle/pseudo/支持数/准确性）
- `results/geometry_study/summary_spearman.csv`：分数据集/指标/子集的 Spearman
- `results/geometry_study/summary_auroc.csv`：失败检测 AUROC
- `results/geometry_study/summary_rank_fusion.csv`：多指标 rank fusion
- `results/geometry_study/summary_metric_relations.csv`：PD/Cosine/源域类内散度关系
- `results/geometry_study/spearman_summary.png`、`geometry_scatter.png`、`metric_comparison.png`
- `results/geometry_study/summary.json`、`summary.md`
