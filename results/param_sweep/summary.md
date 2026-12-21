# PACS MVP parameter sweeps

## 0. 224 baseline (not final main)

- Linear probe: **C=0.1** on 224 features
- Drift: **threshold**, window=256, step=128, **k=7**
- Seeds: 0/1/2
- Target labels: evaluation / oracle geometry only
- Final main result switched to **336 / C10**; see `results/RESULTS.md` and `results/resolution_comparison/`.

数据：`data/features/pacs_vits14_224_photo_cartoon_l2.parquet`
任务：PACS `photo → cartoon`，DINOv2 ViT-S/14 @224，L2 特征，线性探针。

---

## 1. 线性探针正则化 C

文件：

- `lr_C.csv`
- `lr_C_comparison.png`

3 个 seed 的均值：

| C | source_val_acc | target_acc | target_macro_f1 |
|---:|---:|---:|---:|
| 0.001 | 0.9940 | 0.6984 | 0.7078 |
| 0.01 | 0.9960 | 0.7210 | **0.7093** |
| **0.1** | 0.9960 | **0.7274** | 0.7058 |
| 1.0 | 0.9960 | 0.7257 | 0.6925 |
| 10.0 | 0.9960 | 0.7248 | 0.6911 |
| 100.0 | 0.9960 | 0.7250 | 0.6911 |

结论：

- 所有 C 的源域验证都在 0.994–0.996，源域没有明显取舍。
- **C=0.1 的目标域准确率均值最高（0.7274）**。
- **C=0.01 的 macro-F1 最高（0.7093）**，但 target accuracy 低约 0.6 个点。
- C≥1 之后 target accuracy 略降，macro-F1 下降更明显。

建议：

- 主结果用 **C=0.1**；
- 如果后续更关注类别均衡（person 类塌缩），保留 **C=0.01** 作为 macro-F1 对照。

---

## 2. 漂移窗口 / 步长 / 检测器

文件：

- `drift_detector_sweep.csv`
- `drift_mmd_panels.png`
- `drift_detector_heatmap.png`

MMD 信号本身非常清楚：

| window / step | source MMD 均值 | target MMD 均值 |
|---|---:|---:|
| 256 / 128 | 0.0024 | 0.1977 |
| 256 / 256 | 0.0024 | 0.1926 |
| 128 / 64 | 0.0040 | 0.2102 |
| 128 / 128 | 0.0039 | 0.2100 |
| 512 / 256 | 0.0017 | 0.1766 |

源域和目标域相差约 **50–100 倍**，所以问题不在特征/MMD，而在检测器。

ADWIN 结果：

- 测试了 `delta = 0.002, 0.01, 0.05, 0.1, 0.2, 0.5`；
- 所有 window/step 和所有 delta 都 **没有报警**；
- 因此当前 ADWIN 不适合这个“短序列 + 高重叠窗口”的 MMD 设定，不能作为主检测器。

阈值基线（seed 0；源域前半段校准，后半段估 FPR）：

| window / step | k | delay | FPR |
|---|---:|---:|---:|
| **256 / 128** | **5** | **0** | **0.00** |
| 128 / 64 | 3 | 0 | 0.00 |
| 512 / 256 | 3 | 0 | 0.00 |
| 256 / 128 | 4 | 0 | 0.20 |
| 128 / 128 | 5 | 0 | 0.20 |

跨 seed 复测（seed 0/1/2）：

- `k=5` 在 seed 2 上 FPR=0.4，不稳定；
- `k=7` 在 3 个 seed 上全部 delay=0、FPR=0；
- `max(source MMD) × margin` 也稳定，但更保守、解释性弱。

建议：

- **主设定：window=256, step=128, threshold = source_mean + 7 × source_std**；
  - 3 个 seed 全部 delay=0、FPR=0；
  - 与最初的 window/step 设定一致。
- **稳健性对照：window=128, step=64, k=3**；
  - 更细的时间分辨率，delay=0，FPR=0；
  - 但窗口更小，MMD 更抖。
- ADWIN 保留为“失败的基线”，不要再调它；后续如果要在线方法，建议换成 PELT / 两样本 MMD 检验。

---

## 3. 已确定 / 待确定

已确定：

- 线性探针主参数：**C=0.1**
- 漂移主设定：**window=256, step=128, threshold k=7**
- 评估 seed：3 个（0/1/2）
- 目标标签：只用于评估和 oracle 几何，不用于训练

待比较（下一轮）：

1. 图像分辨率：224 vs 336（需要重提特征）
2. 特征归一化：L2 vs raw（需要重提 raw 特征）
3. backbone：ViT-S/14 vs ViT-B/14（8GB 显存，需要小 batch）
4. UMAP 超参数：n_neighbors / min_dist（只影响可视化，不影响主结论）
