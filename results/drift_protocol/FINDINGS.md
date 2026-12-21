# M1 流式漂移协议压力测试：发现

脚本：`scripts/run_drift_protocol.py`

## 协议

- 数据：PACS（3 目标域 × 3 seeds）+ Office-Home（3 目标域 × 3 seeds），共 18 trials / 每个设置；
- 场景：
  - `abrupt`：2048 source → 4096 target；
  - `gradual`：1024 source → 2048 线性混合（source/target 比例 0→1）→ 2048 target；
  - `recovery`：1024 source → 2048 target → 1024 source；
- 窗口：`w256/s128`（主配置）、`w256/s256`（非重叠）、`w512/s256`；
- 阈值：在**独立源域校准流**（2048 样本）上校准 `mean + k*std`，k=5/7；
- 对比：ADWIN（delta=0.002，沿用主实验配置）；
- 指标：检测延迟按**样本数**计（从 drift onset 起）；gradual 额外报告从 50% 混合点起的延迟；源域误报为源段窗口 flagged 比例。

## 结果

### 阈值检测（k=7 与 k=5）

所有 detector=threshold 的设置（3 场景 × 3 窗口配置 × 2 数据集，共 18 trials/设置）：

- **检测率 100%**（所有 abrupt / gradual / recovery）；
- **恢复率 100%**（recovery 场景）；
- **源域误报**：绝大多数为 0；只有非重叠窗口 abrupt + PACS 出现 k=7 0.014 / k=5 0.028 的轻微误报，calibration FPR=0；
- 延迟（k=7，w256/s128，整体）：
  - abrupt：mean 142 样本，median 128；
  - gradual：从 onset 起 mean 775 样本、median 640；从 50% 混合点起 mean 142 样本、median 128；
  - recovery：检测 delay mean 149 样本（median 128），恢复 delay 256 样本；
- k=5 与 k=7 延迟相近，但 k=5 源域误报略高；k=7 更保守，建议继续作为主设定。

### 窗口配置敏感性

- abrupt：
  - `w256/s128`：average delay ~142 样本（一个 128-step 窗口以内）；
  - `w256/s256` 和 `w512/s256`：delay 均为 256 样本（一个 step），因为窗口边界对齐；
- gradual：
  - `w256/s128`：onset delay 775、mid delay 142；
  - `w256/s256`：onset delay 853、mid delay 299；
  - `w512/s256`：onset delay 740、mid delay 256；
  - 重叠窗口（s128）对 gradual drift 更敏感，延迟更小；
- recovery：
  - 256 宽度窗口恢复 delay 256；512 宽度窗口恢复 delay 512（需要一个完整 source 窗口）。

### ADWIN 对比

- 在 delta=0.002（与主实验一致）下，ADWIN 在所有 abrupt/gradual 设置中 **检测率 0%**；
- 原因：ADWIN 作用在很短的窗口级 MMD 序列（约 16–47 个点）上，且 delta 很小，需要更多观测才能触发；说明 ADWIN 不适合直接套在短窗口 MMD 序列上，需要单独调参/更长序列；
- 作为主方法对比，阈值法明显更合适；ADWIN 结果保留为负基线，不据此否定 ADWIN 在更长流上的潜力。

### 分数据集观察

| Dataset | abrupt k=7 delay (w256/s128) | gradual onset delay | gradual mid delay | recovery delay |
|---|---:|---:|---:|---:|
| PACS | 128 | 569 | 128 | 256 |
| Office-Home | 156 | 981 | 156 | 256 |

- Office-Home 的 gradual drift 从 onset 起延迟更长，因为其 style gap 在低混合比例时更平缓；但到达 50% 混合后同样在一个窗口左右检测到；
- Office-Home 没有源域误报（非重叠 abrupt 也为 0）；PACS 的非重叠 abrupt 有单个源段窗口在阈值附近被 flagged，属于轻微边界现象。

## 结论

1. 在当前 k=7 阈值与独立源域校准下，M1 在 abrupt/gradual/recovery 三类流、两种数据集、三种窗口配置下均保持 **100% 检测 / 100% 恢复 / 接近 0 源域误报**；
2. 按样本计的检测延迟符合窗口机制：abrupt ~1 个窗口，gradual 在越过 50% 混合点后 ~1 个窗口检测到；
3. ADWIN（delta=0.002）在短窗口序列上不工作，说明主方法的阈值设计是必要且有效的；
4. 报告 M1 时应注明：gradual 的 delay 既报告从 onset 起，也报告从 50% 混合点起；后者更符合“漂移已过半”的实际含义；并注明窗口/步长配置。

输出：`results/drift_protocol/summary.md`、`summary.json`、`summary_overall.csv`、`summary_by_setting.csv`、`drift_trials.csv`、`drift_detection_rate.png`、`example_mmd_streams.png`。
