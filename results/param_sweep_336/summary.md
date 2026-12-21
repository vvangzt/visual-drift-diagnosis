# PACS MVP parameter sweeps (336 features)

## Chosen configuration

- Linear probe: **C=10**
- Backbone: DINOv2 ViT-S/14 @336
- Drift: **threshold**, window=256, step=128, **k=7**
- Seeds: 0/1/2
- Note: 336 的 C sweep 以 target accuracy 选 C=10；drift 用跨 seed 稳定性选 256/128 + k=7，而不是 seed 0 上最优的 128/64 + k=4。

## Sweep summary

- Best C (source_val_acc >= 0.99, max target acc): **10.0**
- LR target acc mean: 0.7297
- LR results: `lr_C.csv`, `lr_C_comparison.png`
- Drift results: `drift_detector_sweep.csv`, `drift_mmd_panels.png`, `drift_detector_heatmap.png`
- ADWIN: **no alarm in any setting**; do not use current ADWIN setting as the final detector.
- Threshold baseline (seed 0): best delay=0 at window=128, step=64, k=4, FPR=0.000.
- Cross-seed stability: 256/128 + k=7 gives delay=0, FPR=0 for seeds 0/1/2 (see `results/pacs_mvp_multiseed`).
