# PACS MVP parameter sweeps (ViT-B/14, 336)

## Chosen configuration

- Backbone: DINOv2 ViT-B/14 @336, L2
- Linear probe: **C=1**
- Drift: **threshold**, window=256, step=128, **k=7**
- Seeds: 0/1/2

## Sweep summary

- Best C (source_val_acc >= 0.99, max target acc): **1.0**
- LR target acc mean: 0.7526
- LR results: `lr_C.csv`, `lr_C_comparison.png`
- Drift results: `drift_detector_sweep.csv`, `drift_mmd_panels.png`, `drift_detector_heatmap.png`
- ADWIN: **no alarm in any setting**; do not use current ADWIN setting as the final detector.
- Threshold baseline (seed 0): best delay=0 at window=256, step=256, k=4, FPR=0.000.
- Cross-seed stability: 256/128 + k=7 gives delay=0, FPR=0 for seeds 0/1/2 (see `results/pacs_mvp_multiseed`).
