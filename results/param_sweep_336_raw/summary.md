# PACS MVP parameter sweeps

- Best C (source_val_acc >= 0.99, max target acc): **10.0**
- LR target acc mean: 0.7304
- LR results: `lr_C.csv`, `lr_C_comparison.png`
- Drift results: `drift_detector_sweep.csv`, `drift_mmd_panels.png`, `drift_detector_heatmap.png`
- ADWIN: **no alarm in any setting**; do not use current ADWIN setting as the final detector.
- Threshold baseline: best delay=0 at window=128, step=64, k=4, FPR=0.000.
