# TerraIncognita MVP

- Source: locations 100+38+43
- Targets: ['46']
- Backbone: DINOv2 ViT-S/14 @336, L2, C=1.0
- Drift: threshold, window=256, step=128, k=7.0

## Source

- train=14932, val=3733, acc=0.9030, macro-F1=0.8766

## Targets

target  n_target  target_acc  target_macro_f1  mean_pd_oracle  mean_pd_pseudo  spearman_oracle  spearman_pseudo  drift_delay  drift_fpr  drift_threshold  n_source_windows  n_target_windows
    46      6119      0.5169           0.3798          0.6791          0.6612           0.8061           0.4545            0        0.0           0.0041               115                46