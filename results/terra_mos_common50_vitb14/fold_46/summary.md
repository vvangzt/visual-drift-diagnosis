# TerraIncognita MVP

- Source: locations 100+38+43
- Targets: ['46']
- Backbone: DINOv2 ViT-S/14 @336, L2, C=1.0
- Drift: threshold, window=256, step=128, k=7.0

## Source

- train=9523, val=2381, acc=0.9383, macro-F1=0.9137

## Targets

target  n_target  target_acc  target_macro_f1  mean_pd_oracle  mean_pd_pseudo  spearman_oracle  spearman_pseudo  drift_delay  drift_fpr  drift_threshold  n_source_windows  n_target_windows
    46      4093      0.5597           0.5318          0.6758           0.684              0.0             -0.6            0        0.0           0.0058                73                30