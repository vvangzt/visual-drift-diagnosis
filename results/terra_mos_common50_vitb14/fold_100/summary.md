# TerraIncognita MVP

- Source: locations 38+43+46
- Targets: ['100']
- Backbone: DINOv2 ViT-S/14 @336, L2, C=1.0
- Drift: threshold, window=256, step=128, k=7.0

## Source

- train=9746, val=2437, acc=0.9052, macro-F1=0.8799

## Targets

target  n_target  target_acc  target_macro_f1  mean_pd_oracle  mean_pd_pseudo  spearman_oracle  spearman_pseudo  drift_delay  drift_fpr  drift_threshold  n_source_windows  n_target_windows
   100      3814      0.6877           0.5212          0.7344          0.7148              0.4              0.8            0        0.0           0.0044                75                28