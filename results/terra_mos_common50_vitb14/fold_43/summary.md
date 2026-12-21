# TerraIncognita MVP

- Source: locations 100+38+46
- Targets: ['43']
- Backbone: DINOv2 ViT-S/14 @336, L2, C=1.0
- Drift: threshold, window=256, step=128, k=7.0

## Source

- train=11356, val=2839, acc=0.9274, macro-F1=0.8904

## Targets

target  n_target  target_acc  target_macro_f1  mean_pd_oracle  mean_pd_pseudo  spearman_oracle  spearman_pseudo  drift_delay  drift_fpr  drift_threshold  n_source_windows  n_target_windows
    43      1802      0.7236           0.6256          0.7682          0.7731              0.4              0.4            0        0.0           0.0046                87                13