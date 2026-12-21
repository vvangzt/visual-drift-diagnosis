# TerraIncognita MVP

- Source: locations 100+43+46
- Targets: ['38']
- Backbone: DINOv2 ViT-S/14 @336, L2, C=1.0
- Drift: threshold, window=256, step=128, k=7.0

## Source

- train=7767, val=1942, acc=0.8960, macro-F1=0.8828

## Targets

target  n_target  target_acc  target_macro_f1  mean_pd_oracle  mean_pd_pseudo  spearman_oracle  spearman_pseudo  drift_delay  drift_fpr  drift_threshold  n_source_windows  n_target_windows
    38      6288      0.4733           0.3669          0.7496          0.7952              1.0              0.4            0        0.0           0.0036                59                48