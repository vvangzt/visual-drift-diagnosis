# TerraIncognita MVP

- Source: locations 100+43+46
- Targets: ['38']
- Backbone: DINOv2 ViT-S/14 @336, L2, C=1.0
- Drift: threshold, window=256, step=128, k=7.0

## Source

- train=12013, val=3004, acc=0.8708, macro-F1=0.8615

## Targets

target  n_target  target_acc  target_macro_f1  mean_pd_oracle  mean_pd_pseudo  spearman_oracle  spearman_pseudo  drift_delay  drift_fpr  drift_threshold  n_source_windows  n_target_windows
    38      9767       0.477           0.2585          0.7866          0.7576           0.3576           0.4667            0        0.0           0.0056                92                75