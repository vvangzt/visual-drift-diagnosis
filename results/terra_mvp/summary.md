# TerraIncognita MVP

- Source: location 100
- Targets: ['38', '43', '46']
- Backbone: DINOv2 ViT-S/14 @336, L2, C=10.0
- Drift: threshold, window=256, step=128, k=7.0

## Source

- train=3903, val=976, acc=0.9150, macro-F1=0.8745

## Targets

target  n_target  target_acc  target_macro_f1  mean_pd_oracle  mean_pd_pseudo  spearman_oracle  spearman_pseudo  drift_delay  drift_fpr  drift_threshold  n_source_windows  n_target_windows
    38      9767      0.2691           0.1895          0.9882          0.9436          -0.4377          -0.2128            0        0.0           0.0034                29                75
    43      4019      0.2677           0.1710          1.1715          1.1325           0.2364           0.0667            0        0.0           0.0032                29                30
    46      6119      0.3558           0.2212          1.0137          1.0170           0.5152           0.4182            0        0.0           0.0033                29                46