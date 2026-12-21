# TerraIncognita MVP

- Source: location 100
- Targets: ['38', '43', '46']
- Backbone: DINOv2 ViT-S/14 @336, L2, C=10.0
- Drift: threshold, window=256, step=128, k=7.0

## Source

- train=3730, val=934, acc=0.9218, macro-F1=0.9032

## Targets

target  n_target  target_acc  target_macro_f1  mean_pd_oracle  mean_pd_pseudo  spearman_oracle  spearman_pseudo  drift_delay  drift_fpr  drift_threshold  n_source_windows  n_target_windows
    38      8308      0.3444           0.2778          0.9426          0.9447          -0.3714          -0.7714            0        0.0           0.0032                28                63
    43      1936      0.5150           0.3207          1.1988          1.1016           0.3143          -0.4000            0        0.0           0.0031                28                14
    46      3592      0.5994           0.3808          1.0260          1.0855           0.2571           0.2571            0        0.0           0.0032                28                27