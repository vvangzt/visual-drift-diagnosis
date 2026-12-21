# TerraIncognita MVP

- Source: location 100
- Targets: ['38', '43', '46']
- Backbone: DINOv2 ViT-S/14 @336, L2, C=1.0
- Drift: threshold, window=256, step=128, k=7.0

## Source

- train=3730, val=934, acc=0.9465, macro-F1=0.9338

## Targets

target  n_target  target_acc  target_macro_f1  mean_pd_oracle  mean_pd_pseudo  spearman_oracle  spearman_pseudo  drift_delay  drift_fpr  drift_threshold  n_source_windows  n_target_windows
    38      8308      0.6115           0.4489          0.8715          0.8875           0.4286           0.0857            0        0.0           0.0034                28                63
    43      1936      0.5992           0.3555          1.0965          1.1724          -0.0286           0.4857            0        0.0           0.0034                28                14
    46      3592      0.5777           0.3476          0.9191          0.9695           0.3143           0.4286            0        0.0           0.0035                28                27