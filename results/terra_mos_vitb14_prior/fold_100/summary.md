# TerraIncognita MVP

- Source: locations 38+43+46
- Targets: ['100']
- Backbone: DINOv2 ViT-S/14 @336, L2, C=1.0
- Drift: threshold, window=256, step=128, k=7.0

## Source

- train=15924, val=3981, acc=0.8701, macro-F1=0.8479

## Targets

target  n_target  target_acc  target_macro_f1  mean_pd_oracle  mean_pd_pseudo  spearman_oracle  spearman_pseudo  drift_delay  drift_fpr  drift_threshold  n_source_windows  n_target_windows
   100      4879      0.5515           0.3907          0.7597          0.7785           0.4424            0.697            0        0.0           0.0055               123                37