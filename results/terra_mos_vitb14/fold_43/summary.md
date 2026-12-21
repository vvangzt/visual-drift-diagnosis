# TerraIncognita MVP

- Source: locations 100+38+46
- Targets: ['43']
- Backbone: DINOv2 ViT-S/14 @336, L2, C=1.0
- Drift: threshold, window=256, step=128, k=7.0

## Source

- train=16612, val=4153, acc=0.8818, macro-F1=0.8439

## Targets

target  n_target  target_acc  target_macro_f1  mean_pd_oracle  mean_pd_pseudo  spearman_oracle  spearman_pseudo  drift_delay  drift_fpr  drift_threshold  n_source_windows  n_target_windows
    43      4019      0.6188           0.4084          0.7891          0.7369           0.2606           0.2606            0        0.0           0.0044               128                30