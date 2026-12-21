# TerraIncognita MVP

- Source: location 100
- Targets: ['38', '43', '46']
- Backbone: DINOv2 ViT-S/14 @336, L2, C=1.0
- Drift: threshold, window=256, step=128, k=7.0

## Source

- train=3903, val=976, acc=0.9395, macro-F1=0.9100

## Targets

target  n_target  target_acc  target_macro_f1  mean_pd_oracle  mean_pd_pseudo  spearman_oracle  spearman_pseudo  drift_delay  drift_fpr  drift_threshold  n_source_windows  n_target_windows
    38      9767      0.4851           0.3249          0.9134          0.8945           0.2727          -0.0182            0     0.0667           0.0032                29                75
    43      4019      0.3894           0.2658          1.0815          1.0279           0.0303           0.4303            0     0.0667           0.0031                29                30
    46      6119      0.4115           0.2627          0.9096          0.8908           0.2970           0.2606            0     0.0667           0.0031                29                46