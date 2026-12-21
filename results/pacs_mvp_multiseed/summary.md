# PACS MVP multi-seed

- Seeds: [0, 1, 2]
- C: 1.0
- Drift: threshold, window=256, step=128, k=7.0

## Mean ± std

                   mean     std
target_acc       0.7526  0.0004
target_macro_f1  0.7504  0.0011
mean_pd_oracle   0.9841  0.0027
mean_pd_pseudo   0.9692  0.0024
spearman_oracle  1.0000  0.0000
spearman_pseudo  0.9762  0.0206
drift_delay      0.0000  0.0000
drift_fpr        0.0000  0.0000

## Per seed

 seed  source_val_acc  target_acc  target_macro_f1  mean_pd_oracle  mean_pd_pseudo  spearman_oracle  spearman_pseudo  drift_delay  drift_fpr  drift_threshold  n_source_train  n_source_val  n_target
    0           0.997      0.7526           0.7515          0.9814          0.9668              1.0           1.0000            0        0.0           0.0035            1336           334      2344
    1           0.997      0.7530           0.7502          0.9842          0.9693              1.0           0.9643            0        0.0           0.0036            1336           334      2344
    2           0.997      0.7521           0.7494          0.9867          0.9716              1.0           0.9643            0        0.0           0.0032            1336           334      2344

Files: `per_seed.csv`, `per_class_by_seed.csv`, `per_class_mean.csv`, `seed_stability.png`.