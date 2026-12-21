# PACS MVP multi-seed

- Seeds: [0, 1, 2]
- C: 1.0
- Drift: threshold, window=256, step=128, k=7.0

## Mean ± std

                   mean     std
target_acc       0.7907  0.0021
target_macro_f1  0.7048  0.0042
mean_pd_oracle   1.1309  0.0041
mean_pd_pseudo   1.0563  0.0057
spearman_oracle  0.7857  0.0619
spearman_pseudo  0.6571  0.0990
drift_delay      0.0000  0.0000
drift_fpr        0.0000  0.0000

## Per seed

 seed  source_val_acc  target_acc  target_macro_f1  mean_pd_oracle  mean_pd_pseudo  spearman_oracle  spearman_pseudo  drift_delay  drift_fpr  drift_threshold  n_source_train  n_source_val  n_target
    0           0.997      0.7921           0.7087          1.1261          1.0499           0.7500           0.6000            0        0.0           0.0035            1336           334      3929
    1           0.997      0.7918           0.7053          1.1328          1.0580           0.8571           0.7714            0        0.0           0.0036            1336           334      3929
    2           0.997      0.7882           0.7004          1.1336          1.0609           0.7500           0.6000            0        0.0           0.0032            1336           334      3929

Files: `per_seed.csv`, `per_class_by_seed.csv`, `per_class_mean.csv`, `seed_stability.png`.