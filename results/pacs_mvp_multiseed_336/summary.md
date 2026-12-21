# PACS MVP multi-seed

- Seeds: [0, 1, 2]
- C: 0.1
- Drift: threshold, window=256, step=128, k=7.0

## Mean ± std

                   mean     std
target_acc       0.7197  0.0007
target_macro_f1  0.7140  0.0016
mean_pd_oracle   1.0492  0.0033
mean_pd_pseudo   1.0342  0.0029
spearman_oracle  0.9405  0.0206
spearman_pseudo  0.9405  0.0206
drift_delay      0.0000  0.0000
drift_fpr        0.0000  0.0000

## Per seed

 seed  source_val_acc  target_acc  target_macro_f1  mean_pd_oracle  mean_pd_pseudo  spearman_oracle  spearman_pseudo  drift_delay  drift_fpr  drift_threshold  n_source_train  n_source_val  n_target
    0           0.994      0.7206           0.7153          1.0455          1.0308           0.9286           0.9286            0        0.0           0.0035            1336           334      2344
    1           0.997      0.7193           0.7145          1.0503          1.0359           0.9286           0.9286            0        0.0           0.0038            1336           334      2344
    2           0.997      0.7193           0.7122          1.0519          1.0359           0.9643           0.9643            0        0.0           0.0032            1336           334      2344

Files: `per_seed.csv`, `per_class_by_seed.csv`, `per_class_mean.csv`, `seed_stability.png`.