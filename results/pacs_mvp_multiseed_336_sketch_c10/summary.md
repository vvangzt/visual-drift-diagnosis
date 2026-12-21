# PACS MVP multi-seed

- Seeds: [0, 1, 2]
- C: 10.0
- Drift: threshold, window=256, step=128, k=7.0

## Mean ± std

                   mean     std
target_acc       0.7674  0.0036
target_macro_f1  0.6648  0.0066
mean_pd_oracle   1.2368  0.0037
mean_pd_pseudo   1.1544  0.0051
spearman_oracle  0.5714  0.0000
spearman_pseudo  0.3143  0.0000
drift_delay      0.0000  0.0000
drift_fpr        0.0000  0.0000

## Per seed

 seed  source_val_acc  target_acc  target_macro_f1  mean_pd_oracle  mean_pd_pseudo  spearman_oracle  spearman_pseudo  drift_delay  drift_fpr  drift_threshold  n_source_train  n_source_val  n_target
    0           0.994      0.7661           0.6589          1.2326          1.1491           0.5714           0.3143            0        0.0           0.0035            1336           334      3929
    1           0.997      0.7714           0.6636          1.2389          1.1549           0.5714           0.3143            0        0.0           0.0038            1336           334      3929
    2           0.997      0.7646           0.6719          1.2390          1.1592           0.5714           0.3143            0        0.0           0.0033            1336           334      3929

Files: `per_seed.csv`, `per_class_by_seed.csv`, `per_class_mean.csv`, `seed_stability.png`.