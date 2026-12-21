# PACS MVP multi-seed

- Seeds: [0, 1, 2]
- C: 10.0
- Drift: threshold, window=256, step=128, k=7.0

## Mean ± std

                   mean     std
target_acc       0.7297  0.0030
target_macro_f1  0.7087  0.0026
mean_pd_oracle   1.0492  0.0033
mean_pd_pseudo   1.0448  0.0041
spearman_oracle  0.9167  0.0412
spearman_pseudo  0.9167  0.0412
drift_delay      0.0000  0.0000
drift_fpr        0.0000  0.0000

## Per seed

 seed  source_val_acc  target_acc  target_macro_f1  mean_pd_oracle  mean_pd_pseudo  spearman_oracle  spearman_pseudo  drift_delay  drift_fpr  drift_threshold  n_source_train  n_source_val  n_target
    0           0.994      0.7299           0.7105          1.0455          1.0405           0.8929           0.8929            0        0.0           0.0035            1336           334      2344
    1           0.997      0.7325           0.7099          1.0503          1.0486           0.9643           0.9643            0        0.0           0.0038            1336           334      2344
    2           0.997      0.7265           0.7057          1.0519          1.0454           0.8929           0.8929            0        0.0           0.0032            1336           334      2344

Files: `per_seed.csv`, `per_class_by_seed.csv`, `per_class_mean.csv`, `seed_stability.png`.