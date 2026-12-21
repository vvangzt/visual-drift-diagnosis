# PACS MVP multi-seed

- Seeds: [0, 1, 2]
- C: 1.0
- Drift: threshold, window=256, step=128, k=7.0

## Mean ± std

                   mean     std
target_acc       0.7630  0.0033
target_macro_f1  0.7856  0.0018
mean_pd_oracle   0.7444  0.0031
mean_pd_pseudo   0.7184  0.0029
spearman_oracle  0.9524  0.0206
spearman_pseudo  0.9524  0.0206
drift_delay      0.0000  0.0000
drift_fpr        0.0000  0.0000

## Per seed

 seed  source_val_acc  target_acc  target_macro_f1  mean_pd_oracle  mean_pd_pseudo  spearman_oracle  spearman_pseudo  drift_delay  drift_fpr  drift_threshold  n_source_train  n_source_val  n_target
    0           0.997      0.7622           0.7873          0.7410          0.7156           0.9643           0.9643            0        0.0           0.0035            1336           334      2048
    1           0.997      0.7666           0.7856          0.7472          0.7215           0.9286           0.9286            0        0.0           0.0036            1336           334      2048
    2           0.997      0.7603           0.7838          0.7449          0.7182           0.9643           0.9643            0        0.0           0.0032            1336           334      2048

Files: `per_seed.csv`, `per_class_by_seed.csv`, `per_class_mean.csv`, `seed_stability.png`.