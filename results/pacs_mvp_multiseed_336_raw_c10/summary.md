# PACS MVP multi-seed

- Seeds: [0, 1, 2]
- C: 10.0
- Drift: threshold, window=256, step=128, k=7.0

## Mean ± std

                   mean     std
target_acc       0.7304  0.0026
target_macro_f1  0.7089  0.0038
mean_pd_oracle   1.0332  0.0033
mean_pd_pseudo   1.0312  0.0023
spearman_oracle  0.9048  0.0206
spearman_pseudo  0.9048  0.0206
drift_delay      0.0000  0.0000
drift_fpr        0.0000  0.0000

## Per seed

 seed  source_val_acc  target_acc  target_macro_f1  mean_pd_oracle  mean_pd_pseudo  spearman_oracle  spearman_pseudo  drift_delay  drift_fpr  drift_threshold  n_source_train  n_source_val  n_target
    0           0.994      0.7304           0.7082          1.0295          1.0288           0.8929           0.8929            0        0.0           0.0035            1336           334      2344
    1           0.997      0.7329           0.7130          1.0343          1.0333           0.9286           0.9286            0        0.0           0.0039            1336           334      2344
    2           0.997      0.7278           0.7054          1.0357          1.0315           0.8929           0.8929            0        0.0           0.0033            1336           334      2344

Files: `per_seed.csv`, `per_class_by_seed.csv`, `per_class_mean.csv`, `seed_stability.png`.