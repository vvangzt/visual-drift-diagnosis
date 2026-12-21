# PACS MVP multi-seed

- Seeds: [0, 1, 2]
- C: 10.0
- Drift: threshold, window=256, step=128, k=7.0

## Mean ± std

                   mean     std
target_acc       0.7611  0.0012
target_macro_f1  0.7769  0.0010
mean_pd_oracle   0.8339  0.0034
mean_pd_pseudo   0.8173  0.0046
spearman_oracle  0.9167  0.0206
spearman_pseudo  0.8571  0.0357
drift_delay      0.0000  0.0000
drift_fpr        0.0000  0.0000

## Per seed

 seed  source_val_acc  target_acc  target_macro_f1  mean_pd_oracle  mean_pd_pseudo  spearman_oracle  spearman_pseudo  drift_delay  drift_fpr  drift_threshold  n_source_train  n_source_val  n_target
    0           0.994      0.7598           0.7778          0.8302          0.8122           0.9286           0.8214            0        0.0           0.0035            1336           334      2048
    1           0.997      0.7612           0.7769          0.8369          0.8209           0.8929           0.8929            0        0.0           0.0037            1336           334      2048
    2           0.997      0.7622           0.7759          0.8345          0.8189           0.9286           0.8571            0        0.0           0.0032            1336           334      2048

Files: `per_seed.csv`, `per_class_by_seed.csv`, `per_class_mean.csv`, `seed_stability.png`.