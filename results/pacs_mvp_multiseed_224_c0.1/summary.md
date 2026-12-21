# PACS MVP multi-seed

- Seeds: [0, 1, 2]
- C: 0.1
- Drift: threshold, window=256, step=128, k=7.0

## Mean ± std

                   mean     std
target_acc       0.7274  0.0097
target_macro_f1  0.7058  0.0091
mean_pd_oracle   1.0506  0.0049
mean_pd_pseudo   1.0325  0.0117
spearman_oracle  0.9524  0.0206
spearman_pseudo  0.8810  0.0206
drift_delay      0.0000  0.0000
drift_fpr        0.0000  0.0000

## Per seed

 seed  source_val_acc  target_acc  target_macro_f1  mean_pd_oracle  mean_pd_pseudo  spearman_oracle  spearman_pseudo  drift_delay  drift_fpr  drift_threshold  n_source_train  n_source_val  n_target
    0           0.994      0.7317           0.7106          1.0451          1.0202           0.9643           0.8929            0        0.0           0.0036            1336           334      2344
    1           0.997      0.7342           0.7114          1.0526          1.0339           0.9643           0.8929            0        0.0           0.0037            1336           334      2344
    2           0.997      0.7163           0.6953          1.0543          1.0434           0.9286           0.8571            0        0.0           0.0032            1336           334      2344

Files: `per_seed.csv`, `per_class_by_seed.csv`, `per_class_mean.csv`, `seed_stability.png`.