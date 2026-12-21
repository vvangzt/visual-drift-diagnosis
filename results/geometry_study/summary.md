# Geometry diagnostic study (DINOv2 ViT-B/14 @336, L2)

- Total class-condition points: 795
- Datasets: PACS clean (3 targets × 3 seeds), PACS corruption (clean + 20 conditions), Office-Home (3 targets × 3 seeds, 65 classes)

## Spearman with accuracy drop (all classes, oracle)

        dataset   mode metric subset  n_conditions  n_classes_mean  spearman_mean  spearman_std  spearman_median
     pacs_clean oracle     pd    all             9             7.0          0.913         0.097            0.964
     pacs_clean oracle    cos    all             9             7.0          0.444         0.083            0.464
     pacs_clean oracle    euc    all             9             7.0          0.837         0.101            0.893
     pacs_clean oracle fisher    all             9             7.0          0.897         0.085            0.929
     pacs_clean oracle    mmd    all             9             7.0          0.893         0.051            0.893
pacs_corruption oracle     pd    all            21             7.0          0.980         0.032            1.000
pacs_corruption oracle    cos    all            21             7.0          0.383         0.114            0.464
pacs_corruption oracle    euc    all            21             7.0          0.891         0.030            0.893
pacs_corruption oracle fisher    all            21             7.0          0.942         0.032            0.964
pacs_corruption oracle    mmd    all            21             7.0          0.891         0.046            0.893
    office_home oracle     pd    all             9            65.0          0.227         0.088            0.193
    office_home oracle    cos    all             9            65.0          0.379         0.097            0.360
    office_home oracle    euc    all             9            65.0          0.314         0.094            0.306
    office_home oracle fisher    all             9            65.0          0.174         0.103            0.161
    office_home oracle    mmd    all             9            65.0          0.280         0.087            0.285

## Spearman with accuracy drop (all classes, pseudo)

        dataset   mode metric subset  n_conditions  n_classes_mean  spearman_mean  spearman_std  spearman_median
     pacs_clean pseudo     pd    all             9           6.667          0.862         0.153            0.964
     pacs_clean pseudo    cos    all             9           6.667          0.093         0.077            0.036
     pacs_clean pseudo    euc    all             9           6.667          0.826         0.138            0.857
     pacs_clean pseudo fisher    all             9           6.667          0.858         0.150            0.964
     pacs_clean pseudo    mmd    all             9           6.667          0.887         0.114            0.964
pacs_corruption pseudo     pd    all            21           6.857          0.955         0.048            0.964
pacs_corruption pseudo    cos    all            21           6.857          0.085         0.259            0.179
pacs_corruption pseudo    euc    all            21           6.857          0.907         0.046            0.929
pacs_corruption pseudo fisher    all            21           6.857          0.934         0.047            0.964
pacs_corruption pseudo    mmd    all            21           6.857          0.936         0.041            0.943
    office_home pseudo     pd    all             9          65.000          0.146         0.133            0.138
    office_home pseudo    cos    all             9          65.000          0.267         0.046            0.286
    office_home pseudo    euc    all             9          65.000          0.232         0.094            0.258
    office_home pseudo fisher    all             9          65.000          0.120         0.136            0.126
    office_home pseudo    mmd    all             9          65.000          0.226         0.103            0.263

## Non-ceiling subset (acc_drop >= 0.01, oracle)

        dataset   mode metric       subset  n_conditions  n_classes_mean  spearman_mean  spearman_std  spearman_median
     pacs_clean oracle     pd drop_ge_0.01             9           5.667          0.895         0.092            0.900
     pacs_clean oracle    cos drop_ge_0.01             9           5.667          0.630         0.170            0.536
     pacs_clean oracle    euc drop_ge_0.01             9           5.667          0.867         0.125            0.900
     pacs_clean oracle fisher drop_ge_0.01             9           5.667          0.862         0.061            0.900
     pacs_clean oracle    mmd drop_ge_0.01             9           5.667          0.923         0.062            0.900
pacs_corruption oracle     pd drop_ge_0.01            21           5.571          0.973         0.041            1.000
pacs_corruption oracle    cos drop_ge_0.01            21           5.571          0.337         0.234            0.500
pacs_corruption oracle    euc drop_ge_0.01            21           5.571          0.937         0.083            1.000
pacs_corruption oracle fisher drop_ge_0.01            21           5.571          0.902         0.040            0.900
pacs_corruption oracle    mmd drop_ge_0.01            21           5.571          0.916         0.088            0.900
    office_home oracle     pd drop_ge_0.01             9          46.889          0.258         0.128            0.237
    office_home oracle    cos drop_ge_0.01             9          46.889          0.541         0.077            0.557
    office_home oracle    euc drop_ge_0.01             9          46.889          0.460         0.072            0.461
    office_home oracle fisher drop_ge_0.01             9          46.889          0.239         0.127            0.232
    office_home oracle    mmd drop_ge_0.01             9          46.889          0.420         0.083            0.373

## AUROC for failure detection (acc_drop >= 0.1, oracle)

        dataset   mode metric  threshold  n_conditions  mean_positive_classes  auroc_mean  auroc_std
     pacs_clean oracle     pd        0.1             9                  2.444       0.972      0.039
     pacs_clean oracle    cos        0.1             9                  2.444       0.815      0.098
     pacs_clean oracle    euc        0.1             9                  2.444       0.967      0.047
     pacs_clean oracle fisher        0.1             9                  2.444       0.950      0.045
     pacs_clean oracle    mmd        0.1             9                  2.444       0.978      0.042
pacs_corruption oracle     pd        0.1            21                  2.905       0.990      0.029
pacs_corruption oracle    cos        0.1            21                  2.905       0.640      0.253
pacs_corruption oracle    euc        0.1            21                  2.905       0.963      0.099
pacs_corruption oracle fisher        0.1            21                  2.905       0.938      0.049
pacs_corruption oracle    mmd        0.1            21                  2.905       0.948      0.082
    office_home oracle     pd        0.1             9                 27.000       0.618      0.074
    office_home oracle    cos        0.1             9                 27.000       0.735      0.050
    office_home oracle    euc        0.1             9                 27.000       0.683      0.050
    office_home oracle fisher        0.1             9                 27.000       0.583      0.069
    office_home oracle    mmd        0.1             9                 27.000       0.661      0.057

## Rank fusion (all classes, oracle)

        dataset   mode            fusion  n_conditions  spearman_mean  spearman_std
     pacs_clean oracle            pd_cos             9          0.788         0.052
     pacs_clean oracle            pd_mmd             9          0.936         0.045
     pacs_clean oracle           cos_mmd             9          0.701         0.051
     pacs_clean oracle        pd_cos_mmd             9          0.879         0.057
     pacs_clean oracle pd_cos_fisher_mmd             9          0.931         0.042
pacs_corruption oracle            pd_cos            21          0.793         0.059
pacs_corruption oracle            pd_mmd            21          0.952         0.030
pacs_corruption oracle           cos_mmd            21          0.671         0.067
pacs_corruption oracle        pd_cos_mmd            21          0.886         0.045
pacs_corruption oracle pd_cos_fisher_mmd            21          0.934         0.045
    office_home oracle            pd_cos             9          0.361         0.084
    office_home oracle            pd_mmd             9          0.265         0.081
    office_home oracle           cos_mmd             9          0.347         0.087
    office_home oracle        pd_cos_mmd             9          0.332         0.081
    office_home oracle pd_cos_fisher_mmd             9          0.296         0.078

## Metric relations

        dataset  rho_pd_cos  rho_log_pd_cos_vs_log_source_intra  rho_source_intra_vs_acc_drop  n_points
     pacs_clean       0.452                              -0.664                        -0.533        63
pacs_corruption       0.425                              -0.682                        -0.584       147
    office_home       0.661                              -0.774                         0.069       585