# PACS MVP: resolution and C comparison

## Mean ± std

   setting target_acc        target_macro_f1        spearman_pseudo        mean_pd_oracle        mean_pd_pseudo        pd_pseudo_gap       
                 mean    std            mean    std            mean    std           mean    std           mean    std          mean    std
224 / C0.1     0.7274 0.0097          0.7058 0.0091          0.8810 0.0206         1.0506 0.0049         1.0325 0.0117        0.0181 0.0070
336 / C0.1     0.7197 0.0007          0.7140 0.0016          0.9405 0.0206         1.0492 0.0033         1.0342 0.0029        0.0150 0.0008
 336 / C10     0.7297 0.0030          0.7087 0.0026          0.9167 0.0412         1.0492 0.0033         1.0448 0.0041        0.0044 0.0025

## Per seed

   setting  seed  target_acc  target_macro_f1  spearman_pseudo  mean_pd_oracle  mean_pd_pseudo  pd_pseudo_gap
224 / C0.1     0      0.7317           0.7106           0.8929          1.0451          1.0202         0.0248
224 / C0.1     1      0.7342           0.7114           0.8929          1.0526          1.0339         0.0187
224 / C0.1     2      0.7163           0.6953           0.8571          1.0543          1.0434         0.0108
336 / C0.1     0      0.7206           0.7153           0.9286          1.0455          1.0308         0.0146
336 / C0.1     1      0.7193           0.7145           0.9286          1.0503          1.0359         0.0144
336 / C0.1     2      0.7193           0.7122           0.9643          1.0519          1.0359         0.0159
 336 / C10     0      0.7299           0.7105           0.8929          1.0455          1.0405         0.0050
 336 / C10     1      0.7325           0.7099           0.9643          1.0503          1.0486         0.0017
 336 / C10     2      0.7265           0.7057           0.8929          1.0519          1.0454         0.0065

Chosen main: **336 / C10** (best target accuracy, low variance).
Alternative: **336 / C0.1** (best macro-F1 and pseudo Spearman).
Fast baseline: **224 / C0.1**.