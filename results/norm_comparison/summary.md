# PACS MVP: L2 vs raw features

## Mean ± std

norm target_acc        target_macro_f1        spearman_pseudo        mean_pd_oracle        mean_pd_pseudo        pd_pseudo_gap       
           mean    std            mean    std            mean    std           mean    std           mean    std          mean    std
  L2     0.7297 0.0030          0.7087 0.0026          0.9167 0.0412         1.0492 0.0033         1.0448 0.0041        0.0044 0.0025
 raw     0.7304 0.0026          0.7089 0.0038          0.9048 0.0206         1.0332 0.0033         1.0312 0.0023        0.0020 0.0019

## Per seed

norm  seed  target_acc  target_macro_f1  spearman_pseudo  mean_pd_oracle  mean_pd_pseudo  pd_pseudo_gap
  L2     0      0.7299           0.7105           0.8929          1.0455          1.0405         0.0050
  L2     1      0.7325           0.7099           0.9643          1.0503          1.0486         0.0017
  L2     2      0.7265           0.7057           0.8929          1.0519          1.0454         0.0065
 raw     0      0.7304           0.7082           0.8929          1.0295          1.0288         0.0007
 raw     1      0.7329           0.7130           0.9286          1.0343          1.0333         0.0010
 raw     2      0.7278           0.7054           0.8929          1.0357          1.0315         0.0042

Conclusion: differences are small. Keep L2 as main (better pseudo rank correlation,
scale-normalized geometry); raw is a robustness check.