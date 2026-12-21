# TerraIncognita: full vs common 4-class (ViT-B)

Common classes: empty, opossum, rabbit, raccoon (>=50 samples in every location).

## Per-target comparison

target  n_target  target_acc  target_macro_f1  mean_pd_oracle  mean_pd_pseudo  spearman_oracle  spearman_pseudo  drift_delay  drift_fpr  drift_threshold  n_source_windows  n_target_windows    mode
    38      9767      0.4770           0.2585          0.7866          0.7576           0.3576           0.4667            0        0.0           0.0056                92                75    full
    38      6288      0.4733           0.3669          0.7496          0.7952           1.0000           0.4000            0        0.0           0.0036                59                48 common4
    43      4019      0.6188           0.4084          0.7891          0.7369           0.2606           0.2606            0        0.0           0.0044               128                30    full
    43      1802      0.7236           0.6256          0.7682          0.7731           0.4000           0.4000            0        0.0           0.0046                87                13 common4
    46      6119      0.5166           0.3712          0.6791          0.6626           0.8182           0.4303            0        0.0           0.0041               115                46    full
    46      4093      0.5597           0.5318          0.6758          0.6840           0.0000          -0.6000            0        0.0           0.0058                73                30 common4
   100      4879      0.5356           0.3824          0.7597          0.7761           0.4182           0.7333            0        0.0           0.0055               123                37    full
   100      3814      0.6877           0.5212          0.7344          0.7148           0.4000           0.8000            0        0.0           0.0044                75                28 common4

Conclusion: common-class restriction improves classification, but geometry ranking remains unstable,
especially on L46. This confirms the method's boundary under location label shift.