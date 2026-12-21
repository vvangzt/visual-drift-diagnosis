# TerraIncognita: single-source vs multi-source (ViT-B)

Multi-source = leave-one-location-out: 3 locations train, 1 location test.

## Multi-source folds

 target  n_target  target_acc  target_macro_f1  mean_pd_oracle  mean_pd_pseudo  spearman_oracle  spearman_pseudo  drift_delay  drift_fpr  drift_threshold  n_source_windows  n_target_windows  mode
     38      9767      0.4770           0.2585          0.7866          0.7576           0.3576           0.4667            0        0.0           0.0056                92                75 multi
     43      4019      0.6188           0.4084          0.7891          0.7369           0.2606           0.2606            0        0.0           0.0044               128                30 multi
     46      6119      0.5166           0.3712          0.6791          0.6626           0.8182           0.4303            0        0.0           0.0041               115                46 multi
    100      4879      0.5356           0.3824          0.7597          0.7761           0.4182           0.7333            0        0.0           0.0055               123                37 multi

## Single vs multi on L38/L43/L46

target  n_target  target_acc  target_macro_f1  mean_pd_oracle  mean_pd_pseudo  spearman_oracle  spearman_pseudo  drift_delay  drift_fpr  drift_threshold  n_source_windows  n_target_windows   mode
    38      9767      0.4851           0.3249          0.9134          0.8945           0.2727          -0.0182            0     0.0667           0.0032                29                75 single
    43      4019      0.3894           0.2658          1.0815          1.0279           0.0303           0.4303            0     0.0667           0.0031                29                30 single
    46      6119      0.4115           0.2627          0.9096          0.8908           0.2970           0.2606            0     0.0667           0.0031                29                46 single
    38      9767      0.4770           0.2585          0.7866          0.7576           0.3576           0.4667            0     0.0000           0.0056                92                75  multi
    43      4019      0.6188           0.4084          0.7891          0.7369           0.2606           0.2606            0     0.0000           0.0044               128                30  multi
    46      6119      0.5166           0.3712          0.6791          0.6626           0.8182           0.4303            0     0.0000           0.0041               115                46  multi
   100      4879      0.5356           0.3824          0.7597          0.7761           0.4182           0.7333            0     0.0000           0.0055               123                37  multi

Conclusion: multi-source improves target accuracy but geometry ranking is still inconsistent; label shift is only partly mitigated.