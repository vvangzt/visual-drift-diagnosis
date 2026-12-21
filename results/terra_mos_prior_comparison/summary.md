# TerraIncognita multi-source: EM prior correction

## Per-target comparison

target  n_target  target_acc  target_macro_f1  mean_pd_oracle  mean_pd_pseudo  spearman_oracle  spearman_pseudo  drift_delay  drift_fpr  drift_threshold  n_source_windows  n_target_windows     mode
    38      9767      0.4770           0.2585          0.7866          0.7576           0.3576           0.4667            0        0.0           0.0056                92                75 no_prior
    38      9767      0.4807           0.2500          0.7866          0.7638           0.4424           0.4667            0        0.0           0.0056                92                75 em_prior
    43      4019      0.6188           0.4084          0.7891          0.7369           0.2606           0.2606            0        0.0           0.0044               128                30 no_prior
    43      4019      0.6238           0.3896          0.7891          0.7891           0.3818           0.4545            0        0.0           0.0044               128                30 em_prior
    46      6119      0.5166           0.3712          0.6791          0.6626           0.8182           0.4303            0        0.0           0.0041               115                46 no_prior
    46      6119      0.5169           0.3798          0.6791          0.6612           0.8061           0.4545            0        0.0           0.0041               115                46 em_prior
   100      4879      0.5356           0.3824          0.7597          0.7761           0.4182           0.7333            0        0.0           0.0055               123                37 no_prior
   100      4879      0.5515           0.3907          0.7597          0.7785           0.4424           0.6970            0        0.0           0.0055               123                37 em_prior

Conclusion: EM prior correction gives small accuracy gains on some folds and improves L43 geometry ranking,
but macro-F1 and geometry are still unstable; prior correction is a partial mitigation, not a fix.