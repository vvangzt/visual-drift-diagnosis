# M4 v3: leave-one-corruption-family-out robustness

- Clean source_val acc: 0.9970; 20 target conditions, corruption family held out from calibration

## LOCO MAE / RMSE

              method    mae   rmse    bias
 avg_atc_ent_knn_aug 0.0390 0.0472 -0.0390
avg_atc_ent_iso_dist 0.0444 0.0668  0.0444
         atc_entropy 0.0572 0.0627  0.0286
             atc_msp 0.0705 0.0767  0.0641
    lin_atc_msp_dist 0.0787 0.0870  0.0729
    lin_atc_ent_dist 0.0829 0.0914  0.0729
       iso_cond_dist 0.0865 0.1623  0.0602
        knn_aug_loco 0.1065 0.1075 -0.1065
    iso_cond_atc_ent 0.1516 0.1867  0.1516
           knn_synth 0.1600 0.1604 -0.1600
 ridge_quad_atc_dist 0.1649 0.2047  0.1649

## MAE by held-out family

    corruption  atc_entropy  atc_msp  knn_synth  knn_aug_loco  lin_atc_ent_dist  lin_atc_msp_dist  ridge_quad_atc_dist  iso_cond_atc_ent  iso_cond_dist  avg_atc_ent_knn_aug  avg_atc_ent_iso_dist
      contrast        0.048    0.070      0.165         0.114             0.086             0.083                0.091             0.088          0.024                0.033                 0.012
 gaussian_blur        0.061    0.095      0.157         0.099             0.115             0.108                0.133             0.123          0.019                0.019                 0.025
gaussian_noise        0.057    0.029      0.159         0.104             0.028             0.024                0.331             0.289          0.289                0.081                 0.116
          jpeg        0.063    0.089      0.160         0.109             0.103             0.099                0.104             0.107          0.014                0.023                 0.024

## Clean target (calibration on all source conditions)

 true_acc  atc_entropy  atc_msp  knn_synth  knn_aug_all  lin_atc_ent_dist_all  iso_cond_dist_all  avg_atc_ent_knn_aug_all  avg_atc_ent_iso_dist_all
     0.75       0.7986   0.8242     0.5877        0.646                0.8383             0.7307                   0.7223                    0.7647
