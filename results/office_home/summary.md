# Office-Home external validation (DINOv2 ViT-B/14 @336, C=1)

- Source: real_world; targets: art, clipart, product; seeds: [0, 1, 2]
- Classes: >= 10 samples in both source and target

## Target summary (clean target; 3-seed mean)

 target  n_classes  n_target  label_shift_tv  source_val_acc  target_acc_mean  target_acc_std  target_macro_f1_mean  target_macro_f1_std  rho_oracle_mean  rho_pseudo_mean  rho_pseudo_std  mean_pd_oracle  mean_pd_pseudo  drift_delay_mean  drift_fpr_mean
    art         65      2427          0.1799          0.9266           0.8195          0.0041                0.7959               0.0046           0.2911           0.2304          0.0800          0.4729          0.4486               0.0             0.0
clipart         65      4365          0.1752          0.9266           0.7246          0.0072                0.7369               0.0059           0.1525          -0.0127          0.0293          0.7174          0.6851               0.0             0.0
product         65      4439          0.1435          0.9266           0.8952          0.0010                0.8970               0.0008           0.2365           0.2217          0.1224          0.5113          0.4991               0.0             0.0

## M4 estimation error (clean + feature-noise severities)

     method    mae   rmse    bias
        knn 0.0294 0.0495  0.0207
     hybrid 0.0340 0.0605  0.0248
    atc_msp 0.1121 0.1701 -0.0903
   temp_atc 0.1203 0.1816 -0.1053
atc_entropy 0.1397 0.2034 -0.1344

## Clean target estimation per seed

 target  seed  true_acc  atc_msp  atc_entropy  temp_atc    knn  hybrid
    art     0    0.8183   0.7792       0.7515    0.7750 0.8440  0.8750
    art     1    0.8162   0.7569       0.7268    0.7474 0.8458  0.8658
    art     2    0.8241   0.7548       0.7095    0.7400 0.8478  0.8624
clipart     0    0.7299   0.7313       0.6871    0.7207 0.8798  0.9176
clipart     1    0.7274   0.6903       0.6625    0.6820 0.8802  0.9118
clipart     2    0.7164   0.6926       0.6451    0.6758 0.8830  0.9113
product     0    0.8950   0.9072       0.8921    0.9022 0.9127  0.9447
product     1    0.8943   0.8835       0.8793    0.8802 0.9116  0.9284
product     2    0.8964   0.8795       0.8673    0.8752 0.9125  0.9214
