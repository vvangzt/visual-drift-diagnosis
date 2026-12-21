# PACS MVP

- Source → Target: **photo → art_painting**
- Backbone: `vit_base_patch14_dinov2.lvd142m` @ 336, frozen, l2-normalized
- Split: source_train=1336, source_val=334, target=2048
- Linear probe: source_val acc=0.9970, macro-F1=0.9969
- Target: acc=0.7622, macro-F1=0.7873
- Drift: window=256, step=128, detector=threshold
- Alarms: [9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23]; detection delay=0 windows; FPR=0.000
- Geometry: mean PD_c oracle=0.741, pseudo=0.716
- Spearman(PD_c, accuracy drop): oracle=0.964, pseudo=0.964
- Elapsed: 218.5s
