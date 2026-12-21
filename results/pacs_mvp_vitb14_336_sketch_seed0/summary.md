# PACS MVP

- Source → Target: **photo → sketch**
- Backbone: `vit_base_patch14_dinov2.lvd142m` @ 336, frozen, l2-normalized
- Split: source_train=1336, source_val=334, target=3929
- Linear probe: source_val acc=0.9970, macro-F1=0.9969
- Target: acc=0.7921, macro-F1=0.7087
- Drift: window=256, step=128, detector=threshold
- Alarms: [9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37]; detection delay=0 windows; FPR=0.000
- Geometry: mean PD_c oracle=1.126, pseudo=1.050
- Spearman(PD_c, accuracy drop): oracle=0.750, pseudo=0.600
- Elapsed: 303.3s
