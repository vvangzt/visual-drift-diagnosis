# PACS MVP

- Source → Target: **photo → cartoon**
- Backbone: `vit_small_patch14_dinov2.lvd142m` @ 336, frozen, L2-normalized
- Split: source_train=1336, source_val=334, target=2344
- Linear probe: source_val acc=0.9940, macro-F1=0.9937
- Target: acc=0.7206, macro-F1=0.7153
- Drift: window=256, step=128, detector=threshold
- Alarms: [9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25]; detection delay=0 windows; FPR=0.000
- Geometry: mean PD_c oracle=1.045, pseudo=1.031
- Spearman(PD_c, accuracy drop): oracle=0.929, pseudo=0.929
- Elapsed: 101.9s
