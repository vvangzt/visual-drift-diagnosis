# PACS MVP

- Source → Target: **photo → cartoon**
- Backbone: `vit_small_patch14_dinov2.lvd142m` @ 224, frozen, L2-normalized
- Split: source_train=1336, source_val=334, target=2344
- Linear probe: source_val acc=0.9970, macro-F1=0.9969
- Target: acc=0.7210, macro-F1=0.6941
- Drift: window=256, step=128, ADWIN delta=0.002
- Alarms: []; detection delay=None windows; FPR=0.000
- Geometry: mean PD_c oracle=1.052, pseudo=1.048
- Spearman(PD_c, accuracy drop): oracle=0.714, pseudo=0.714
- Elapsed: 49.3s
