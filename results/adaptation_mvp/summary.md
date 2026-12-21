# M5 Budget-constrained adaptation

PACS photo -> cartoon, ViT-B/14 frozen features, Linear Probe adaptation.
Budget = % of target unlabeled pool; test on held-out target split.

## Summary by budget

     method  budget  target_acc_mean  target_acc_std  recovery_mean  recovery_std  source_drop_mean  source_drop_std
    coreset    0.01           0.8339          0.0429         0.3489        0.1956             0.000           0.0000
    coreset    0.05           0.9261          0.0103         0.7624        0.0387             0.002           0.0017
    coreset    0.10           0.9539          0.0142         0.8859        0.0501             0.003           0.0000
    entropy    0.01           0.7247          0.0034        -0.1343        0.0223             0.000           0.0000
    entropy    0.05           0.8951          0.0320         0.6262        0.1448             0.003           0.0000
    entropy    0.10           0.9437          0.0281         0.8398        0.1116             0.003           0.0000
     random    0.01           0.8706          0.0419         0.5132        0.1983             0.000           0.0000
     random    0.05           0.9488          0.0096         0.8628        0.0340             0.002           0.0017
     random    0.10           0.9608          0.0087         0.9161        0.0250             0.003           0.0000
slice_aware    0.01           0.8328          0.0200         0.3455        0.0896             0.001           0.0017
slice_aware    0.05           0.9272          0.0094         0.7665        0.0375             0.003           0.0000
slice_aware    0.10           0.9639          0.0065         0.9302        0.0156             0.003           0.0000

## Base / oracle

 seed  base_target_acc  oracle_target_acc  base_source_acc  oracle_source_acc
    0           0.7526             0.9761            0.997              0.994
    1           0.7526             0.9829            0.997              0.994
    2           0.7594             0.9795            0.997              0.994