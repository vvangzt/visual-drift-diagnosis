# M5 v2: stronger active acquisition

## Summary by budget

         method  budget  target_acc_mean  target_acc_std  recovery_mean  recovery_std  source_drop_mean
  class_entropy    0.01           0.7190          0.0350        -0.1590        0.1419             0.000
  class_entropy    0.05           0.9002          0.0558         0.6458        0.2367             0.001
  class_entropy    0.10           0.9423          0.0197         0.8338        0.0747             0.002
   class_random    0.01           0.8595          0.0535         0.4694        0.2338             0.001
   class_random    0.05           0.9326          0.0127         0.7915        0.0691             0.002
   class_random    0.10           0.9582          0.0031         0.9051        0.0231             0.003
cluster_entropy    0.01           0.7204          0.0116        -0.1542        0.0669             0.000
cluster_entropy    0.05           0.8308          0.0409         0.3400        0.1721             0.003
cluster_entropy    0.10           0.9608          0.0112         0.9159        0.0377             0.003
        coreset    0.01           0.8339          0.0429         0.3489        0.1956             0.000
        coreset    0.05           0.9261          0.0103         0.7624        0.0387             0.002
        coreset    0.10           0.9539          0.0142         0.8859        0.0501             0.003
        entropy    0.01           0.7247          0.0034        -0.1343        0.0223             0.000
        entropy    0.05           0.8951          0.0320         0.6262        0.1448             0.003
        entropy    0.10           0.9437          0.0281         0.8398        0.1116             0.003
         random    0.01           0.8706          0.0419         0.5132        0.1983             0.000
         random    0.05           0.9488          0.0096         0.8628        0.0340             0.002
         random    0.10           0.9608          0.0087         0.9161        0.0250             0.003
    slice_aware    0.01           0.8328          0.0200         0.3455        0.0896             0.001
    slice_aware    0.05           0.9272          0.0094         0.7665        0.0375             0.003
    slice_aware    0.10           0.9639          0.0065         0.9302        0.0156             0.003
 slice_aware_v2    0.01           0.8291          0.0406         0.3314        0.1703             0.002
 slice_aware_v2    0.05           0.9070          0.0121         0.6780        0.0517             0.003
 slice_aware_v2    0.10           0.9556          0.0132         0.8932        0.0451             0.003

## Base / oracle

 seed  base_target_acc  oracle_target_acc
    0           0.7526             0.9761
    1           0.7526             0.9829
    2           0.7594             0.9795