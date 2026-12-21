# M4 Label-free performance estimation

Source val acc: 0.9970; temperature: 1.1220

## MAE / RMSE

     method    mae   rmse
    atc_msp 0.4107 0.4608
atc_entropy 0.3583 0.4084
   temp_atc 0.4136 0.4629
        knn 0.0603 0.0837
     hybrid 0.0877 0.0918

## Per target/severity

      target  severity    n  true_acc  atc_msp  atc_entropy  temp_atc    knn  hybrid
     cartoon       0.0 2344    0.7526   0.8729       0.8332    0.8737 0.5810  0.6034
     cartoon       0.1 2344    0.3148   0.7082       0.6485    0.7137 0.2584  0.2244
     cartoon       0.2 2344    0.1975   0.7888       0.7304    0.7901 0.1965  0.1385
     cartoon       0.3 2344    0.1830   0.8153       0.7530    0.8174 0.1923  0.1302
art_painting       0.0 2048    0.7622   0.8623       0.8188    0.8623 0.6048  0.6341
art_painting       0.1 2048    0.3960   0.6714       0.6348    0.6797 0.3063  0.2878
art_painting       0.2 2048    0.2222   0.7759       0.7124    0.7769 0.2041  0.1494
art_painting       0.3 2048    0.2002   0.7998       0.7446    0.8027 0.1926  0.1324
      sketch       0.0 3929    0.7921   0.8572       0.8445    0.8654 0.6726  0.7184
      sketch       0.1 3929    0.3164   0.7264       0.6648    0.7312 0.2598  0.2239
      sketch       0.2 3929    0.2209   0.7943       0.7287    0.7946 0.1973  0.1388
      sketch       0.3 3929    0.2067   0.8203       0.7506    0.8198 0.1932  0.1307