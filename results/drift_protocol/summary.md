# M1 streaming drift protocol stress test

Scenarios: abrupt (2084 source -> 4096 target), gradual (1024 source -> 2048 linear mixture -> 2048 target), recovery (1024 source -> 2048 target -> 1024 source).
Threshold calibrated on a separate source stream; delay measured in samples from drift onset.

## Overall

scenario  window  step  detector       param  n_trials  detection_rate  delay_mean  delay_median  delay_std  delay_mid_mean  source_fpr_mean recovery_rate  recovery_delay_mean  post_recovery_fpr_mean  cal_fpr_mean
  abrupt     256   128     adwin delta=0.002        18             0.0         NaN           NaN        NaN             NaN            0.000           NaN                  NaN                     NaN           NaN
  abrupt     256   128 threshold         k=5        18             1.0     135.111         128.0     30.170         135.111            0.000           NaN                  NaN                     NaN           0.0
  abrupt     256   128 threshold         k=7        18             1.0     142.222         128.0     41.393         142.222            0.000           NaN                  NaN                     NaN           0.0
  abrupt     256   256     adwin delta=0.002        18             0.0         NaN           NaN        NaN             NaN            0.000           NaN                  NaN                     NaN           NaN
  abrupt     256   256 threshold         k=5        18             1.0     256.000         256.0      0.000         256.000            0.014           NaN                  NaN                     NaN           0.0
  abrupt     256   256 threshold         k=7        18             1.0     256.000         256.0      0.000         256.000            0.007           NaN                  NaN                     NaN           0.0
  abrupt     512   256     adwin delta=0.002        18             0.0         NaN           NaN        NaN             NaN            0.000           NaN                  NaN                     NaN           NaN
  abrupt     512   256 threshold         k=5        18             1.0     256.000         256.0      0.000         256.000            0.000           NaN                  NaN                     NaN           0.0
  abrupt     512   256 threshold         k=7        18             1.0     256.000         256.0      0.000         256.000            0.000           NaN                  NaN                     NaN           0.0
 gradual     256   128     adwin delta=0.002        18             0.0         NaN           NaN        NaN             NaN            0.000           NaN                  NaN                     NaN           NaN
 gradual     256   128 threshold         k=5        18             1.0     711.111         512.0    314.217         135.111            0.000           NaN                  NaN                     NaN           0.0
 gradual     256   128 threshold         k=7        18             1.0     775.111         640.0    314.983         142.222            0.000           NaN                  NaN                     NaN           0.0
 gradual     256   256     adwin delta=0.002        18             0.0         NaN           NaN        NaN             NaN            0.000           NaN                  NaN                     NaN           NaN
 gradual     256   256 threshold         k=5        18             1.0     739.556         640.0    261.791         256.000            0.000           NaN                  NaN                     NaN           0.0
 gradual     256   256 threshold         k=7        18             1.0     853.333         768.0    411.853         298.667            0.000           NaN                  NaN                     NaN           0.0
 gradual     512   256     adwin delta=0.002        18             0.0         NaN           NaN        NaN             NaN            0.000           NaN                  NaN                     NaN           NaN
 gradual     512   256 threshold         k=5        18             1.0     696.889         512.0    229.067         256.000            0.000           NaN                  NaN                     NaN           0.0
 gradual     512   256 threshold         k=7        18             1.0     739.556         768.0    246.626         256.000            0.000           NaN                  NaN                     NaN           0.0
recovery     256   128 threshold         k=5        18             1.0     135.111         128.0     30.170         135.111            0.000           1.0                256.0                     0.0           0.0
recovery     256   128 threshold         k=7        18             1.0     149.333         128.0     49.086         149.333            0.000           1.0                256.0                     0.0           0.0
recovery     256   256 threshold         k=5        18             1.0     256.000         256.0      0.000         256.000            0.000           1.0                256.0                     0.0           0.0
recovery     256   256 threshold         k=7        18             1.0     256.000         256.0      0.000         256.000            0.000           1.0                256.0                     0.0           0.0
recovery     512   256 threshold         k=5        18             1.0     256.000         256.0      0.000         256.000            0.000           1.0                512.0                     0.0           0.0
recovery     512   256 threshold         k=7        18             1.0     256.000         256.0      0.000         256.000            0.000           1.0                512.0                     0.0           0.0

## Per dataset

    dataset scenario  window  step  detector       param  n_trials  detection_rate  delay_mean  delay_median  delay_std  delay_mid_mean  source_fpr_mean recovery_rate  recovery_delay_mean  post_recovery_fpr_mean  cal_fpr_mean
office_home   abrupt     256   128     adwin delta=0.002         9             0.0         NaN           NaN        NaN             NaN            0.000           NaN                  NaN                     NaN           NaN
office_home   abrupt     256   128 threshold         k=5         9             1.0     142.222         128.0     42.667         142.222            0.000           NaN                  NaN                     NaN           0.0
office_home   abrupt     256   128 threshold         k=7         9             1.0     156.444         128.0     56.443         156.444            0.000           NaN                  NaN                     NaN           0.0
office_home   abrupt     256   256     adwin delta=0.002         9             0.0         NaN           NaN        NaN             NaN            0.000           NaN                  NaN                     NaN           NaN
office_home   abrupt     256   256 threshold         k=5         9             1.0     256.000         256.0      0.000         256.000            0.000           NaN                  NaN                     NaN           0.0
office_home   abrupt     256   256 threshold         k=7         9             1.0     256.000         256.0      0.000         256.000            0.000           NaN                  NaN                     NaN           0.0
office_home   abrupt     512   256     adwin delta=0.002         9             0.0         NaN           NaN        NaN             NaN            0.000           NaN                  NaN                     NaN           NaN
office_home   abrupt     512   256 threshold         k=5         9             1.0     256.000         256.0      0.000         256.000            0.000           NaN                  NaN                     NaN           0.0
office_home   abrupt     512   256 threshold         k=7         9             1.0     256.000         256.0      0.000         256.000            0.000           NaN                  NaN                     NaN           0.0
office_home  gradual     256   128     adwin delta=0.002         9             0.0         NaN           NaN        NaN             NaN            0.000           NaN                  NaN                     NaN           NaN
office_home  gradual     256   128 threshold         k=5         9             1.0     924.444        1024.0    318.575         142.222            0.000           NaN                  NaN                     NaN           0.0
office_home  gradual     256   128 threshold         k=7         9             1.0     981.333        1152.0    326.337         156.444            0.000           NaN                  NaN                     NaN           0.0
office_home  gradual     256   256     adwin delta=0.002         9             0.0         NaN           NaN        NaN             NaN            0.000           NaN                  NaN                     NaN           NaN
office_home  gradual     256   256 threshold         k=5         9             1.0     938.667        1024.0    221.703         256.000            0.000           NaN                  NaN                     NaN           0.0
office_home  gradual     256   256 threshold         k=7         9             1.0    1137.778        1280.0    407.014         341.333            0.000           NaN                  NaN                     NaN           0.0
office_home  gradual     512   256     adwin delta=0.002         9             0.0         NaN           NaN        NaN             NaN            0.000           NaN                  NaN                     NaN           NaN
office_home  gradual     512   256 threshold         k=5         9             1.0     824.889        1024.0    248.787         256.000            0.000           NaN                  NaN                     NaN           0.0
office_home  gradual     512   256 threshold         k=7         9             1.0     881.778        1024.0    259.531         256.000            0.000           NaN                  NaN                     NaN           0.0
office_home recovery     256   128 threshold         k=5         9             1.0     142.222         128.0     42.667         142.222            0.000           1.0                256.0                     0.0           0.0
office_home recovery     256   128 threshold         k=7         9             1.0     170.667         128.0     64.000         170.667            0.000           1.0                256.0                     0.0           0.0
office_home recovery     256   256 threshold         k=5         9             1.0     256.000         256.0      0.000         256.000            0.000           1.0                256.0                     0.0           0.0
office_home recovery     256   256 threshold         k=7         9             1.0     256.000         256.0      0.000         256.000            0.000           1.0                256.0                     0.0           0.0
office_home recovery     512   256 threshold         k=5         9             1.0     256.000         256.0      0.000         256.000            0.000           1.0                512.0                     0.0           0.0
office_home recovery     512   256 threshold         k=7         9             1.0     256.000         256.0      0.000         256.000            0.000           1.0                512.0                     0.0           0.0
       pacs   abrupt     256   128     adwin delta=0.002         9             0.0         NaN           NaN        NaN             NaN            0.000           NaN                  NaN                     NaN           NaN
       pacs   abrupt     256   128 threshold         k=5         9             1.0     128.000         128.0      0.000         128.000            0.000           NaN                  NaN                     NaN           0.0
       pacs   abrupt     256   128 threshold         k=7         9             1.0     128.000         128.0      0.000         128.000            0.000           NaN                  NaN                     NaN           0.0
       pacs   abrupt     256   256     adwin delta=0.002         9             0.0         NaN           NaN        NaN             NaN            0.000           NaN                  NaN                     NaN           NaN
       pacs   abrupt     256   256 threshold         k=5         9             1.0     256.000         256.0      0.000         256.000            0.028           NaN                  NaN                     NaN           0.0
       pacs   abrupt     256   256 threshold         k=7         9             1.0     256.000         256.0      0.000         256.000            0.014           NaN                  NaN                     NaN           0.0
       pacs   abrupt     512   256     adwin delta=0.002         9             0.0         NaN           NaN        NaN             NaN            0.000           NaN                  NaN                     NaN           NaN
       pacs   abrupt     512   256 threshold         k=5         9             1.0     256.000         256.0      0.000         256.000            0.000           NaN                  NaN                     NaN           0.0
       pacs   abrupt     512   256 threshold         k=7         9             1.0     256.000         256.0      0.000         256.000            0.000           NaN                  NaN                     NaN           0.0
       pacs  gradual     256   128     adwin delta=0.002         9             0.0         NaN           NaN        NaN             NaN            0.000           NaN                  NaN                     NaN           NaN
       pacs  gradual     256   128 threshold         k=5         9             1.0     497.778         512.0     76.918         128.000            0.000           NaN                  NaN                     NaN           0.0
       pacs  gradual     256   128 threshold         k=7         9             1.0     568.889         640.0     92.990         128.000            0.000           NaN                  NaN                     NaN           0.0
       pacs  gradual     256   256     adwin delta=0.002         9             0.0         NaN           NaN        NaN             NaN            0.000           NaN                  NaN                     NaN           NaN
       pacs  gradual     256   256 threshold         k=5         9             1.0     540.444         512.0     85.333         256.000            0.000           NaN                  NaN                     NaN           0.0
       pacs  gradual     256   256 threshold         k=7         9             1.0     568.889         512.0    112.885         256.000            0.000           NaN                  NaN                     NaN           0.0
       pacs  gradual     512   256     adwin delta=0.002         9             0.0         NaN           NaN        NaN             NaN            0.000           NaN                  NaN                     NaN           NaN
       pacs  gradual     512   256 threshold         k=5         9             1.0     568.889         512.0    112.885         256.000            0.000           NaN                  NaN                     NaN           0.0
       pacs  gradual     512   256 threshold         k=7         9             1.0     597.333         512.0    128.000         256.000            0.000           NaN                  NaN                     NaN           0.0
       pacs recovery     256   128 threshold         k=5         9             1.0     128.000         128.0      0.000         128.000            0.000           1.0                256.0                     0.0           0.0
       pacs recovery     256   128 threshold         k=7         9             1.0     128.000         128.0      0.000         128.000            0.000           1.0                256.0                     0.0           0.0
       pacs recovery     256   256 threshold         k=5         9             1.0     256.000         256.0      0.000         256.000            0.000           1.0                256.0                     0.0           0.0
       pacs recovery     256   256 threshold         k=7         9             1.0     256.000         256.0      0.000         256.000            0.000           1.0                256.0                     0.0           0.0
       pacs recovery     512   256 threshold         k=5         9             1.0     256.000         256.0      0.000         256.000            0.000           1.0                512.0                     0.0           0.0
       pacs recovery     512   256 threshold         k=7         9             1.0     256.000         256.0      0.000         256.000            0.000           1.0                512.0                     0.0           0.0
