# PACS MVP: cartoon vs art_painting vs sketch

Same configuration: DINOv2 ViT-S/14 @336, L2, C=10, threshold k=7.

## Mean ± std

      target target_acc        target_macro_f1        spearman_pseudo        mean_pd_oracle        mean_pd_pseudo        pd_pseudo_gap       
                   mean    std            mean    std            mean    std           mean    std           mean    std          mean    std
art_painting     0.7630 0.0033          0.7856 0.0018          0.9524 0.0206         0.7444 0.0031         0.7184 0.0029        0.0259 0.0007
     cartoon     0.7526 0.0004          0.7504 0.0011          0.9762 0.0206         0.9841 0.0027         0.9692 0.0024        0.0149 0.0003
      sketch     0.7907 0.0021          0.7048 0.0042          0.6571 0.0990         1.1309 0.0041         1.0563 0.0057        0.0746 0.0018

## Per seed

      target  seed  target_acc  target_macro_f1  spearman_pseudo  mean_pd_oracle  mean_pd_pseudo  pd_pseudo_gap
     cartoon     0      0.7526           0.7515           1.0000          0.9814          0.9668         0.0145
     cartoon     1      0.7530           0.7502           0.9643          0.9842          0.9693         0.0149
     cartoon     2      0.7521           0.7494           0.9643          0.9867          0.9716         0.0151
art_painting     0      0.7622           0.7873           0.9643          0.7410          0.7156         0.0254
art_painting     1      0.7666           0.7856           0.9286          0.7472          0.7215         0.0257
art_painting     2      0.7603           0.7838           0.9643          0.7449          0.7182         0.0267
      sketch     0      0.7921           0.7087           0.6000          1.1261          1.0499         0.0762
      sketch     1      0.7918           0.7053           0.7714          1.1328          1.0580         0.0749
      sketch     2      0.7882           0.7004           0.6000          1.1336          1.0609         0.0727

## Conclusion

- Drift detection generalizes to all three targets: delay=0, FPR=0.
- art_painting is easiest overall (highest macro-F1).
- sketch has the highest target accuracy but the lowest macro-F1 and weakest pseudo geometry ranking.
- On sketch, class 6 (person) has no predicted samples, so its pseudo PD is undefined; this is a failure mode for pseudo-label geometry.