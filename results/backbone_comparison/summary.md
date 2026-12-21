# PACS MVP: ViT-S/14 vs ViT-B/14

Both at 336, L2, 3 seeds. ViT-S uses C=10; ViT-B uses C=1.

## Mean ± std

backbone target_acc        target_macro_f1        spearman_pseudo        mean_pd_oracle        mean_pd_pseudo        pd_pseudo_gap       
               mean    std            mean    std            mean    std           mean    std           mean    std          mean    std
ViT-B/14     0.7526 0.0004          0.7504 0.0011          0.9762 0.0206         0.9841 0.0027         0.9692 0.0024        0.0149 0.0003
ViT-S/14     0.7297 0.0030          0.7087 0.0026          0.9167 0.0412         1.0492 0.0033         1.0448 0.0041        0.0044 0.0025

## Per seed

backbone  seed  target_acc  target_macro_f1  spearman_pseudo  mean_pd_oracle  mean_pd_pseudo  pd_pseudo_gap
ViT-S/14     0      0.7299           0.7105           0.8929          1.0455          1.0405         0.0050
ViT-S/14     1      0.7325           0.7099           0.9643          1.0503          1.0486         0.0017
ViT-S/14     2      0.7265           0.7057           0.8929          1.0519          1.0454         0.0065
ViT-B/14     0      0.7526           0.7515           1.0000          0.9814          0.9668         0.0145
ViT-B/14     1      0.7530           0.7502           0.9643          0.9842          0.9693         0.0149
ViT-B/14     2      0.7521           0.7494           0.9643          0.9867          0.9716         0.0151

Conclusion: ViT-B/14 dominates ViT-S/14 on PACS cartoon and still fits 8GB VRAM.