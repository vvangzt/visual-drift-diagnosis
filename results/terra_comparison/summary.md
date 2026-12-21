# TerraIncognita: ViT-S vs ViT-B

Source L100, targets L38/L43/L46.

## Full label space (10 classes)

| Target | ViT-S acc | ViT-B acc | ViT-S macro-F1 | ViT-B macro-F1 |
|---|---:|---:|---:|---:|
| L38 | 0.2691 | 0.4851 | 0.1895 | 0.3249 |
| L43 | 0.2677 | 0.3894 | 0.1710 | 0.2658 |
| L46 | 0.3558 | 0.4115 | 0.2212 | 0.2627 |

## Restricted label space (source support >=100, 6 classes)

| Target | ViT-S acc | ViT-B acc | ViT-S macro-F1 | ViT-B macro-F1 |
|---|---:|---:|---:|---:|
| L38 | 0.3444 | 0.6115 | 0.2778 | 0.4489 |
| L43 | 0.5150 | 0.5992 | 0.3207 | 0.3555 |
| L46 | 0.5994 | 0.5777 | 0.3808 | 0.3476 |

## Conclusion

- ViT-B improves classification substantially, especially L38 and L43, but geometry ranking remains weak/inconsistent.
- The dominant failure mode is still label shift between locations (TV 0.47-0.58).
- Backbone upgrade is not a fix for label shift; next step is multi-source training or prior correction.
