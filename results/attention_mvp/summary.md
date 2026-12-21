# M3 Attention Rollout (PACS, ViT-B/14 @336)

Center = central 50% of the 24x24 patch grid (proxy for foreground).

## Summary

{
  "source_photo": {
    "name": "source_photo",
    "n": 105,
    "a_center": 0.30746186757082694,
    "entropy": 0.9195792301252914,
    "com_dist": 0.07026991079522499,
    "acc": 1.0
  },
  "target_cartoon": {
    "name": "target_cartoon",
    "n": 210,
    "a_center": 0.36992164817251694,
    "entropy": 0.9066117793550929,
    "com_dist": 0.05334061056338731,
    "acc": 0.7904761904761904
  },
  "target_correct": {
    "name": "target_correct",
    "n": 166,
    "a_center": 0.3644575496475644,
    "entropy": 0.9069305536196623,
    "com_dist": 0.055061655471921926,
    "acc": 1.0
  },
  "target_incorrect": {
    "name": "target_incorrect",
    "n": 44,
    "a_center": 0.39053620169847425,
    "entropy": 0.9054091309933076,
    "com_dist": 0.046847577499370366,
    "acc": 0.0
  },
  "note": "center = central 50% of 24x24 patch grid, a proxy for foreground; not an object mask"
}

Files: attention_metrics.csv, attention_examples.png, attention_mean_maps.png