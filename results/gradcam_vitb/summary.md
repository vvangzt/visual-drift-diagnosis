# M3 Grad-CAM (ViT-B/14 + linear probe, PACS)

{
  "model": "vit_base_patch14_dinov2.lvd142m",
  "img_size": 336,
  "source_val_acc": 0.9970059880239521,
  "wrapper_vs_cached_agreement": 1.0,
  "source": {
    "name": "source",
    "n": 105,
    "a_center": 0.37504638745671226,
    "entropy": 0.9324338769903221,
    "com_dist": 0.08666073203418873,
    "acc": 1.0
  },
  "target": {
    "name": "target",
    "n": 210,
    "a_center": 0.40876555904036477,
    "entropy": 0.9119799628875959,
    "com_dist": 0.08698615585919278,
    "acc": 0.7904761904761904
  },
  "target_correct": {
    "name": "target_correct",
    "n": 166,
    "a_center": 0.4147920832935586,
    "entropy": 0.9115189309695207,
    "com_dist": 0.0896573712580386,
    "acc": 1.0
  },
  "target_incorrect": {
    "name": "target_incorrect",
    "n": 44,
    "a_center": 0.386029126630588,
    "entropy": 0.9137193105785151,
    "com_dist": 0.0769083886726381,
    "acc": 0.0
  },
  "cam_grid": 336,
  "note": "Grad-CAM target = predicted class; center = central 50% of CAM map; ViT-B/14 + frozen-feature linear probe"
}