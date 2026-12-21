# M3 Grad-CAM (ResNet-50, PACS)

{
  "resnet50_source_val_acc": 0.9910179640718563,
  "source": {
    "name": "source",
    "n": 105,
    "a_center": 0.6279260677950723,
    "entropy": 0.9347565340027894,
    "com_dist": 0.08481742771925893,
    "acc": 0.9904761904761905
  },
  "target": {
    "name": "target",
    "n": 210,
    "a_center": 0.5260431985060374,
    "entropy": 0.9469079834070144,
    "com_dist": 0.08077088630041238,
    "acc": 0.3238095238095238
  },
  "target_correct": {
    "name": "target_correct",
    "n": 68,
    "a_center": 0.59816694697913,
    "entropy": 0.9327738003807572,
    "com_dist": 0.08631724632815582,
    "acc": 1.0
  },
  "target_incorrect": {
    "name": "target_incorrect",
    "n": 142,
    "a_center": 0.4915050654344156,
    "entropy": 0.9536764654195886,
    "com_dist": 0.07811488290684512,
    "acc": 0.0
  },
  "note": "Grad-CAM target = predicted class; center = central 50% of 224x224 map"
}