# M3 Grad-CAM with detector boxes

{
  "source_val_acc": 0.9940119760479041,
  "source": {
    "name": "source",
    "n": 105,
    "a_center": 0.6173411848999205,
    "a_box": 0.32545482304523743,
    "entropy": 0.9334561434119313,
    "acc": 0.9904761904761905,
    "box_present_rate": 0.638095238095238
  },
  "target": {
    "name": "target",
    "n": 210,
    "a_center": 0.5100919403490566,
    "a_box": 0.3795555277491942,
    "entropy": 0.9470505639038688,
    "acc": 0.26666666666666666,
    "box_present_rate": 0.37142857142857144
  },
  "target_correct": {
    "name": "target_correct",
    "n": 56,
    "a_center": 0.5932305497782571,
    "a_box": 0.3875573386311381,
    "entropy": 0.9300087825580009,
    "acc": 1.0,
    "box_present_rate": 0.42857142857142855
  },
  "target_incorrect": {
    "name": "target_incorrect",
    "n": 154,
    "a_center": 0.47985971873843825,
    "a_box": 0.37664577833757823,
    "entropy": 0.9532475753023661,
    "acc": 0.0,
    "box_present_rate": 0.35064935064935066
  },
  "detector": "FasterRCNN ResNet50 FPN v2, COCO weights, score>0.5"
}