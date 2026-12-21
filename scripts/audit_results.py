# -*- coding: utf-8 -*-
"""Consistency audit for VisionDrift results."""
import json
from pathlib import Path

import pandas as pd

ROOT = Path(r"D:\视觉大作业")
R = ROOT / "results"


def read_json(name):
    return json.loads((R / name).read_text(encoding="utf-8"))


def main():
    print("=" * 72)
    print("1. Main PACS config")
    print("=" * 72)
    m = read_json(r"pacs_mvp\metrics.json")
    c = m["config"]
    print("model:", c["model_name"], "img:", c["img_size"], "norm:", c["feature_norm"],
          "C:", c["C"], "detector:", c["detector"], "k:", c["threshold_k"])
    print("seed0 target:", round(m["linear_probe"]["target_acc"], 4),
          "macro_f1:", round(m["linear_probe"]["target_macro_f1"], 4))
    ms = pd.read_csv(R / "pacs_mvp_multiseed" / "per_seed.csv")
    print("3-seed mean target:", round(ms["target_acc"].mean(), 4),
          "std:", round(ms["target_acc"].std(), 4))
    print("3-seed mean pseudo Spearman:", round(ms["spearman_pseudo"].mean(), 4))

    print("\n" + "=" * 72)
    print("2. Target domains (ViT-B)")
    print("=" * 72)
    t = pd.read_csv(R / "target_domain_comparison" / "target_summary.csv", header=[0, 1])
    print(t.to_string(index=False))

    print("\n" + "=" * 72)
    print("3. M3 Grad-CAM")
    print("=" * 72)
    g = read_json(r"gradcam_mvp\gradcam_summary.json")
    for key in ["source", "target", "target_correct", "target_incorrect"]:
        print(key, {k: round(v, 3) for k, v in g[key].items() if k in ("n", "a_center", "entropy", "acc")})

    print("\n" + "=" * 72)
    print("4. M4 estimation")
    print("=" * 72)
    e = pd.read_csv(R / "estimation_mvp" / "mae_rmse.csv")
    print(e.round(4).to_string(index=False))
    print("best MAE:", e.loc[e["mae"].idxmin(), "method"])

    print("\n" + "=" * 72)
    print("5. M5 adaptation")
    print("=" * 72)
    a = pd.read_csv(R / "adaptation_v2" / "summary_by_budget.csv")
    print(a.round(4).to_string(index=False))
    for b in [0.01, 0.05, 0.10]:
        sub = a[a.budget == b]
        print(f"best at {int(b*100)}%:", sub.loc[sub.target_acc_mean.idxmax(), "method"],
              round(sub.target_acc_mean.max(), 4))

    print("\n" + "=" * 72)
    print("6. Terra label shift")
    print("=" * 72)
    ls = read_json(r"terra_mvp\label_shift.json")
    print("source:", ls["source"])
    for k, v in ls["targets"].items():
        print("target", k, "TV", v["tv_distance"], "n", v["n"])
    tv = pd.read_csv(R / "terra_mvp_vitb14" / "per_target.csv")
    print(tv.round(4).to_string(index=False))

    print("\n" + "=" * 72)
    print("7. Key files exist")
    print("=" * 72)
    files = [
        "pacs_mvp/metrics.json", "gradcam_mvp/gradcam_summary.json",
        "estimation_mvp/mae_rmse.csv", "adaptation_v2/summary_by_budget.csv",
        "terra_mvp/label_shift.json", "terra_mvp_vitb14/per_target.csv",
        "FINAL_REPORT.md", "VALUE_UPGRADE_SUMMARY.md", "geometry_study/FINDINGS.md",
        "drift_protocol/FINDINGS.md", "estimation_v3/FINDINGS.md",
        "corruption_benchmark/m4_mae_rmse.csv", "drift_protocol/summary_overall.csv",
        "geometry_study/summary_spearman.csv", "office_home/target_summary.csv",
        "office_home_adapt/overall_by_budget.csv", "tables/final_key_metrics.csv",
    ]
    missing = 0
    for f in files:
        ok = (R / f).exists()
        missing += (not ok)
        print(f, "OK" if ok else "MISSING")

    print("\n" + "=" * 72)
    print("8. Final integration checks")
    print("=" * 72)
    proto = pd.read_csv(R / "drift_protocol" / "summary_overall.csv")
    p = proto[(proto.scenario == "abrupt") & (proto.window == 256) & (proto.step == 128) &
              (proto.detector == "threshold") & (proto.param == "k=7")]
    if len(p):
        print("M1 stress abrupt k=7 w256/s128: detection_rate=",
              round(p.detection_rate.iloc[0], 3), "delay_mean=", round(p.delay_mean.iloc[0], 1))
    loco = pd.read_csv(R / "estimation_v3" / "loco_mae_rmse.csv")
    print("M4 LOCO best:", loco.iloc[0]["method"], "MAE=", round(loco.iloc[0]["mae"], 4))
    oh = pd.read_csv(R / "office_home" / "target_summary.csv")
    print("Office-Home target acc:", oh.set_index("target")["target_acc_mean"].round(4).to_dict())
    oh_adapt = pd.read_csv(R / "office_home_adapt" / "overall_by_budget.csv")
    sub = oh_adapt[(oh_adapt.method == "entropy") & (oh_adapt.budget == 0.25)]
    if len(sub):
        print("Office-Home 25% entropy acc:", round(sub.target_acc_mean.iloc[0], 4))
    print("missing key files:", missing)


if __name__ == "__main__":
    main()
