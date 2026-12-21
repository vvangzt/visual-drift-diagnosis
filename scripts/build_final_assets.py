# -*- coding: utf-8 -*-
"""Collect curated final tables/figures under results/tables and results/figures."""
import json
import shutil
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "results"
TABLES = R / "tables"
FIGURES = R / "figures"
TABLES.mkdir(parents=True, exist_ok=True)
FIGURES.mkdir(parents=True, exist_ok=True)

FIGURE_MAP = {
    "pacs_seed_stability.png": "pacs_mvp_multiseed/seed_stability.png",
    "pacs_pd_c_oracle.png": "pacs_mvp/pd_c_oracle.png",
    "pacs_umap.png": "pacs_mvp/umap.png",
    "gradcam_resnet_examples.png": "gradcam_mvp/gradcam_examples.png",
    "gradcam_resnet_mean_maps.png": "gradcam_mvp/gradcam_mean_maps.png",
    "m4_synthetic_curves.png": "estimation_mvp/estimation_curves.png",
    "m4_synthetic_mae.png": "estimation_mvp/mae_comparison.png",
    "m5_pacs_curves.png": "adaptation_v2/adaptation_v2_curves.png",
    "corruption_m4_mae.png": "corruption_benchmark/m4_mae_comparison.png",
    "corruption_m4_curves.png": "corruption_benchmark/m4_corruption_curves.png",
    "corruption_m2_geometry.png": "corruption_benchmark/m2_geometry_corruption.png",
    "office_home_geometry.png": "office_home/geometry_summary.png",
    "office_home_m4_curves.png": "office_home/m4_curves.png",
    "office_home_m5_curves.png": "office_home_adapt/adaptation_curves.png",
    "geometry_spearman_summary.png": "geometry_study/spearman_summary.png",
    "geometry_scatter.png": "geometry_study/geometry_scatter.png",
    "geometry_metric_comparison.png": "geometry_study/metric_comparison.png",
    "drift_protocol_detection.png": "drift_protocol/drift_detection_rate.png",
    "drift_protocol_examples.png": "drift_protocol/example_mmd_streams.png",
    "m4_loco_mae.png": "estimation_v3/loco_mae.png",
    "terra_comparison.png": "terra_comparison/terra_comparison.png",
    "terra_multisource.png": "terra_mos_comparison/terra_multisource_comparison.png",
}

TABLE_MAP = {
    "final_pacs_per_seed.csv": "pacs_mvp_multiseed/per_seed.csv",
    "final_pacs_per_class_mean.csv": "pacs_mvp_multiseed/per_class_mean.csv",
    "final_m4_synthetic_mae.csv": "estimation_mvp/mae_rmse.csv",
    "final_m5_pacs_summary.csv": "adaptation_v2/summary_by_budget.csv",
    "final_m4_corruption_mae.csv": "corruption_benchmark/m4_mae_rmse.csv",
    "final_m4_corruption_clean.csv": "corruption_benchmark/m4_clean_estimation.csv",
    "final_m1_drift_protocol_overall.csv": "drift_protocol/summary_overall.csv",
    "final_m4_loco_mae.csv": "estimation_v3/loco_mae_rmse.csv",
    "final_m4_loco_by_family.csv": "estimation_v3/loco_mae_by_family.csv",
    "final_office_home_target_summary.csv": "office_home/target_summary.csv",
    "final_office_home_m4_mae.csv": "office_home/m4_mae_rmse.csv",
    "final_office_home_m5_overall.csv": "office_home_adapt/overall_by_budget.csv",
    "final_geometry_spearman.csv": "geometry_study/summary_spearman.csv",
    "final_geometry_auroc.csv": "geometry_study/summary_auroc.csv",
    "final_geometry_fusion.csv": "geometry_study/summary_rank_fusion.csv",
}


def main():
    for dst_name, src_rel in FIGURE_MAP.items():
        src = R / src_rel
        if src.exists():
            shutil.copy2(src, FIGURES / dst_name)
        else:
            print("missing figure:", src_rel)
    for dst_name, src_rel in TABLE_MAP.items():
        src = R / src_rel
        if src.exists():
            shutil.copy2(src, TABLES / dst_name)
        else:
            print("missing table:", src_rel)

    # compact final key metrics table
    rows = [
        ("Main", "PACS photo->cartoon ViT-B/14 336 3-seed target acc", "0.7526 ± 0.0004", "results/pacs_mvp_multiseed/per_seed.csv"),
        ("Main", "PACS target macro-F1 (3-seed)", "0.7504 ± 0.0011", "results/pacs_mvp_multiseed/per_seed.csv"),
        ("Main", "PACS non-person target acc / person acc", "0.9087 / 0.005", "results/P0_FINAL_SUMMARY.md"),
        ("M1", "Drift detection PACS/Office-Home/Terra", "delay=0, FPR=0", "results/RESULTS.md"),
        ("M1", "Drift stress protocol (abrupt/gradual/recovery, k=7)", "detection=100%, recovery=100%, source FPR ~0", "results/drift_protocol/FINDINGS.md"),
        ("M1", "ADWIN delta=0.002 on short MMD series", "detection=0% (negative baseline)", "results/drift_protocol/FINDINGS.md"),
        ("M2", "PACS geometry PD_c pseudo Spearman (cartoon)", "0.976 ± 0.021", "results/pacs_mvp_multiseed/per_seed.csv"),
        ("M2", "Geometry study PACS clean/corruption PD_c oracle", "0.913 / 0.980", "results/geometry_study/FINDINGS.md"),
        ("M2", "Geometry study Office-Home PD / Cosine oracle", "0.227 / 0.379 (non-ceiling Cosine 0.541)", "results/geometry_study/FINDINGS.md"),
        ("M2", "Failure detection AUROC (acc_drop>=0.1)", "PACS 0.95-0.99; Office-Home Cosine 0.67-0.74", "results/geometry_study/summary_auroc.csv"),
        ("M3", "ResNet-50 Grad-CAM A_center source->target", "0.628 -> 0.526 (correct 0.598 vs incorrect 0.492)", "results/gradcam_mvp/gradcam_summary.json"),
        ("M3", "ViT-B main-model Grad-CAM correct vs incorrect", "0.415 vs 0.386 (2.9pp; no source->target drop)", "results/gradcam_vitb/gradcam_summary.json"),
        ("M4", "Synthetic feature-noise MAE (ATC vs kNN)", "ATC 0.36-0.41; kNN 0.0603", "results/estimation_mvp/mae_rmse.csv"),
        ("M4", "Real corruption 20 conditions MAE (ATC-Entropy / pooled combo)", "0.0572 / 0.0472", "results/corruption_benchmark/m4_mae_rmse.csv"),
        ("M4", "LOCO unseen-family MAE (avg ATC-Entropy + kNN-aug)", "0.0390 (noise family 0.081 boundary)", "results/estimation_v3/loco_mae_rmse.csv"),
        ("M4", "Office-Home external kNN MAE", "0.0294", "results/office_home/m4_mae_rmse.csv"),
        ("M5", "PACS 7-class 5% budget Linear Probe target acc", "0.93-0.95; source drop <=0.3pp", "results/adaptation_v2/summary_by_budget.csv"),
        ("M5", "Office-Home 65-class 25% budget entropy vs random", "0.902 vs 0.880 (base ~0.81, oracle ~0.91)", "results/office_home_adapt/overall_by_budget.csv"),
        ("Terra", "Terra label-shift TV / oracle prior gain", "TV 0.47-0.58; oracle prior +3.3pp only; geometry unstable", "results/terra_labelshift/summary.md"),
    ]
    pd.DataFrame(rows, columns=["module", "metric", "value", "source"]).to_csv(TABLES / "final_key_metrics.csv", index=False)
    print("figures:", len(list(FIGURES.glob("*.png"))), "tables:", len(list(TABLES.glob("*.csv"))))


if __name__ == "__main__":
    main()
