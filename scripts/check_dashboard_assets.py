from pathlib import Path

ROOT = Path(r"D:\视觉大作业")
R = ROOT / "results"
F = R / "figures"
files = [
    # legacy dashboard assets
    R / "pacs_mvp" / "metrics.json",
    R / "pacs_mvp" / "drift_windows.csv",
    R / "pacs_mvp" / "pd_c_oracle.png",
    R / "pacs_mvp" / "umap.png",
    R / "pacs_mvp" / "per_class.csv",
    R / "gradcam_mvp" / "gradcam_summary.json",
    R / "gradcam_mvp" / "gradcam_examples.png",
    R / "gradcam_mvp" / "gradcam_mean_maps.png",
    R / "estimation_mvp" / "mae_rmse.csv",
    R / "estimation_mvp" / "estimation_curves.png",
    R / "estimation_mvp" / "estimation_table.csv",
    R / "adaptation_mvp" / "summary_by_budget.csv",
    R / "adaptation_mvp" / "adaptation_curves.png",
    R / "terra_mvp_vitb14" / "per_target.csv",
    R / "terra_comparison" / "terra_comparison.png",
    R / "terra_mos_comparison" / "terra_multisource_comparison.png",
    # new integrated assets
    R / "pacs_mvp_multiseed" / "per_seed.csv",
    R / "adaptation_v2" / "summary_by_budget.csv",
    R / "adaptation_v2" / "adaptation_v2_curves.png",
    R / "gradcam_vitb" / "gradcam_summary.json",
    R / "gradcam_box_mvp" / "gradcam_box_summary.json",
    R / "geometry_study" / "summary_spearman.csv",
    R / "geometry_study" / "summary_auroc.csv",
    R / "geometry_study" / "spearman_summary.png",
    R / "geometry_study" / "geometry_scatter.png",
    R / "geometry_study" / "metric_comparison.png",
    R / "drift_protocol" / "summary_overall.csv",
    R / "drift_protocol" / "drift_detection_rate.png",
    R / "drift_protocol" / "example_mmd_streams.png",
    R / "corruption_benchmark" / "summary.json",
    R / "corruption_benchmark" / "m4_mae_rmse.csv",
    R / "corruption_benchmark" / "m4_clean_estimation.csv",
    R / "corruption_benchmark" / "m4_corruption_curves.png",
    R / "corruption_benchmark" / "m2_geometry_by_condition.csv",
    R / "corruption_benchmark" / "m2_geometry_corruption.png",
    R / "estimation_v3" / "loco_mae_rmse.csv",
    R / "estimation_v3" / "loco_mae_by_family.csv",
    R / "estimation_v3" / "loco_mae.png",
    R / "office_home" / "target_summary.csv",
    R / "office_home" / "m4_mae_rmse.csv",
    R / "office_home" / "geometry_summary.png",
    R / "office_home" / "m4_curves.png",
    R / "office_home_adapt" / "overall_by_budget.csv",
    R / "office_home_adapt" / "adaptation_curves.png",
    R / "FINAL_REPORT.md",
    R / "tables" / "final_key_metrics.csv",
    # curated figure copies used by dashboard
    F / "drift_protocol_detection.png",
    F / "drift_protocol_examples.png",
    F / "geometry_spearman_summary.png",
    F / "geometry_scatter.png",
    F / "corruption_m4_mae.png",
    F / "corruption_m4_curves.png",
    F / "corruption_m2_geometry.png",
    F / "m4_loco_mae.png",
    F / "terra_comparison.png",
    F / "terra_multisource.png",
]
missing = [str(p) for p in files if not p.exists()]
print("checked:", len(files), "missing:", len(missing))
for m in missing:
    print("MISSING:", m)
