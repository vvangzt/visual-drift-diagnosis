# -*- coding: utf-8 -*-
"""VisionDrift M6 Streamlit dashboard (final integrated version)."""
import json
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results"
FIGURES = RESULTS / "figures"

st.set_page_config(page_title="VisionDrift Dashboard", layout="wide")
st.markdown(
    """
    <style>
    .block-container {padding-top: 1.6rem; padding-bottom: 2rem;}
    h1, h2, h3 {color: #14213D;}
    .stMetric label {color: #5B6770;}
    </style>
    """,
    unsafe_allow_html=True,
)


def load_json(path):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except Exception:
        return None


def load_csv(path):
    try:
        return pd.read_csv(path)
    except Exception:
        return None


def show_image(path, caption=None):
    p = Path(path)
    if p.exists():
        st.image(str(p), caption=caption, width="stretch")
    else:
        st.info(f"missing: {p.name}")


def metric_row(items):
    cols = st.columns(len(items))
    for col, (label, value) in zip(cols, items):
        col.metric(label, value)


def fmt(value, digits=4, default="—"):
    try:
        if value is None or pd.isna(value):
            return default
        return f"{float(value):.{digits}f}"
    except Exception:
        return default


st.title("VisionDrift")
st.caption("真实部署漂移下的视觉表征失效诊断与预算约束自适应 · 最终整合版")

tabs = st.tabs(["总览", "M1 漂移", "M2 几何", "M3 注意力", "M4 性能估计", "M5 预算适配", "外部验证 / 真实退化", "Terra / 限制"])

# ---------------- Overview ----------------
with tabs[0]:
    metrics = load_json(RESULTS / "pacs_mvp" / "metrics.json") or {}
    lp = metrics.get("linear_probe", {})
    geom = metrics.get("geometry", {})
    drift = metrics.get("drift", {})
    metric_row([
        ("Target accuracy (PACS)", fmt(lp.get("target_acc"))),
        ("Macro-F1", fmt(lp.get("target_macro_f1"))),
        ("Pseudo Spearman", fmt(geom.get("spearman_pd_pseudo_vs_acc_drop"), 3)),
        ("Drift delay / FPR", f"{drift.get('detection_delay_windows', '—')} / {fmt(drift.get('false_positive_rate'), 3)}"),
    ])

    st.subheader("扩展验证摘要")
    protocol = load_csv(RESULTS / "drift_protocol" / "summary_overall.csv")
    proto_val = "—"
    if protocol is not None:
        sub = protocol[(protocol.scenario == "abrupt") & (protocol.window == 256) & (protocol.step == 128) &
                       (protocol.detector == "threshold") & (protocol.param == "k=7")]
        if len(sub):
            proto_val = f"{float(sub.detection_rate.iloc[0]) * 100:.0f}%"
    loco = load_csv(RESULTS / "estimation_v3" / "loco_mae_rmse.csv")
    loco_val = "—"
    if loco is not None:
        sub = loco[loco.method == "avg_atc_ent_knn_aug"]
        if len(sub):
            loco_val = fmt(sub.mae.iloc[0], 4)
    oh_m4 = load_csv(RESULTS / "office_home" / "m4_mae_rmse.csv")
    oh_knn = "—"
    if oh_m4 is not None:
        sub = oh_m4[oh_m4.method == "knn"]
        if len(sub):
            oh_knn = fmt(sub.mae.iloc[0], 4)
    oh = load_csv(RESULTS / "office_home" / "target_summary.csv")
    oh_drift = "—"
    if oh is not None and len(oh):
        oh_drift = f"{fmt(oh.drift_delay_mean.max(), 0)} / {fmt(oh.drift_fpr_mean.max(), 3)}"
    metric_row([
        ("M1 stress detection (k=7 abrupt)", proto_val),
        ("M4 LOCO MAE (avg ATC+kNN-aug)", loco_val),
        ("Office-Home M4 kNN MAE", oh_knn),
        ("Office-Home drift delay / FPR", oh_drift),
    ])

    st.subheader("当前主配置")
    st.json({
        "source": metrics.get("config", {}).get("source"),
        "target": metrics.get("config", {}).get("target"),
        "backbone": metrics.get("config", {}).get("model_name"),
        "image_size": metrics.get("config", {}).get("img_size"),
        "C": metrics.get("config", {}).get("C"),
        "detector": metrics.get("config", {}).get("detector"),
        "window_step": [metrics.get("config", {}).get("window"), metrics.get("config", {}).get("step")],
        "threshold_k": metrics.get("config", {}).get("threshold_k"),
    })

    st.subheader("最终模块状态")
    st.markdown(
        """
        - **M1 漂移感知（最强模块）**：PACS 三目标域、PACS 20 个真实退化条件、Office-Home 9/9、Terra 均 delay=0/FPR=0；abrupt/gradual/recovery 流式压力测试中 threshold k=7 检测/恢复率 100%，源域误报接近 0。
        - **M2 表征几何**：PACS 7 类 PD_c pseudo Spearman 0.976；Office-Home 65 类 PD 0.227/0.146、Cosine 0.379/0.267；统一几何专题显示更适合“风险类标记”（AUROC 0.67–0.99），不适合宣称跨数据集精细排序。
        - **M3 注意力诊断（补充/负结果）**：ResNet-50 Grad-CAM 有 10.6pp 中心注意力差距，但 ViT-B 主模型仅 2.9pp 且无 source→target 下降；检测框覆盖率 37.1%。
        - **M4 性能估计**：合成 feature-noise 下 ATC 过度自信（0.36–0.41）；真实退化下 ATC-Entropy 0.057、pooled 组合 0.047、无同族 LOCO 组合 0.039；Office-Home kNN 0.029；强噪声族是边界。
        - **M5 预算适配**：PACS 7 类 5% 预算恢复到 0.93–0.95；Office-Home 65 类 5% 约 0.84、25% Entropy 0.902 vs Random 0.880；source drop ≤0.3pp。
        - **Terra**：label shift + conditional shift 边界条件；漂移检测成立，geometry 诊断不可靠。
        """
    )
    st.warning("不能把 PACS 7 类的 geometry/5% 修复结论直接外推到多类或 location shift 场景；详见 results/FINAL_REPORT.md 的边界与 limitations。")
    st.caption("最终报告：results/FINAL_REPORT.md · 关键指标：results/tables/final_key_metrics.csv")

# ---------------- M1 ----------------
with tabs[1]:
    st.header("M1 漂移感知")
    drift_df = load_csv(RESULTS / "pacs_mvp" / "drift_windows.csv")
    if drift_df is not None and {"index", "mmd"}.issubset(drift_df.columns):
        st.subheader("PACS 主实验：窗口级 MMD")
        st.line_chart(drift_df.set_index("index")["mmd"], color="#E76F51")
        st.dataframe(drift_df.tail(8), width="stretch", hide_index=True)
    else:
        st.info("drift_windows.csv not found")

    metrics = load_json(RESULTS / "pacs_mvp" / "metrics.json") or {}
    d = metrics.get("drift", {})
    metric_row([
        ("PACS detection delay", d.get("detection_delay_windows", "—")),
        ("PACS FPR", fmt(d.get("false_positive_rate"), 3)),
        ("Threshold", fmt(d.get("threshold"), 4)),
    ])

    st.subheader("流式协议压力测试（abrupt / gradual / recovery）")
    proto = load_csv(RESULTS / "drift_protocol" / "summary_overall.csv")
    if proto is not None:
        c1, c2, c3 = st.columns(3)
        scenario = c1.selectbox("Scenario", sorted(proto.scenario.unique().tolist()))
        detector = c2.selectbox("Detector", sorted(proto.detector.unique().tolist()))
        win_key = proto[["window", "step"]].drop_duplicates().astype(str).agg("/".join, axis=1).tolist()
        win_sel = c3.selectbox("Window / step", win_key)
        w, s = [int(x) for x in win_sel.split("/")]
        sub = proto[(proto.scenario == scenario) & (proto.detector == detector) &
                    (proto.window == w) & (proto.step == s)]
        if detector == "adwin":
            sub = sub[sub.param == "delta=0.002"]
        else:
            sub = sub[sub.param == "k=7"]
        st.dataframe(sub, width="stretch", hide_index=True)
        st.caption("阈值 k=7 在所有 abrupt/gradual/recovery × 窗口配置上检测/恢复率 100%，源域误报接近 0；ADWIN delta=0.002 在短窗口序列上检测率 0%，作为负基线保留。")
    show_image(FIGURES / "drift_protocol_detection.png", "Detection rate by dataset / scenario (w256/s128)")
    show_image(FIGURES / "drift_protocol_examples.png", "Example stream MMD trajectories")

# ---------------- M2 ----------------
with tabs[2]:
    st.header("M2 表征几何")
    st.subheader("PACS 主实验：类原型位移与 UMAP")
    col1, col2 = st.columns(2)
    with col1:
        show_image(RESULTS / "pacs_mvp" / "pd_c_oracle.png", "PD_c per class")
    with col2:
        show_image(RESULTS / "pacs_mvp" / "umap.png", "UMAP: photo vs cartoon")
    pc = load_csv(RESULTS / "pacs_mvp" / "per_class.csv")
    if pc is not None:
        st.dataframe(pc, width="stretch", hide_index=True)

    st.subheader("统一几何专题（795 点：PACS clean/corruption + Office-Home）")
    sp = load_csv(RESULTS / "geometry_study" / "summary_spearman.csv")
    if sp is not None:
        st.markdown("**All-class mean Spearman（oracle）**")
        st.dataframe(sp[(sp["subset"] == "all") & (sp["mode"] == "oracle")].round(3),
                     width="stretch", hide_index=True)
        st.markdown("**All-class mean Spearman（pseudo）**")
        st.dataframe(sp[(sp["subset"] == "all") & (sp["mode"] == "pseudo")].round(3),
                     width="stretch", hide_index=True)
    au = load_csv(RESULTS / "geometry_study" / "summary_auroc.csv")
    if au is not None:
        st.markdown("**失败检测 AUROC（acc_drop ≥ 0.1，oracle）**")
        st.dataframe(au[(au["threshold"] == 0.1) & (au["mode"] == "oracle")].round(3),
                     width="stretch", hide_index=True)
    show_image(FIGURES / "geometry_spearman_summary.png", "Geometry metrics: mean Spearman by dataset")
    show_image(FIGURES / "geometry_scatter.png", "Geometry metric vs accuracy drop")
    st.warning("PD_c 在 PACS 7 类最强，但 Office-Home 65 类上 Cosine 更好且排序仅中等；Product 有 49.7% 零 drop 类。M2 应定位为风险类标记/粗粒度域偏移诊断，而非跨数据集精细排序。")

# ---------------- M3 ----------------
with tabs[3]:
    st.header("M3 注意力失效诊断（补充 / 负结果）")
    gs = load_json(RESULTS / "gradcam_mvp" / "gradcam_summary.json") or {}
    st.markdown("**ResNet-50 Grad-CAM（弱 baseline）**")
    for key, title in [("source", "source photo"), ("target", "target cartoon")]:
        sub = gs.get(key, {})
        if sub:
            st.markdown(f"*{title}*")
            metric_row([
                ("A_center", fmt(sub.get("a_center"), 3)),
                ("Entropy", fmt(sub.get("entropy"), 3)),
                ("COM dist", fmt(sub.get("com_dist"), 3)),
                ("Acc", fmt(sub.get("acc"), 3)),
            ])
    col1, col2 = st.columns(2)
    with col1:
        show_image(RESULTS / "gradcam_mvp" / "gradcam_examples.png", "ResNet-50 Grad-CAM examples")
    with col2:
        show_image(RESULTS / "gradcam_mvp" / "gradcam_mean_maps.png", "ResNet-50 Mean Grad-CAM")

    vitb = load_json(RESULTS / "gradcam_vitb" / "gradcam_summary.json") or {}
    if vitb:
        st.markdown("**ViT-B/14 主模型 Grad-CAM 对照**")
        tc = vitb.get("target_correct", {})
        ti = vitb.get("target_incorrect", {})
        metric_row([
            ("source A_center", fmt(vitb.get("source", {}).get("a_center"), 3)),
            ("target A_center", fmt(vitb.get("target", {}).get("a_center"), 3)),
            ("correct A_center", fmt(tc.get("a_center"), 3)),
            ("incorrect A_center", fmt(ti.get("a_center"), 3)),
        ])
    box = load_json(RESULTS / "gradcam_box_mvp" / "gradcam_box_summary.json") or {}
    if box:
        st.markdown("**Faster R-CNN 检测框 mask 可行性**")
        metric_row([
            ("source A_box", fmt(box.get("source", {}).get("a_box"), 3)),
            ("target A_box", fmt(box.get("target", {}).get("a_box"), 3)),
            ("target box coverage", fmt(box.get("target", {}).get("box_present_rate"), 3)),
        ])
    st.info("ResNet-50 有 10.6pp 注意力差距，但 ViT-B 主模型仅 2.9pp 且 source→target A_center 未下降；COCO 检测框在 cartoon 覆盖率 37.1%。M3 仅作为诊断补充与 limitation。")

# ---------------- M4 ----------------
with tabs[4]:
    st.header("M4 无标签性能估计")
    st.subheader("1) 合成 feature-noise 压力测试")
    mae = load_csv(RESULTS / "estimation_mvp" / "mae_rmse.csv")
    if mae is not None:
        st.dataframe(mae, width="stretch", hide_index=True)
    show_image(RESULTS / "estimation_mvp" / "estimation_curves.png", "Synthetic feature-noise curves")

    st.subheader("2) PACS 真实图像退化（20 条件）")
    mae_c = load_csv(RESULTS / "corruption_benchmark" / "m4_mae_rmse.csv")
    if mae_c is not None:
        st.dataframe(mae_c, width="stretch", hide_index=True)
    clean_c = load_csv(RESULTS / "corruption_benchmark" / "m4_clean_estimation.csv")
    if clean_c is not None:
        st.dataframe(clean_c, width="stretch", hide_index=True)
    show_image(FIGURES / "corruption_m4_mae.png", "Real-corruption M4 MAE")
    show_image(FIGURES / "corruption_m4_curves.png", "Real-corruption estimation curves")

    st.subheader("3) 无同族退化校准（LOCO）")
    loco = load_csv(RESULTS / "estimation_v3" / "loco_mae_rmse.csv")
    if loco is not None:
        st.dataframe(loco, width="stretch", hide_index=True)
    loco_fam = load_csv(RESULTS / "estimation_v3" / "loco_mae_by_family.csv")
    if loco_fam is not None:
        st.dataframe(loco_fam.round(3), width="stretch", hide_index=True)
    show_image(FIGURES / "m4_loco_mae.png", "LOCO robustness")
    st.info("合成 feature-noise 下 ATC 过度自信（0.36–0.41）；真实退化下 ATC-Entropy 0.057；同族 pooled 组合 0.047；严格 LOCO 下 avg(ATC-Entropy, kNN-aug-loco) 0.039；noise 族 0.081 仍是边界。")

# ---------------- M5 ----------------
with tabs[5]:
    st.header("M5 预算约束修复")
    st.subheader("PACS 7 类")
    summ = load_csv(RESULTS / "adaptation_v2" / "summary_by_budget.csv")
    if summ is not None:
        st.dataframe(summ.round(4), width="stretch", hide_index=True)
    show_image(RESULTS / "adaptation_v2" / "adaptation_v2_curves.png", "PACS adaptation curves")

    st.subheader("Office-Home 65 类（外部验证）")
    oh_sum = load_csv(RESULTS / "office_home_adapt" / "overall_by_budget.csv")
    if oh_sum is not None:
        st.dataframe(oh_sum.round(4), width="stretch", hide_index=True)
    show_image(RESULTS / "office_home_adapt" / "adaptation_curves.png", "Office-Home adaptation curves")
    st.info("PACS 7 类 5% 预算可恢复到 0.93–0.95；Office-Home 65 类需 25% 预算，Entropy 0.902 优于 Random 0.880；source drop ≤0.3pp。HDBSCAN slice 为负结果。")

# ---------------- External validation / corruption ----------------
with tabs[6]:
    st.header("外部验证 / 真实退化")
    st.subheader("Office-Home：Real World → Art / Clipart / Product（65 类）")
    oh = load_csv(RESULTS / "office_home" / "target_summary.csv")
    if oh is not None:
        st.dataframe(oh.round(4), width="stretch", hide_index=True)
    oh_m4 = load_csv(RESULTS / "office_home" / "m4_mae_rmse.csv")
    if oh_m4 is not None:
        st.markdown("**Office-Home M4 MAE / RMSE**")
        st.dataframe(oh_m4.round(4), width="stretch", hide_index=True)
    show_image(RESULTS / "office_home" / "geometry_summary.png", "Office-Home geometry summary")
    show_image(RESULTS / "office_home" / "m4_curves.png", "Office-Home M4 true vs kNN")

    st.subheader("PACS 真实图像退化（4 corruption × 5 severity）")
    corr = load_json(RESULTS / "corruption_benchmark" / "summary.json") or {}
    if corr:
        m1 = corr.get("m1", {})
        metric_row([
            ("M1 detected", f"{m1.get('n_detected', '—')}/{m1.get('n_total', '—')}"),
            ("mean FPR", fmt(m1.get("mean_fpr"), 3)),
            ("Pseudo Spearman range", "0.786–1.000"),
            ("Clean target acc", fmt(corr.get("m4_clean", {}).get("true_acc"), 3)),
        ])
    m2c = load_csv(RESULTS / "corruption_benchmark" / "m2_geometry_by_condition.csv")
    if m2c is not None:
        st.dataframe(m2c.round(3), width="stretch", hide_index=True)
    show_image(FIGURES / "corruption_m2_geometry.png", "PACS corruption geometry")

# ---------------- Terra ----------------
with tabs[7]:
    st.header("TerraIncognita：label shift / conditional shift 边界")
    st.warning("漂移检测成立（delay=0/FPR=0），但 geometry 在 location shift 下不稳定；Terra 不再继续调参。")
    t = load_csv(RESULTS / "terra_mvp_vitb14" / "per_target.csv")
    if t is not None:
        st.subheader("ViT-B 单源结果")
        st.dataframe(t, width="stretch", hide_index=True)
    show_image(FIGURES / "terra_comparison.png", "ViT-S vs ViT-B on Terra")
    show_image(FIGURES / "terra_multisource.png", "Single-source vs multi-source")
    st.info("Label shift 模块：EM/BBSE 收益有限；oracle target prior 的 accuracy 上限约 +3.3pp，pseudo Spearman 基本不变，说明 conditional shift 是 geometry 失效主因。")

st.caption("VisionDrift · M1–M6 · Final integrated report: results/FINAL_REPORT.md · 2026")
