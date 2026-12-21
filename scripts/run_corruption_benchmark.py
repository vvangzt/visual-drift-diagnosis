# -*- coding: utf-8 -*-
"""Evaluate M1/M2/M4 under real image corruptions on PACS photo -> cartoon."""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.stats import spearmanr
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.diagnosis.geometry import prototype_displacement  # noqa: E402
from src.drift.detectors import make_windows, median_heuristic_gamma, mmd_rbf, threshold_alarm  # noqa: E402

CLEAN_CACHE = ROOT / "data" / "features" / "pacs_vitb14_336_photo_cartoon_l2.parquet"
CORR_DIR = ROOT / "data" / "features" / "corruption_vitb14_336"
OUT = ROOT / "results" / "corruption_benchmark"
OUT.mkdir(parents=True, exist_ok=True)
WINDOW = 256
STEP = 128
K_THRESH = 7.0
CLASS_NAMES = {0: "dog", 1: "elephant", 2: "giraffe", 3: "guitar", 4: "horse", 5: "house", 6: "person"}


def stack(df):
    return np.vstack([np.asarray(x, dtype=np.float32) for x in df["embedding"].values])


def softmax(z):
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def msp(probs):
    return probs.max(axis=1)


def neg_entropy(probs):
    return (probs * np.log(probs + 1e-12)).sum(axis=1)


def doc_scores(logits):
    s = np.sort(logits, axis=1)
    return s[:, -1] - s[:, -2]


def atc_threshold(scores, coverage):
    s = np.sort(np.asarray(scores, dtype=float))[::-1]
    k = max(1, min(len(s), int(round(coverage * len(s)))))
    return float(s[k - 1])


def atc_estimate(scores_src, acc_src, scores_tgt):
    thr = atc_threshold(scores_src, acc_src)
    return float((scores_tgt >= thr).mean())


def fit_temperature(logits, y):
    def nll(t):
        p = softmax(logits / t)
        return -np.log(p[np.arange(len(y)), y] + 1e-12).mean()
    return float(minimize_scalar(nll, bounds=(0.05, 20.0), method="bounded").x)


def noisy(X, sigma, seed):
    if sigma <= 0:
        return X
    rng = np.random.default_rng(seed)
    Xn = X + sigma * rng.normal(0, 1, size=X.shape).astype(np.float32)
    return Xn / np.maximum(np.linalg.norm(Xn, axis=1, keepdims=True), 1e-12)


def distances_to_protos(X, protos):
    return 1.0 - (X @ protos.T).max(axis=1)


def fit_isotonic(dist, correct):
    iso = IsotonicRegression(increasing=False, out_of_bounds="clip")
    iso.fit(np.asarray(dist, dtype=float), np.asarray(correct, dtype=float))
    return iso


def pred_accuracy(y_true, pred, classes):
    return {int(c): float((pred[y_true == c] == y_true[y_true == c]).mean()) for c in classes
            if np.any(y_true == c)}


def main():
    feats = pd.read_parquet(CLEAN_CACHE)
    tr = feats[(feats.domain == "photo") & (feats.split == "source_train")].reset_index(drop=True)
    va = feats[(feats.domain == "photo") & (feats.split == "source_val")].reset_index(drop=True)
    tgt_clean = feats[feats.domain == "cartoon"].reset_index(drop=True)
    X_tr, y_tr = stack(tr), tr["label"].to_numpy()
    X_va, y_va = stack(va), va["label"].to_numpy()
    X_t0, y_t0 = stack(tgt_clean), tgt_clean["label"].to_numpy()

    scaler = StandardScaler().fit(X_tr)
    clf = LogisticRegression(max_iter=3000, C=1.0, class_weight="balanced")
    clf.fit(scaler.transform(X_tr), y_tr)
    classes = clf.classes_
    acc_va = float(accuracy_score(y_va, clf.predict(scaler.transform(X_va))))
    pred_va = clf.predict(scaler.transform(X_va))
    pred_va_correct = (pred_va == y_va).astype(float)
    print(f"source_val_acc={acc_va:.4f}")

    protos = np.stack([X_tr[y_tr == c].mean(axis=0) for c in classes])
    protos = protos / np.maximum(np.linalg.norm(protos, axis=1, keepdims=True), 1e-12)

    logits_va = clf.decision_function(scaler.transform(X_va))
    T_clean = fit_temperature(logits_va, y_va)
    probs_va_raw = softmax(logits_va)
    probs_va_cal = softmax(logits_va / T_clean)
    d_va_clean = distances_to_protos(X_va, protos)

    # original synthetic calibration for kNN / hybrid
    cal_sigmas = [0.0, 0.05, 0.1, 0.2, 0.3, 0.5, 0.8]
    dist_syn, corr_syn, syn_rows = [], [], []
    for sigma in cal_sigmas:
        for seed in [0, 1, 2]:
            Xn = noisy(X_va, sigma, 1000 + seed)
            pred = clf.predict(scaler.transform(Xn))
            c = (pred == y_va).astype(float)
            d = distances_to_protos(Xn, protos)
            dist_syn.append(d); corr_syn.append(c)
            p_raw = softmax(clf.decision_function(scaler.transform(Xn)))
            atc_n = atc_estimate(msp(probs_va_raw), acc_va, msp(p_raw))
            syn_rows.append({"sigma": sigma, "seed": seed, "true_acc": float(c.mean()), "atc": atc_n,
                             "knn": float(fit_isotonic(d, c).predict(d).mean()) if False else np.nan})
    iso_synth = fit_isotonic(np.concatenate(dist_syn), np.concatenate(corr_syn))
    # fill hybrid calibration kNN values from full synthetic pool isotonic
    for r in syn_rows:
        Xn = noisy(X_va, r["sigma"], 1000 + r["seed"])
        r["knn"] = float(iso_synth.predict(distances_to_protos(Xn, protos)).mean())
    syn_df = pd.DataFrame(syn_rows)
    hybrid = LinearRegression().fit(syn_df[["atc", "knn"]].values, syn_df["true_acc"].values)

    # ---------- load real corruption features ----------
    files = sorted(CORR_DIR.glob("corr_*_s*.parquet"))
    if not files:
        raise FileNotFoundError(f"no corruption feature files in {CORR_DIR}")
    conditions = []
    for path in files:
        stem = path.stem  # corr_{corruption}_s{sev}
        body = stem[len("corr_"):]
        corruption, sev = body.rsplit("_s", 1)
        df = pd.read_parquet(path)
        sv = df[df.split == "source_val"].reset_index(drop=True)
        tg = df[df.split == "target_test"].reset_index(drop=True)
        assert len(sv) == len(va) and len(tg) == len(tgt_clean)
        assert (sv["label"].astype(int).values == y_va).all()
        assert (tg["label"].astype(int).values == y_t0).all()
        conditions.append({"corruption": corruption, "severity": int(sev),
                           "X_va": stack(sv), "y_va": sv["label"].to_numpy(),
                           "X_t": stack(tg), "y_t": tg["label"].to_numpy()})
    conditions.sort(key=lambda c: (c["corruption"], c["severity"]))
    print("conditions:", [(c["corruption"], c["severity"]) for c in conditions])

    # source_val corrupted calibration rows
    corr_src = {}
    for c in conditions:
        Xc = c["X_va"]
        pred = clf.predict(scaler.transform(Xc))
        correct = (pred == c["y_va"]).astype(float)
        corr_src[(c["corruption"], c["severity"])] = {
            "dist": distances_to_protos(Xc, protos),
            "correct": correct,
            "logits": clf.decision_function(scaler.transform(Xc)),
            "y": c["y_va"],
        }

    # pooled corruption calibration
    all_dist = [d_va_clean] + [v["dist"] for v in corr_src.values()]
    all_corr = [pred_va_correct] + [v["correct"] for v in corr_src.values()]
    iso_corr_pooled = fit_isotonic(np.concatenate(all_dist), np.concatenate(all_corr))
    all_logits = np.vstack([logits_va] + [v["logits"] for v in corr_src.values()])
    all_y = np.concatenate([y_va] + [v["y"] for v in corr_src.values()])
    T_corr_pooled = fit_temperature(all_logits, all_y)
    print(f"T_clean={T_clean:.3f} T_corr_pooled={T_corr_pooled:.3f}")

    # leave-one-corruption-out calibration
    corruptions = sorted({c["corruption"] for c in conditions})
    loco = {}
    for held in corruptions:
        d_parts = [d_va_clean] + [v["dist"] for k, v in corr_src.items() if k[0] != held]
        c_parts = [pred_va_correct] + [v["correct"] for k, v in corr_src.items() if k[0] != held]
        iso = fit_isotonic(np.concatenate(d_parts), np.concatenate(c_parts))
        lg = [logits_va] + [v["logits"] for k, v in corr_src.items() if k[0] != held]
        yy = [y_va] + [v["y"] for k, v in corr_src.items() if k[0] != held]
        loco[held] = {"iso": iso, "T": fit_temperature(np.vstack(lg), np.concatenate(yy))}
    print("LOCO temperatures:", {k: round(v["T"], 3) for k, v in loco.items()})

    # ---------- M4 estimation ----------
    # clean target baseline: uses pooled corruption calibration (no held-out corruption family)
    logits_0 = clf.decision_function(scaler.transform(X_t0))
    probs_raw0 = softmax(logits_0)
    probs_cal0 = softmax(logits_0 / T_clean)
    probs_cp0 = softmax(logits_0 / T_corr_pooled)
    probs_va_cp = softmax(logits_va / T_corr_pooled)
    d_t0 = distances_to_protos(X_t0, protos)
    clean_row = {
        "corruption": "clean", "severity": 0, "n": len(y_t0),
        "true_acc": float(accuracy_score(y_t0, clf.predict(scaler.transform(X_t0)))),
        "atc_msp": atc_estimate(msp(probs_va_raw), acc_va, msp(probs_raw0)),
        "atc_entropy": atc_estimate(neg_entropy(probs_va_raw), acc_va, neg_entropy(probs_raw0)),
        "temp_atc": atc_estimate(msp(probs_va_cal), acc_va, msp(probs_cal0)),
        "temp_atc_pooled": atc_estimate(msp(probs_va_cp), acc_va, msp(probs_cp0)),
        "temp_atc_loco": atc_estimate(msp(probs_va_cp), acc_va, msp(probs_cp0)),
        "knn_synth": float(iso_synth.predict(d_t0).mean()),
        "knn_corr_pooled": float(iso_corr_pooled.predict(d_t0).mean()),
        "knn_corr_loco": float(iso_corr_pooled.predict(d_t0).mean()),
    }
    clean_row["hybrid_synth"] = float(np.clip(hybrid.predict([[clean_row["atc_msp"], clean_row["knn_synth"]]])[0], 0.0, 1.0))
    clean_row["avg_atc_ent_knn_corr"] = 0.5 * (clean_row["atc_entropy"] + clean_row["knn_corr_pooled"])
    clean_row["avg_atc_msp_knn_corr"] = 0.5 * (clean_row["atc_msp"] + clean_row["knn_corr_pooled"])
    pd.DataFrame([clean_row]).to_csv(OUT / "m4_clean_estimation.csv", index=False)

    est_rows = []
    for c in conditions:
        corr, sev = c["corruption"], c["severity"]
        X_t, y_t = c["X_t"], c["y_t"]
        logits_t = clf.decision_function(scaler.transform(X_t))
        probs_raw = softmax(logits_t)
        probs_clean = softmax(logits_t / T_clean)
        pred_t = classes[probs_raw.argmax(axis=1)]
        true_acc = float((pred_t == y_t).mean())

        atc_msp = atc_estimate(msp(probs_va_raw), acc_va, msp(probs_raw))
        atc_ent = atc_estimate(neg_entropy(probs_va_raw), acc_va, neg_entropy(probs_raw))
        temp_atc = atc_estimate(msp(probs_va_cal), acc_va, msp(probs_clean))
        d_t = distances_to_protos(X_t, protos)
        knn_synth = float(iso_synth.predict(d_t).mean())
        knn_corr_pooled = float(iso_corr_pooled.predict(d_t).mean())

        iso_l = loco[corr]["iso"]; T_l = loco[corr]["T"]
        knn_corr_loco = float(iso_l.predict(d_t).mean())
        probs_va_l = softmax(logits_va / T_l)
        probs_t_l = softmax(logits_t / T_l)
        temp_atc_loco = atc_estimate(msp(probs_va_l), acc_va, msp(probs_t_l))

        probs_va_cp = softmax(logits_va / T_corr_pooled)
        probs_t_cp = softmax(logits_t / T_corr_pooled)
        temp_atc_pooled = atc_estimate(msp(probs_va_cp), acc_va, msp(probs_t_cp))

        hybrid_est = float(np.clip(hybrid.predict([[atc_msp, knn_synth]])[0], 0.0, 1.0))
        est_rows.append({
            "corruption": corr, "severity": sev, "n": len(y_t), "true_acc": true_acc,
            "atc_msp": atc_msp, "atc_entropy": atc_ent, "temp_atc": temp_atc,
            "temp_atc_pooled": temp_atc_pooled, "temp_atc_loco": temp_atc_loco,
            "knn_synth": knn_synth, "knn_corr_pooled": knn_corr_pooled,
            "knn_corr_loco": knn_corr_loco, "hybrid_synth": hybrid_est,
        })
    est_df = pd.DataFrame(est_rows)
    est_df["avg_atc_ent_knn_corr"] = 0.5 * (est_df["atc_entropy"] + est_df["knn_corr_pooled"])
    est_df["avg_atc_msp_knn_corr"] = 0.5 * (est_df["atc_msp"] + est_df["knn_corr_pooled"])
    est_df.to_csv(OUT / "m4_estimation_by_condition.csv", index=False)
    m4_methods = ["atc_msp", "atc_entropy", "temp_atc", "temp_atc_pooled", "temp_atc_loco",
                  "knn_synth", "knn_corr_pooled", "knn_corr_loco", "hybrid_synth",
                  "avg_atc_ent_knn_corr", "avg_atc_msp_knn_corr"]
    m4_err = pd.DataFrame({
        "method": m4_methods,
        "mae": [float(np.abs(est_df[m] - est_df["true_acc"]).mean()) for m in m4_methods],
        "rmse": [float(np.sqrt(((est_df[m] - est_df["true_acc"]) ** 2).mean())) for m in m4_methods],
        "bias": [float((est_df[m] - est_df["true_acc"]).mean()) for m in m4_methods],
    }).sort_values("mae")
    m4_err.to_csv(OUT / "m4_mae_rmse.csv", index=False)
    print(f"\nM4 error ({len(est_df)} real corruption points):")
    print(m4_err.round(4).to_string(index=False))

    # ---------- M2 geometry ----------
    src_acc_c = pred_accuracy(y_va, pred_va, classes)
    geo_rows = []
    for c in conditions:
        corr, sev = c["corruption"], c["severity"]
        X_t, y_t = c["X_t"], c["y_t"]
        pred_t = clf.predict(scaler.transform(X_t))
        tgt_acc_c = pred_accuracy(y_t, pred_t, classes)
        pd_oracle = {r["class"]: r["pd"] for r in prototype_displacement(X_tr, y_tr, X_t, y_t, classes=classes)}
        pd_pseudo = {r["class"]: r["pd"] for r in prototype_displacement(X_tr, y_tr, X_t, pred_t, classes=classes)}
        rows = []
        for cl in classes:
            cl = int(cl)
            if cl not in tgt_acc_c:
                continue
            rows.append({"class": cl, "pd_oracle": pd_oracle.get(cl, np.nan),
                         "pd_pseudo": pd_pseudo.get(cl, np.nan),
                         "source_acc": src_acc_c.get(cl, np.nan),
                         "target_acc": tgt_acc_c.get(cl, np.nan),
                         "acc_drop": src_acc_c.get(cl, np.nan) - tgt_acc_c.get(cl, np.nan)})
        pc = pd.DataFrame(rows)
        v_o = pc.dropna(subset=["pd_oracle", "acc_drop"])
        v_p = pc.dropna(subset=["pd_pseudo", "acc_drop"])
        v_on = v_o[v_o["class"] != 6]
        v_pn = v_p[v_p["class"] != 6]
        rho_o = float(spearmanr(v_o["pd_oracle"], v_o["acc_drop"]).statistic) if len(v_o) >= 3 else np.nan
        rho_p = float(spearmanr(v_p["pd_pseudo"], v_p["acc_drop"]).statistic) if len(v_p) >= 3 else np.nan
        rho_on = float(spearmanr(v_on["pd_oracle"], v_on["acc_drop"]).statistic) if len(v_on) >= 3 else np.nan
        rho_pn = float(spearmanr(v_pn["pd_pseudo"], v_pn["acc_drop"]).statistic) if len(v_pn) >= 3 else np.nan
        geo_rows.append({
            "corruption": corr, "severity": sev, "true_acc": float((pred_t == y_t).mean()),
            "mean_pd_oracle": float(pc["pd_oracle"].mean()), "mean_pd_pseudo": float(pc["pd_pseudo"].mean()),
            "rho_oracle_all": rho_o, "rho_pseudo_all": rho_p,
            "rho_oracle_no_person": rho_on, "rho_pseudo_no_person": rho_pn,
            "person_pd_oracle": float(pc.loc[pc["class"] == 6, "pd_oracle"].iloc[0]) if (pc["class"] == 6).any() else np.nan,
            "person_acc": float(pc.loc[pc["class"] == 6, "target_acc"].iloc[0]) if (pc["class"] == 6).any() else np.nan,
        })
    geo_df = pd.DataFrame(geo_rows)
    geo_df.to_csv(OUT / "m2_geometry_by_condition.csv", index=False)
    print("\nM2 geometry (by condition):")
    print(geo_df.round(3).to_string(index=False))

    # ---------- M1 drift detection under corruptions ----------
    gamma = median_heuristic_gamma(X_va, X_t0, seed=0)
    ws, starts_s = make_windows(X_tr, WINDOW, STEP)
    mmd_s = [mmd_rbf(X_va, w, gamma) for w in ws]
    drift_rows = []
    for c in conditions:
        wt, _ = make_windows(c["X_t"], WINDOW, STEP)
        mmd_t = [mmd_rbf(X_va, w, gamma) for w in wt]
        delay, fpr, threshold, flags = threshold_alarm(mmd_s, mmd_t, k=K_THRESH)
        drift_rows.append({
            "corruption": c["corruption"], "severity": c["severity"],
            "n_source_windows": len(mmd_s), "n_target_windows": len(mmd_t),
            "mean_mmd_source": float(np.mean(mmd_s)), "mean_mmd_target": float(np.mean(mmd_t)),
            "threshold": threshold, "detection_delay_windows": delay, "fpr": fpr,
            "alarm_rate_target": float(np.mean(flags)),
        })
    drift_df = pd.DataFrame(drift_rows)
    drift_df.to_csv(OUT / "m1_drift_by_condition.csv", index=False)
    print("\nM1 drift (by condition):")
    print(drift_df.round(3).to_string(index=False))

    # ---------- plots ----------
    corruptions = list(dict.fromkeys(est_df["corruption"]))
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), dpi=180)
    for ax, corr in zip(axes.ravel(), corruptions):
        sub = est_df[est_df.corruption == corr].sort_values("severity")
        ax.plot(sub["severity"], sub["true_acc"], "o-", color="#111827", lw=2.4, label="true")
        for m, color, ls in [("atc_msp", "#1F3A5F", "--"), ("atc_entropy", "#3A86FF", "--"),
                             ("knn_synth", "#2A9D8F", "--"), ("knn_corr_pooled", "#D62828", "-"),
                             ("avg_atc_ent_knn_corr", "#6D597A", "-")]:
            ax.plot(sub["severity"], sub[m], "o" + ls, color=color, lw=1.5, label=m)
        ax.set_title(corr)
        ax.set_xlabel("severity")
        ax.set_ylabel("accuracy")
        ax.set_xticks(sorted(sub["severity"].unique()))
        ax.grid(color="#E5E7EB", linewidth=0.7)
        ax.set_axisbelow(True)
    axes[0, 0].legend(frameon=False, fontsize=7)
    fig.suptitle("M4 under real image corruptions (PACS photo -> cartoon, ViT-B/14)", fontsize=12)
    fig.tight_layout()
    fig.savefig(OUT / "m4_corruption_curves.png", bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4.0), dpi=200)
    show = m4_err[m4_err.method.isin(["atc_msp", "atc_entropy", "temp_atc_loco", "knn_synth",
                                      "knn_corr_pooled", "knn_corr_loco", "hybrid_synth",
                                      "avg_atc_ent_knn_corr", "avg_atc_msp_knn_corr"])]
    x = np.arange(len(show))
    colors = ["#1F3A5F" if m.startswith("atc") or m.startswith("temp") else "#2A9D8F" if m == "knn_synth"
              else "#D62828" if m.startswith("knn_corr") else "#6D597A" if m.startswith("hybrid")
              else "#F4A261" for m in show.method]
    ax.bar(x, show["mae"], color=colors)
    for i, v in enumerate(show["mae"]):
        ax.text(i, v + 0.01, f"{v:.3f}", ha="center", fontsize=8)
    ax.set_xticks(x, show["method"], rotation=20)
    ax.set_ylabel("MAE")
    ax.set_title("M4 estimation error under real corruptions")
    ax.grid(axis="y", color="#E5E7EB", linewidth=0.7)
    ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(OUT / "m4_mae_comparison.png", bbox_inches="tight")
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), dpi=180)
    for corr in corruptions:
        sub = geo_df[geo_df.corruption == corr].sort_values("severity")
        axes[0].plot(sub["severity"], sub["mean_pd_oracle"], "o-", label=f"{corr} PD")
        axes[1].plot(sub["severity"], sub["rho_pseudo_all"], "o-", label=f"{corr} pseudo rho")
    axes[0].set_xlabel("severity"); axes[0].set_ylabel("mean PD_c (oracle)")
    axes[0].set_title("Geometry displacement grows with corruption")
    sev_ticks = sorted(geo_df["severity"].unique())
    axes[0].set_xticks(sev_ticks); axes[0].grid(color="#E5E7EB", linewidth=0.7); axes[0].legend(frameon=False, fontsize=7)
    axes[1].set_xlabel("severity"); axes[1].set_ylabel("Spearman(PD_c, acc drop)")
    axes[1].set_title("Pseudo-label geometry ranking")
    axes[1].set_xticks(sev_ticks); axes[1].grid(color="#E5E7EB", linewidth=0.7); axes[1].legend(frameon=False, fontsize=7)
    fig.suptitle("M2 geometry under real image corruptions", fontsize=12)
    fig.tight_layout()
    fig.savefig(OUT / "m2_geometry_corruption.png", bbox_inches="tight")
    plt.close(fig)

    summary = {
        "config": {"source": "photo", "target": "cartoon", "model": "vit_base_patch14_dinov2.lvd142m",
                   "img_size": 336, "C": 1.0, "source_val_acc": acc_va},
        "n_conditions": len(est_df),
        "corruptions": corruptions,
        "severities": sorted(est_df["severity"].unique().tolist()),
        "T_clean": T_clean, "T_corr_pooled": T_corr_pooled,
        "T_loco": {k: v["T"] for k, v in loco.items()},
        "m4_mae_rmse": m4_err.to_dict(orient="records"),
        "m4_clean": clean_row,
        "m2_mean": {
            "rho_oracle_all": float(geo_df["rho_oracle_all"].mean()),
            "rho_pseudo_all": float(geo_df["rho_pseudo_all"].mean()),
            "rho_oracle_no_person": float(geo_df["rho_oracle_no_person"].mean()),
            "rho_pseudo_no_person": float(geo_df["rho_pseudo_no_person"].mean()),
        },
        "m1": {
            "n_detected": int(drift_df["detection_delay_windows"].notna().sum()),
            "n_total": int(len(drift_df)),
            "mean_fpr": float(drift_df["fpr"].mean()),
            "median_delay": float(drift_df["detection_delay_windows"].median()) if drift_df["detection_delay_windows"].notna().any() else None,
        },
    }
    (OUT / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    lines = [
        "# Real image-corruption benchmark (PACS photo -> cartoon, ViT-B/14)",
        "",
        f"- Conditions: {len(est_df)} = {len(corruptions)} corruptions × {len(summary['severities'])} severities",
        f"- Source val acc: {acc_va:.4f}; T_clean={T_clean:.3f}; T_corr_pooled={T_corr_pooled:.3f}",
        "",
        "## M4 estimation error (all corruption conditions)",
        "",
        m4_err.round(4).to_string(index=False),
        "",
        "## M4 per condition",
        "",
        est_df.round(4).to_string(index=False),
        "",
        "## Clean target baseline",
        "",
        pd.DataFrame([clean_row]).round(4).to_string(index=False),
        "",
        "## M2 geometry",
        "",
        geo_df.round(3).to_string(index=False),
        "",
        "## M1 drift detection",
        "",
        drift_df.round(3).to_string(index=False),
    ]
    (OUT / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    print("\nsaved:", OUT)


if __name__ == "__main__":
    main()
