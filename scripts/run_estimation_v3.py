# -*- coding: utf-8 -*-
"""M4 v3: unseen-corruption-family calibration robustness (leave-one-family-out)."""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression, LinearRegression, Ridge
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import StandardScaler, PolynomialFeatures

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

CLEAN_CACHE = ROOT / "data" / "features" / "pacs_vitb14_336_photo_cartoon_l2.parquet"
CORR_DIR = ROOT / "data" / "features" / "corruption_vitb14_336"
OUT = ROOT / "results" / "estimation_v3"
OUT.mkdir(parents=True, exist_ok=True)


def stack(df):
    return np.vstack([np.asarray(x, dtype=np.float32) for x in df["embedding"].values])


def softmax(z):
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def neg_entropy(probs):
    return (probs * np.log(probs + 1e-12)).sum(axis=1)


def msp(probs):
    return probs.max(axis=1)


def atc_threshold(scores, coverage):
    s = np.sort(np.asarray(scores, dtype=float))[::-1]
    k = max(1, min(len(s), int(round(coverage * len(s)))))
    return float(s[k - 1])


def atc_estimate(scores_src, acc_src, scores_tgt):
    return float((scores_tgt >= atc_threshold(scores_src, acc_src)).mean())


def dist_to_protos(X, protos):
    return 1.0 - (X @ protos.T).max(axis=1)


def noisy(X, sigma, seed):
    if sigma <= 0:
        return X
    rng = np.random.default_rng(seed)
    Xn = X + sigma * rng.normal(0, 1, size=X.shape).astype(np.float32)
    return Xn / np.maximum(np.linalg.norm(Xn, axis=1, keepdims=True), 1e-12)


def fit_iso(dist, correct):
    iso = IsotonicRegression(increasing=False, out_of_bounds="clip")
    iso.fit(np.asarray(dist, dtype=float), np.asarray(correct, dtype=float))
    return iso


def main():
    feats = pd.read_parquet(CLEAN_CACHE)
    tr = feats[(feats.domain == "photo") & (feats.split == "source_train")].reset_index(drop=True)
    va = feats[(feats.domain == "photo") & (feats.split == "source_val")].reset_index(drop=True)
    tgt0 = feats[feats.domain == "cartoon"].reset_index(drop=True)
    X_tr, y_tr = stack(tr), tr["label"].to_numpy()
    X_va0, y_va0 = stack(va), va["label"].to_numpy()
    X_t0, y_t0 = stack(tgt0), tgt0["label"].to_numpy()
    scaler = StandardScaler().fit(X_tr)
    clf = LogisticRegression(max_iter=3000, C=1.0, class_weight="balanced").fit(scaler.transform(X_tr), y_tr)
    classes = clf.classes_
    acc_va = float(accuracy_score(y_va0, clf.predict(scaler.transform(X_va0))))
    protos = np.stack([X_tr[y_tr == c].mean(axis=0) for c in classes])
    protos = protos / np.maximum(np.linalg.norm(protos, axis=1, keepdims=True), 1e-12)
    logits_va_clean = clf.decision_function(scaler.transform(X_va0))
    probs_va_clean = softmax(logits_va_clean)
    ent_src = neg_entropy(probs_va_clean)
    msp_src = msp(probs_va_clean)
    # synthetic calibration pool (sample-level)
    syn_parts_d, syn_parts_c = [], []
    for sigma in [0.0, 0.05, 0.1, 0.2, 0.3, 0.5, 0.8]:
        for ns in [0, 1]:
            Xn = noisy(X_va0, sigma, 1000 + ns)
            p = clf.predict(scaler.transform(Xn))
            syn_parts_d.append(dist_to_protos(Xn, protos))
            syn_parts_c.append((p == y_va0).astype(float))
    iso_synth = fit_iso(np.concatenate(syn_parts_d), np.concatenate(syn_parts_c))

    # load conditions (source val + target) and per-condition features
    conds = []
    # clean condition
    conds.append({"corruption": "clean", "severity": 0, "X_va": X_va0, "y_va": y_va0,
                  "X_t": X_t0, "y_t": y_t0, "truth_target": True})
    for path in sorted(CORR_DIR.glob("corr_*_s*.parquet")):
        body = path.stem[len("corr_"):]
        corruption, sev = body.rsplit("_s", 1)
        df = pd.read_parquet(path)
        sv = df[df.split == "source_val"].reset_index(drop=True)
        tg = df[df.split == "target_test"].reset_index(drop=True)
        assert len(sv) == len(va) and len(tg) == len(tgt0)
        conds.append({"corruption": corruption, "severity": int(sev),
                      "X_va": stack(sv), "y_va": sv["label"].to_numpy(),
                      "X_t": stack(tg), "y_t": tg["label"].to_numpy()})

    def cond_stats(c):
        # source-side features
        Xs = c["X_va"]; ys = c["y_va"]
        logits_s = clf.decision_function(scaler.transform(Xs))
        probs_s = softmax(logits_s)
        pred_s = clf.predict(scaler.transform(Xs))
        acc_s = float((pred_s == ys).mean())
        atc_ent_s = atc_estimate(ent_src, acc_va, neg_entropy(probs_s))
        atc_msp_s = atc_estimate(msp_src, acc_va, msp(probs_s))
        dist_s = dist_to_protos(Xs, protos)
        # target-side features
        Xt = c["X_t"]; yt = c["y_t"]
        logits_t = clf.decision_function(scaler.transform(Xt))
        probs_t = softmax(logits_t)
        pred_t = clf.predict(scaler.transform(Xt))
        acc_t = float((pred_t == yt).mean())
        atc_ent_t = atc_estimate(ent_src, acc_va, neg_entropy(probs_t))
        atc_msp_t = atc_estimate(msp_src, acc_va, msp(probs_t))
        dist_t = dist_to_protos(Xt, protos)
        # kNN baseline fits (pooled all conditions for reference; LOCO fit later)
        return {
            "acc_source": acc_s, "atc_ent_source": atc_ent_s, "atc_msp_source": atc_msp_s,
            "mean_dist_source": float(dist_s.mean()), "mean_msp_source": float(probs_s.max(1).mean()),
            "mean_neg_ent_source": float(neg_entropy(probs_s).mean()),
            "acc_target": acc_t, "atc_ent_target": atc_ent_t, "atc_msp_target": atc_msp_t,
            "mean_dist_target": float(dist_t.mean()), "mean_msp_target": float(probs_t.max(1).mean()),
            "mean_neg_ent_target": float(neg_entropy(probs_t).mean()),
            "dist_target": dist_t, "logits_target": logits_t,
        }

    # store per-condition stats
    for c in conds:
        c["stats"] = cond_stats(c)
    print("conditions:", [(c["corruption"], c["severity"]) for c in conds])
    print("source acc range:", min(c["stats"]["acc_source"] for c in conds),
          max(c["stats"]["acc_source"] for c in conds))
    print("source mean_dist range:", min(c["stats"]["mean_dist_source"] for c in conds),
          max(c["stats"]["mean_dist_source"] for c in conds))
    print("target mean_dist range:", min(c["stats"]["mean_dist_target"] for c in conds[1:]),
          max(c["stats"]["mean_dist_target"] for c in conds[1:]))

    corruptions = sorted({c["corruption"] for c in conds if c["corruption"] != "clean"})

    def fit_predict_heldout(held_family):
        # calibration conditions: clean + all source corruptions except held family
        cal_conds = [c for c in conds if c["corruption"] != held_family]
        cal_df = pd.DataFrame([{
            "acc": c["stats"]["acc_source"], "atc_ent": c["stats"]["atc_ent_source"],
            "atc_msp": c["stats"]["atc_msp_source"], "dist": c["stats"]["mean_dist_source"],
            "msp": c["stats"]["mean_msp_source"], "ent": c["stats"]["mean_neg_ent_source"],
            "corruption": c["corruption"], "severity": c["severity"],
        } for c in cal_conds])

        # sample-level isotonic: synthetic + corrupted source val from cal conditions
        d_parts, c_parts = [np.concatenate(syn_parts_d)], [np.concatenate(syn_parts_c)]
        for c in cal_conds:
            p = clf.predict(scaler.transform(c["X_va"]))
            correct = (p == c["y_va"]).astype(float)
            d_parts.append(dist_to_protos(c["X_va"], protos)); c_parts.append(correct)
        iso_aug = fit_iso(np.concatenate(d_parts), np.concatenate(c_parts))

        # condition-level calibrators
        lin_ent_dist = LinearRegression().fit(cal_df[["atc_ent", "dist"]].values, cal_df["acc"].values)
        lin_msp_dist = LinearRegression().fit(cal_df[["atc_msp", "dist"]].values, cal_df["acc"].values)
        poly = PolynomialFeatures(degree=2, include_bias=False)
        Z = poly.fit_transform(cal_df[["atc_ent", "dist"]].values)
        ridge_quad = Ridge(alpha=1.0).fit(Z, cal_df["acc"].values)
        iso_cond_ent = IsotonicRegression(increasing=True, out_of_bounds="clip").fit(
            cal_df["atc_ent"].values, cal_df["acc"].values)
        iso_cond_dist = IsotonicRegression(increasing=False, out_of_bounds="clip").fit(
            cal_df["dist"].values, cal_df["acc"].values)

        preds = []
        for c in [x for x in conds if x["corruption"] == held_family]:
            s = c["stats"]
            feat = np.array([[s["atc_ent_target"], s["mean_dist_target"]]])
            row = {
                "corruption": held_family, "severity": c["severity"], "true_acc": s["acc_target"],
                "atc_entropy": s["atc_ent_target"], "atc_msp": s["atc_msp_target"],
                "knn_synth": float(iso_synth.predict(s["dist_target"]).mean()),
                "knn_aug_loco": float(iso_aug.predict(s["dist_target"]).mean()),
                "lin_atc_ent_dist": float(np.clip(lin_ent_dist.predict(feat)[0], 0.0, 1.0)),
                "lin_atc_msp_dist": float(np.clip(lin_msp_dist.predict(feat)[0], 0.0, 1.0)),
                "ridge_quad_atc_dist": float(np.clip(ridge_quad.predict(poly.transform(feat))[0], 0.0, 1.0)),
                "iso_cond_atc_ent": float(np.clip(iso_cond_ent.predict([s["atc_ent_target"]])[0], 0.0, 1.0)),
                "iso_cond_dist": float(np.clip(iso_cond_dist.predict([s["mean_dist_target"]])[0], 0.0, 1.0)),
            }
            # simple blends with atc_entropy
            row["avg_atc_ent_knn_aug"] = 0.5 * (row["atc_entropy"] + row["knn_aug_loco"])
            row["avg_atc_ent_iso_dist"] = 0.5 * (row["atc_entropy"] + row["iso_cond_dist"])
            preds.append(row)
        return preds

    all_rows = []
    for fam in corruptions:
        all_rows += fit_predict_heldout(fam)
    df = pd.DataFrame(all_rows)
    df.to_csv(OUT / "loco_predictions.csv", index=False)
    methods = ["atc_entropy", "atc_msp", "knn_synth", "knn_aug_loco", "lin_atc_ent_dist",
               "lin_atc_msp_dist", "ridge_quad_atc_dist", "iso_cond_atc_ent", "iso_cond_dist",
               "avg_atc_ent_knn_aug", "avg_atc_ent_iso_dist"]
    err = pd.DataFrame({
        "method": methods,
        "mae": [float(np.abs(df[m] - df["true_acc"]).mean()) for m in methods],
        "rmse": [float(np.sqrt(((df[m] - df["true_acc"]) ** 2).mean())) for m in methods],
        "bias": [float((df[m] - df["true_acc"]).mean()) for m in methods],
    }).sort_values("mae")
    err.to_csv(OUT / "loco_mae_rmse.csv", index=False)
    print("\nLOCO robustness (20 conditions, target family unseen):")
    print(err.round(4).to_string(index=False))
    per_family = df.groupby("corruption").apply(
        lambda g: pd.Series({m: float(np.abs(g[m] - g["true_acc"]).mean()) for m in methods}),
        include_groups=False).reset_index()
    per_family.to_csv(OUT / "loco_mae_by_family.csv", index=False)
    print("\nMAE by held-out corruption family:")
    print(per_family.round(3).to_string(index=False))

    fig, ax = plt.subplots(figsize=(8.5, 4.2), dpi=180)
    yy = np.arange(len(err))
    colors = ["#2A9D8F" if m.startswith("avg_atc_ent_knn_aug") or m == "atc_entropy" else "#1F3A5F"
              for m in err["method"]]
    ax.bar(yy, err["mae"], color=colors)
    for i, v in enumerate(err["mae"]):
        ax.text(i, v + 0.003, f"{v:.3f}", ha="center", fontsize=7)
    ax.set_xticks(yy, err["method"], rotation=25, ha="right", fontsize=7)
    ax.set_ylabel("MAE (held-out corruption family)")
    ax.set_title("M4 leave-one-corruption-family-out robustness")
    ax.grid(axis="y", color="#E5E7EB", linewidth=0.7); ax.set_axisbelow(True)
    fig.tight_layout(); fig.savefig(OUT / "loco_mae.png", bbox_inches="tight"); plt.close(fig)

    # clean target: calibrate on all source conditions (no held-out family)
    cal_all = pd.DataFrame([{
        "acc": c["stats"]["acc_source"], "atc_ent": c["stats"]["atc_ent_source"],
        "dist": c["stats"]["mean_dist_source"],
    } for c in conds])
    lin_all = LinearRegression().fit(cal_all[["atc_ent", "dist"]].values, cal_all["acc"].values)
    iso_dist_all = IsotonicRegression(increasing=False, out_of_bounds="clip").fit(
        cal_all["dist"].values, cal_all["acc"].values)
    d_parts, c_parts = [np.concatenate(syn_parts_d)], [np.concatenate(syn_parts_c)]
    for c in conds:
        p = clf.predict(scaler.transform(c["X_va"]))
        d_parts.append(dist_to_protos(c["X_va"], protos))
        c_parts.append((p == c["y_va"]).astype(float))
    iso_aug_all = fit_iso(np.concatenate(d_parts), np.concatenate(c_parts))
    clean_t = conds[0]["stats"]
    clean_row = {
        "true_acc": clean_t["acc_target"], "atc_entropy": clean_t["atc_ent_target"],
        "atc_msp": clean_t["atc_msp_target"],
        "knn_synth": float(iso_synth.predict(clean_t["dist_target"]).mean()),
        "knn_aug_all": float(iso_aug_all.predict(clean_t["dist_target"]).mean()),
        "lin_atc_ent_dist_all": float(np.clip(lin_all.predict([[clean_t["atc_ent_target"], clean_t["mean_dist_target"]]])[0], 0.0, 1.0)),
        "iso_cond_dist_all": float(np.clip(iso_dist_all.predict([clean_t["mean_dist_target"]])[0], 0.0, 1.0)),
    }
    clean_row["avg_atc_ent_knn_aug_all"] = 0.5 * (clean_row["atc_entropy"] + clean_row["knn_aug_all"])
    clean_row["avg_atc_ent_iso_dist_all"] = 0.5 * (clean_row["atc_entropy"] + clean_row["iso_cond_dist_all"])
    pd.DataFrame([clean_row]).to_csv(OUT / "clean_prediction.csv", index=False)
    print("\nClean target prediction:")
    print(pd.DataFrame([clean_row]).round(4).to_string(index=False))

    summary = {
        "n_conditions": len(df),
        "methods": methods,
        "mae_rmse": err.to_dict(orient="records"),
        "mae_by_family": per_family.to_dict(orient="records"),
        "clean_target": clean_row,
    }
    (OUT / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2, default=float), encoding="utf-8")
    lines = [
        "# M4 v3: leave-one-corruption-family-out robustness", "",
        f"- Clean source_val acc: {acc_va:.4f}; 20 target conditions, corruption family held out from calibration",
        "", "## LOCO MAE / RMSE", "", err.round(4).to_string(index=False), "",
        "## MAE by held-out family", "", per_family.round(3).to_string(index=False), "",
        "## Clean target (calibration on all source conditions)", "",
        pd.DataFrame([clean_row]).round(4).to_string(index=False), "",
    ]
    (OUT / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    print("saved:", OUT)


if __name__ == "__main__":
    main()
