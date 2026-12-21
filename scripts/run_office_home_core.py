# -*- coding: utf-8 -*-
"""External validation on Office-Home: M1 drift, M2 geometry, M4 estimation."""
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
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.diagnosis.geometry import prototype_displacement  # noqa: E402
from src.drift.detectors import make_windows, median_heuristic_gamma, mmd_rbf, threshold_alarm  # noqa: E402

CACHE = ROOT / "data" / "features" / "office_home_vitb14_336_l2.parquet"
OUT = ROOT / "results" / "office_home"
OUT.mkdir(parents=True, exist_ok=True)
SEEDS = [0, 1, 2]
SEVERITIES = [0.0, 0.1, 0.2, 0.3]
WINDOW, STEP, K = 256, 128, 7.0
MIN_CLASS_COUNT = 10


def norm_domain(s):
    return str(s).strip().lower().replace(" ", "_").replace("-", "_")


def stack(df):
    return np.vstack([np.asarray(x, dtype=np.float32) for x in df["embedding"].values])


def softmax(z):
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def neg_entropy(probs):
    return (probs * np.log(probs + 1e-12)).sum(axis=1)


def atc_estimate(scores_src, acc_src, scores_tgt):
    s = np.sort(np.asarray(scores_src, dtype=float))[::-1]
    k = max(1, min(len(s), int(round(acc_src * len(s)))))
    thr = float(s[k - 1])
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


def dist_to_protos(X, protos):
    return 1.0 - (X @ protos.T).max(axis=1)


def main():
    df = pd.read_parquet(CACHE)
    df["domain"] = df["domain"].map(norm_domain)
    print("Office-Home domains:", df["domain"].value_counts().to_dict())
    domains = sorted(df["domain"].unique())
    source_domain = "real_world" if "real_world" in domains else domains[0]
    target_domains = [d for d in domains if d != source_domain]
    print("source:", source_domain, "targets:", target_domains)

    counts = df.groupby(["domain", "label"]).size()
    all_rows = []

    for target_domain in target_domains:
        src_counts = counts.loc[source_domain]
        tgt_counts = counts.loc[target_domain]
        valid_classes = sorted(set(src_counts[src_counts >= MIN_CLASS_COUNT].index) &
                               set(tgt_counts[tgt_counts >= MIN_CLASS_COUNT].index))
        print(f"\n{source_domain} -> {target_domain}: valid classes={len(valid_classes)} "
              f"(min_count={MIN_CLASS_COUNT})")
        src_all = df[(df.domain == source_domain) & df.label.isin(valid_classes)].reset_index(drop=True)
        tgt = df[(df.domain == target_domain) & df.label.isin(valid_classes)].reset_index(drop=True)
        X_t, y_t = stack(tgt), tgt["label"].to_numpy()
        # label-shift TV on valid classes
        src_p = src_all["label"].value_counts(normalize=True).reindex(valid_classes, fill_value=0).values
        tgt_p = tgt["label"].value_counts(normalize=True).reindex(valid_classes, fill_value=0).values
        tv = float(0.5 * np.abs(src_p - tgt_p).sum())

        for seed in SEEDS:
            tr, va = train_test_split(src_all, test_size=0.2, stratify=src_all["label"], random_state=seed)
            X_tr, y_tr = stack(tr), tr["label"].to_numpy()
            X_va, y_va = stack(va), va["label"].to_numpy()
            scaler = StandardScaler().fit(X_tr)
            clf = LogisticRegression(max_iter=3000, C=1.0, class_weight="balanced")
            clf.fit(scaler.transform(X_tr), y_tr)
            classes = clf.classes_
            pred_va = clf.predict(scaler.transform(X_va))
            pred_t = clf.predict(scaler.transform(X_t))
            acc_va = float(accuracy_score(y_va, pred_va))
            acc_t = float(accuracy_score(y_t, pred_t))
            f1_t = float(f1_score(y_t, pred_t, average="macro"))

            # M2 geometry
            pd_oracle = {r["class"]: r["pd"] for r in prototype_displacement(X_tr, y_tr, X_t, y_t, classes=classes)}
            pd_pseudo = {r["class"]: r["pd"] for r in prototype_displacement(X_tr, y_tr, X_t, pred_t, classes=classes)}
            src_acc_c = {int(c): float((pred_va[y_va == c] == y_va[y_va == c]).mean()) for c in classes if np.any(y_va == c)}
            tgt_acc_c = {int(c): float((pred_t[y_t == c] == y_t[y_t == c]).mean()) for c in classes if np.any(y_t == c)}
            pc = pd.DataFrame([{
                "class": int(c), "pd_oracle": pd_oracle.get(c, np.nan), "pd_pseudo": pd_pseudo.get(c, np.nan),
                "source_acc": src_acc_c.get(c, np.nan), "target_acc": tgt_acc_c.get(c, np.nan),
                "acc_drop": src_acc_c.get(c, np.nan) - tgt_acc_c.get(c, np.nan),
            } for c in classes if int(c) in tgt_acc_c])
            vo = pc.dropna(subset=["pd_oracle", "acc_drop"])
            vp = pc.dropna(subset=["pd_pseudo", "acc_drop"])
            rho_o = float(spearmanr(vo["pd_oracle"], vo["acc_drop"]).statistic) if len(vo) >= 3 else np.nan
            rho_p = float(spearmanr(vp["pd_pseudo"], vp["acc_drop"]).statistic) if len(vp) >= 3 else np.nan

            # M1 drift
            gamma = median_heuristic_gamma(X_va, X_t, seed=seed)
            ws, _ = make_windows(X_tr, WINDOW, STEP)
            wt, _ = make_windows(X_t, WINDOW, STEP)
            mmd_s = [mmd_rbf(X_va, w, gamma) for w in ws]
            mmd_t = [mmd_rbf(X_va, w, gamma) for w in wt]
            delay, fpr, threshold, flags = threshold_alarm(mmd_s, mmd_t, k=K)

            # M4 estimation (clean + feature-noise severities)
            protos = np.stack([X_tr[y_tr == c].mean(axis=0) for c in classes])
            protos = protos / np.maximum(np.linalg.norm(protos, axis=1, keepdims=True), 1e-12)
            logits_va = clf.decision_function(scaler.transform(X_va))
            T = fit_temperature(logits_va, y_va)
            probs_va_raw = softmax(logits_va)
            probs_va_cal = softmax(logits_va / T)
            dist_parts, corr_parts, cal_rows = [], [], []
            for sigma in [0.0, 0.05, 0.1, 0.2, 0.3, 0.5, 0.8]:
                for ns in [0, 1, 2]:
                    Xn = noisy(X_va, sigma, 1000 + ns)
                    p = clf.predict(scaler.transform(Xn))
                    c = (p == y_va).astype(float)
                    d = dist_to_protos(Xn, protos)
                    dist_parts.append(d); corr_parts.append(c)
                    p_raw = softmax(clf.decision_function(scaler.transform(Xn)))
                    cal_rows.append({"sigma": sigma, "seed": ns, "true_acc": float(c.mean()),
                                     "atc": atc_estimate(probs_va_raw.max(axis=1), acc_va, p_raw.max(axis=1))})
            iso = IsotonicRegression(increasing=False, out_of_bounds="clip")
            iso.fit(np.concatenate(dist_parts), np.concatenate(corr_parts))
            cal_df = pd.DataFrame(cal_rows)
            cal_df["knn"] = [float(iso.predict(dist_to_protos(noisy(X_va, s, 1000 + ns), protos)).mean())
                             for s, ns in zip(cal_df["sigma"], cal_df["seed"])]
            hybrid = LinearRegression().fit(cal_df[["atc", "knn"]].values, cal_df["true_acc"].values)

            for sev in SEVERITIES:
                X_eval = noisy(X_t, sev, 2000 + int(sev * 100))
                logits = clf.decision_function(scaler.transform(X_eval))
                probs = softmax(logits)
                probs_cal = softmax(logits / T)
                true_acc = float(accuracy_score(y_t, classes[probs.argmax(axis=1)]))
                atc_msp = atc_estimate(probs_va_raw.max(axis=1), acc_va, probs.max(axis=1))
                atc_ent = atc_estimate(neg_entropy(probs_va_raw), acc_va, neg_entropy(probs))
                temp_atc = atc_estimate(probs_va_cal.max(axis=1), acc_va, probs_cal.max(axis=1))
                d_t = dist_to_protos(X_eval, protos)
                knn = float(iso.predict(d_t).mean())
                hybrid_est = float(np.clip(hybrid.predict([[atc_msp, knn]])[0], 0.0, 1.0))
                all_rows.append({
                    "seed": seed, "source": source_domain, "target": target_domain,
                    "n_classes": len(valid_classes), "n_source_train": len(tr), "n_source_val": len(va),
                    "n_target": len(tgt), "label_shift_tv": tv,
                    "source_val_acc": acc_va, "target_acc": acc_t, "target_macro_f1": f1_t,
                    "rho_oracle": rho_o, "rho_pseudo": rho_p,
                    "mean_pd_oracle": float(pc["pd_oracle"].mean()), "mean_pd_pseudo": float(pc["pd_pseudo"].mean()),
                    "drift_delay": delay, "drift_fpr": fpr, "drift_threshold": threshold,
                    "n_source_windows": len(mmd_s), "n_target_windows": len(wt),
                    "mean_mmd_source": float(np.mean(mmd_s)), "mean_mmd_target": float(np.mean(mmd_t)),
                    "severity": sev, "true_acc": true_acc, "atc_msp": atc_msp, "atc_entropy": atc_ent,
                    "temp_atc": temp_atc, "knn": knn, "hybrid": hybrid_est,
                })
            print(f"  seed {seed}: src_acc={acc_va:.4f} tgt_acc={acc_t:.4f} f1={f1_t:.4f} "
                  f"rho_o={rho_o:.3f} rho_p={rho_p:.3f} delay={delay} fpr={fpr:.3f}")
        print(f"  label-shift TV={tv:.3f}")

    rows = pd.DataFrame(all_rows)
    rows.to_csv(OUT / "per_seed_condition.csv", index=False)
    # target-level summary (clean metrics and M2/M1)
    base = rows[rows.severity == 0.0]
    summary = base.groupby("target").agg(
        n_classes=("n_classes", "first"), n_target=("n_target", "first"),
        label_shift_tv=("label_shift_tv", "first"),
        source_val_acc=("source_val_acc", "mean"),
        target_acc_mean=("target_acc", "mean"), target_acc_std=("target_acc", "std"),
        target_macro_f1_mean=("target_macro_f1", "mean"), target_macro_f1_std=("target_macro_f1", "std"),
        rho_oracle_mean=("rho_oracle", "mean"), rho_pseudo_mean=("rho_pseudo", "mean"),
        rho_pseudo_std=("rho_pseudo", "std"),
        mean_pd_oracle=("mean_pd_oracle", "mean"), mean_pd_pseudo=("mean_pd_pseudo", "mean"),
        drift_delay_mean=("drift_delay", "mean"), drift_fpr_mean=("drift_fpr", "mean"),
    ).reset_index()
    summary.to_csv(OUT / "target_summary.csv", index=False)
    print("\nTarget summary:")
    print(summary.round(4).to_string(index=False))

    m4_methods = ["atc_msp", "atc_entropy", "temp_atc", "knn", "hybrid"]
    m4_err = pd.DataFrame({
        "method": m4_methods,
        "mae": [float(np.abs(rows[m] - rows["true_acc"]).mean()) for m in m4_methods],
        "rmse": [float(np.sqrt(((rows[m] - rows["true_acc"]) ** 2).mean())) for m in m4_methods],
        "bias": [float((rows[m] - rows["true_acc"]).mean()) for m in m4_methods],
    }).sort_values("mae")
    m4_err.to_csv(OUT / "m4_mae_rmse.csv", index=False)
    print("\nM4 error:")
    print(m4_err.round(4).to_string(index=False))
    print("\nM4 clean-only per target/seed:")
    clean = rows[rows.severity == 0.0][["target", "seed", "true_acc", "atc_msp", "atc_entropy", "temp_atc", "knn", "hybrid"]]
    print(clean.round(4).to_string(index=False))

    # plots
    fig, ax = plt.subplots(figsize=(8, 4), dpi=180)
    for target, sub in rows[rows.severity == 0].groupby("target"):
        pass
    for target in target_domains:
        sub = rows[(rows.target == target)].groupby("severity")[["true_acc", "atc_msp", "knn"]].mean().reset_index()
        ax.plot(sub["severity"], sub["true_acc"], "o-", lw=2.2, label=f"{target} true")
        ax.plot(sub["severity"], sub["knn"], "s--", lw=1.4, label=f"{target} kNN")
    ax.set_xlabel("feature noise severity"); ax.set_ylabel("accuracy")
    ax.set_title("Office-Home M4: true vs kNN estimate")
    ax.grid(color="#E5E7EB", linewidth=0.7); ax.legend(frameon=False, fontsize=7, ncol=2)
    fig.tight_layout(); fig.savefig(OUT / "m4_curves.png", bbox_inches="tight"); plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4), dpi=180)
    axes[0].scatter(base["rho_oracle"], base["rho_pseudo"], c="#2A9D8F")
    for t, sub in base.groupby("target"):
        axes[0].scatter(sub["rho_oracle"].mean(), sub["rho_pseudo"].mean(), s=80, label=t)
    axes[0].plot([-1, 1], [-1, 1], ls="--", color="gray", lw=1)
    axes[0].set_xlabel("oracle Spearman"); axes[0].set_ylabel("pseudo Spearman")
    axes[0].set_title("Office-Home geometry ranking"); axes[0].legend(frameon=False, fontsize=7)
    axes[0].grid(color="#E5E7EB", linewidth=0.7)
    axes[1].scatter(base["mean_pd_oracle"], base["target_acc"], c="#E76F51")
    for t, sub in base.groupby("target"):
        axes[1].scatter(sub["mean_pd_oracle"].mean(), sub["target_acc"].mean(), s=80, label=t)
    axes[1].set_xlabel("mean PD_c oracle"); axes[1].set_ylabel("target accuracy")
    axes[1].set_title("Displacement vs target accuracy"); axes[1].grid(color="#E5E7EB", linewidth=0.7)
    fig.tight_layout(); fig.savefig(OUT / "geometry_summary.png", bbox_inches="tight"); plt.close(fig)

    out_summary = {
        "dataset": "Office-Home", "source": source_domain, "targets": target_domains,
        "seeds": SEEDS, "min_class_count": MIN_CLASS_COUNT,
        "methods": m4_methods,
        "target_summary": summary.to_dict(orient="records"),
        "m4_mae_rmse": m4_err.to_dict(orient="records"),
    }
    (OUT / "summary.json").write_text(json.dumps(out_summary, ensure_ascii=False, indent=2, default=float), encoding="utf-8")
    lines = [
        "# Office-Home external validation (DINOv2 ViT-B/14 @336, C=1)", "",
        f"- Source: {source_domain}; targets: {', '.join(target_domains)}; seeds: {SEEDS}",
        f"- Classes: >= {MIN_CLASS_COUNT} samples in both source and target",
        "", "## Target summary (clean target; 3-seed mean)", "",
        summary.round(4).to_string(index=False), "",
        "## M4 estimation error (clean + feature-noise severities)", "",
        m4_err.round(4).to_string(index=False), "",
        "## Clean target estimation per seed", "",
        clean.round(4).to_string(index=False), "",
    ]
    (OUT / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    print("saved:", OUT)


if __name__ == "__main__":
    main()
