# -*- coding: utf-8 -*-
"""External validation of M5 budgeted adaptation on Office-Home."""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from run_adaptation_v2 import entropy, fit_eval, select_coreset, select_entropy, select_random  # noqa: E402

CACHE = ROOT / "data" / "features" / "office_home_vitb14_336_l2.parquet"
OUT = ROOT / "results" / "office_home_adapt"
OUT.mkdir(parents=True, exist_ok=True)
SEEDS = [0, 1, 2]
BUDGETS = [0.01, 0.05, 0.10, 0.25]
MIN_CLASS_COUNT = 10


def norm_domain(s):
    return str(s).strip().lower().replace(" ", "_").replace("-", "_")


def stack(df):
    return np.vstack([np.asarray(x, dtype=np.float32) for x in df["embedding"].values])


def main():
    df = pd.read_parquet(CACHE)
    df["domain"] = df["domain"].map(norm_domain)
    source_domain = "real_world" if "real_world" in df["domain"].unique() else sorted(df["domain"].unique())[0]
    target_domains = [d for d in sorted(df["domain"].unique()) if d != source_domain]
    counts = df.groupby(["domain", "label"]).size()

    rows = []
    for target_domain in target_domains:
        valid_classes = sorted(
            set(counts.loc[source_domain][counts.loc[source_domain] >= MIN_CLASS_COUNT].index) &
            set(counts.loc[target_domain][counts.loc[target_domain] >= MIN_CLASS_COUNT].index)
        )
        src_all = df[(df.domain == source_domain) & df.label.isin(valid_classes)].reset_index(drop=True)
        tgt = df[(df.domain == target_domain) & df.label.isin(valid_classes)].reset_index(drop=True)
        for seed in SEEDS:
            tr, va = train_test_split(src_all, test_size=0.2, stratify=src_all["label"], random_state=seed)
            pool_df, test_df = train_test_split(tgt, test_size=0.5, stratify=tgt["label"], random_state=seed)
            X_tr, y_tr = stack(tr), tr["label"].to_numpy()
            X_va, y_va = stack(va), va["label"].to_numpy()
            X_pool, y_pool = stack(pool_df), pool_df["label"].to_numpy()
            X_test, y_test = stack(test_df), test_df["label"].to_numpy()
            scaler = StandardScaler().fit(X_tr)
            X_tr_s, X_va_s = scaler.transform(X_tr), scaler.transform(X_va)
            X_pool_s, X_test_s = scaler.transform(X_pool), scaler.transform(X_test)

            clf_base = LogisticRegression(max_iter=3000, C=1.0, class_weight="balanced")
            clf_base.fit(X_tr_s, y_tr)
            base_source_acc = float(accuracy_score(y_va, clf_base.predict(X_va_s)))
            base_target_acc = float(accuracy_score(y_test, clf_base.predict(X_test_s)))
            probs = clf_base.predict_proba(X_pool_s)
            ent = entropy(probs)
            classes = clf_base.classes_
            protos = np.stack([X_tr[y_tr == c].mean(axis=0) for c in classes])
            protos = protos / np.maximum(np.linalg.norm(protos, axis=1, keepdims=True), 1e-12)
            dist_source = 1.0 - (X_pool @ protos.T).max(axis=1)
            max_k = max(int(round(b * len(pool_df))) for b in BUDGETS)
            orders = {
                "random": select_random(len(pool_df), max_k, 100 + seed),
                "entropy": select_entropy(ent, max_k),
                "coreset": select_coreset(X_pool, dist_source, max_k),
            }
            oracle = fit_eval(X_tr_s, y_tr, X_va_s, y_va, X_pool_s, y_pool,
                              np.arange(len(pool_df)), X_test_s, y_test)
            for method, order in orders.items():
                for budget in BUDGETS:
                    k = max(1, int(round(budget * len(pool_df))))
                    m = fit_eval(X_tr_s, y_tr, X_va_s, y_va, X_pool_s, y_pool, order[:k], X_test_s, y_test)
                    rows.append({
                        "seed": seed, "target": target_domain, "n_classes": len(valid_classes),
                        "method": method, "budget": budget, "k": k,
                        "base_target_acc": base_target_acc, "oracle_target_acc": oracle["target_acc"],
                        "target_acc": m["target_acc"], "source_acc": m["source_acc"],
                        "source_drop": base_source_acc - m["source_acc"],
                        "recovery": (m["target_acc"] - base_target_acc) /
                                    max(oracle["target_acc"] - base_target_acc, 1e-8),
                    })
            print(f"{target_domain} seed {seed}: base={base_target_acc:.4f} oracle={oracle['target_acc']:.4f}")

    df_out = pd.DataFrame(rows)
    df_out.to_csv(OUT / "results_by_budget.csv", index=False)
    agg = df_out.groupby(["target", "method", "budget"]).agg(
        target_acc_mean=("target_acc", "mean"), target_acc_std=("target_acc", "std"),
        recovery_mean=("recovery", "mean"), source_drop_mean=("source_drop", "mean"),
    ).reset_index()
    agg.to_csv(OUT / "summary_by_budget.csv", index=False)
    overall = df_out.groupby(["method", "budget"]).agg(
        target_acc_mean=("target_acc", "mean"), target_acc_std=("target_acc", "std"),
        recovery_mean=("recovery", "mean"), source_drop_mean=("source_drop", "mean"),
    ).reset_index()
    overall.to_csv(OUT / "overall_by_budget.csv", index=False)
    print("\nOverall:")
    print(overall.round(4).to_string(index=False))

    fig, ax = plt.subplots(figsize=(7.5, 4.2), dpi=180)
    for m, c in [("random", "#5B6770"), ("entropy", "#1F3A5F"), ("coreset", "#E76F51")]:
        sub = overall[overall.method == m].sort_values("budget")
        ax.errorbar(sub["budget"] * 100, sub["target_acc_mean"], yerr=sub["target_acc_std"],
                    marker="o", capsize=2.5, lw=1.6, color=c, label=m)
    ax.set_xlabel("Label budget (% of target pool)"); ax.set_ylabel("Target accuracy")
    ax.set_title("Office-Home M5 adaptation (3 targets × 3 seeds)")
    ax.grid(color="#E5E7EB", linewidth=0.7); ax.set_axisbelow(True); ax.legend(frameon=False)
    fig.tight_layout(); fig.savefig(OUT / "adaptation_curves.png", bbox_inches="tight"); plt.close(fig)

    lines = [
        "# Office-Home M5 budgeted adaptation", "",
        "## Overall by budget", "", overall.round(4).to_string(index=False), "",
        "## By target", "", agg.round(4).to_string(index=False), "",
    ]
    (OUT / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    (OUT / "summary.json").write_text(json.dumps({"budgets": BUDGETS, "methods": ["random", "entropy", "coreset"],
                                                   "overall": overall.to_dict(orient="records")},
                                                  ensure_ascii=False, indent=2, default=float), encoding="utf-8")
    print("saved:", OUT)


if __name__ == "__main__":
    main()
