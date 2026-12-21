# -*- coding: utf-8 -*-
"""M1 streaming drift protocol stress test on PACS and Office-Home."""
import json
import sys
import zlib
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import rbf_kernel
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.drift.detectors import adwin_alarms, median_heuristic_gamma  # noqa: E402

FEAT = ROOT / "data" / "features"
PACS_CACHES = {
    "cartoon": FEAT / "pacs_vitb14_336_photo_cartoon_l2.parquet",
    "art_painting": FEAT / "pacs_vitb14_336_photo_art_painting_l2.parquet",
    "sketch": FEAT / "pacs_vitb14_336_photo_sketch_l2.parquet",
}
OFFICE_CACHE = FEAT / "office_home_vitb14_336_l2.parquet"
OUT = ROOT / "results" / "drift_protocol"
OUT.mkdir(parents=True, exist_ok=True)
SEEDS = [0, 1, 2]
WINDOW_CONFIGS = [(256, 128), (256, 256), (512, 256)]
KS = [5.0, 7.0]
ADWIN_DELTA = 0.002
MAX_REF = 512


def stable_seed(*parts):
    return zlib.crc32("|".join(map(str, parts)).encode("utf-8")) & 0xFFFFFFFF


def stack(df):
    return np.vstack([np.asarray(x, dtype=np.float32) for x in df["embedding"].values])


def norm_domain(s):
    return str(s).strip().lower().replace(" ", "_").replace("-", "_")


def sample(X, n, rng):
    idx = rng.integers(0, len(X), size=n)
    return X[idx]


def make_stream(scenario, Xs, Xt, rng):
    if scenario == "abrupt":
        stream = np.vstack([sample(Xs, 2048, rng), sample(Xt, 4096, rng)])
        return stream, {"onset": 2048, "mid": 2048, "full": 2048, "return": None}
    if scenario == "gradual":
        L = 2048
        s0 = sample(Xs, 1024, rng)
        trans = np.empty((L, Xs.shape[1]), dtype=np.float32)
        p = (np.arange(L) + 1) / L
        for t in range(L):
            draw_t = rng.random() < p[t]
            trans[t] = (Xt[rng.integers(0, len(Xt))] if draw_t else Xs[rng.integers(0, len(Xs))])
        tail = sample(Xt, 2048, rng)
        stream = np.vstack([s0, trans, tail])
        return stream, {"onset": 1024, "mid": 1024 + L // 2, "full": 1024 + L, "return": None}
    if scenario == "recovery":
        stream = np.vstack([sample(Xs, 1024, rng), sample(Xt, 2048, rng), sample(Xs, 1024, rng)])
        return stream, {"onset": 1024, "mid": 1024, "full": 1024, "return": 3072}
    raise ValueError(scenario)


class MMDScorer:
    def __init__(self, ref, gamma):
        self.ref = ref
        self.gamma = gamma
        self.krr = float(rbf_kernel(ref, ref, gamma=gamma).mean())

    def score_windows(self, stream, window, step):
        starts = list(range(0, len(stream) - window + 1, step))
        scores = []
        for s in starts:
            w = stream[s:s + window]
            kww = float(rbf_kernel(w, w, gamma=self.gamma).mean())
            krw = float(rbf_kernel(w, self.ref, gamma=self.gamma).mean())
            scores.append(self.krr + kww - 2.0 * krw)
        return np.asarray(starts, dtype=int), np.asarray(scores, dtype=float)


def evaluate_threshold(starts, scores, info, threshold, cal_fpr):
    ends = starts + WINDOW
    onset = info["onset"]
    mid = info["mid"]
    # drift alarm after onset
    masks_after = ends > onset
    det = bool(np.any(masks_after & (scores > threshold)))
    if det:
        first_idx = int(np.flatnonzero(masks_after & (scores > threshold))[0])
        delay = int(ends[first_idx] - onset)
        # delay relative to 50% mixture point
        masks_mid = ends > mid
        idx_mid = np.flatnonzero(masks_mid & (scores > threshold))
        delay_mid = int(max(0, ends[idx_mid[0]] - mid)) if len(idx_mid) else None
    else:
        delay = None; delay_mid = None
    # source windows: windows ending before/at onset (fully source for abrupt/gradual; for recovery also use initial)
    src_mask = ends <= onset
    source_fpr = float((scores[src_mask] > threshold).mean()) if src_mask.sum() else float("nan")
    rec_detected = None; rec_delay = None; post_fpr = None
    if info["return"] is not None:
        ret = info["return"]
        post_mask = starts >= ret
        if post_mask.sum():
            ok = scores[post_mask] <= threshold
            rec_detected = bool(ok.any())
            if rec_detected:
                idx = int(np.flatnonzero(ok)[0])
                rec_delay = int((starts[post_mask][idx] + WINDOW) - ret)
            post_fpr = float((scores[post_mask] > threshold).mean())
    return {"drift_detected": det, "delay_samples": delay, "delay_mid_samples": delay_mid,
            "source_fpr": source_fpr, "recovery_detected": rec_detected,
            "recovery_delay_samples": rec_delay, "post_recovery_fpr": post_fpr, "cal_fpr": cal_fpr}


def evaluate_adwin(starts, scores, info):
    ends = starts + WINDOW
    alarms = adwin_alarms(scores.tolist(), delta=ADWIN_DELTA)
    onset = info["onset"]
    det = False; delay = None; source_flags = []
    src_mask = ends <= onset
    for a in alarms:
        t = int(ends[a])
        if t <= onset:
            source_flags.append(1)
    for a in alarms:
        t = int(ends[a])
        if t > onset:
            det = True
            delay = min(delay, t - onset) if delay is not None else t - onset
    source_fpr = float(np.sum(source_flags) / max(int(src_mask.sum()), 1))
    return {"drift_detected": det, "delay_samples": delay, "delay_mid_samples": None,
            "source_fpr": source_fpr, "recovery_detected": None, "recovery_delay_samples": None,
            "post_recovery_fpr": None, "cal_fpr": None}


def main():
    global WINDOW
    datasets = {}
    # PACS pools
    for seed in SEEDS:
        for target, cache in PACS_CACHES.items():
            feats = pd.read_parquet(cache)
            photo = feats[feats.domain == "photo"].reset_index(drop=True)
            tgt = feats[feats.domain.astype(str) == target].reset_index(drop=True)
            tr, va = train_test_split(photo, test_size=0.2, stratify=photo["label"], random_state=seed)
            Xs, Xv = stack(tr), stack(va)
            if len(Xv) > MAX_REF:
                rng = np.random.default_rng(seed)
                Xv = Xv[rng.choice(len(Xv), MAX_REF, replace=False)]
            datasets[("pacs", target, seed)] = (Xs, Xv, stack(tgt))
    # Office-Home pools
    df = pd.read_parquet(OFFICE_CACHE)
    df["domain"] = df["domain"].map(norm_domain)
    source_domain = "real_world" if "real_world" in df["domain"].unique() else sorted(df["domain"].unique())[0]
    target_domains = [d for d in sorted(df["domain"].unique()) if d != source_domain]
    for seed in SEEDS:
        src = df[df.domain == source_domain].reset_index(drop=True)
        tr, va = train_test_split(src, test_size=0.2, stratify=src["label"], random_state=seed)
        Xs, Xv = stack(tr), stack(va)
        rng = np.random.default_rng(seed)
        if len(Xv) > MAX_REF:
            Xv = Xv[rng.choice(len(Xv), MAX_REF, replace=False)]
        for target in target_domains:
            tgt = df[df.domain == target].reset_index(drop=True)
            datasets[("office_home", target, seed)] = (Xs, Xv, stack(tgt))

    rows = []
    example = None
    for (dataset, target, seed), (Xs, Xv, Xt) in datasets.items():
        gamma = median_heuristic_gamma(Xv, Xt, seed=seed)
        scorer = MMDScorer(Xv, gamma)
        # calibration source stream (independent)
        for window, step in WINDOW_CONFIGS:
            WINDOW = window
            cal_rng = np.random.default_rng(90000 + seed * 7 + window + step)
            cal_stream = sample(Xs, 2048, cal_rng)
            cal_starts, cal_scores = scorer.score_windows(cal_stream, window, step)
            thr_by_k = {k: float(cal_scores.mean() + k * (cal_scores.std(ddof=1) + 1e-12)) for k in KS}
            cal_fpr_by_k = {k: float((cal_scores > thr_by_k[k]).mean()) for k in KS}
            for scenario in ["abrupt", "gradual", "recovery"]:
                rng = np.random.default_rng(stable_seed(dataset, target, seed, scenario, window, step))
                stream, info = make_stream(scenario, Xs, Xt, rng)
                starts, scores = scorer.score_windows(stream, window, step)
                for k in KS:
                    m = evaluate_threshold(starts, scores, info, thr_by_k[k], cal_fpr_by_k[k])
                    rows.append({"dataset": dataset, "target": target, "scenario": scenario,
                                 "window": window, "step": step, "detector": "threshold",
                                 "param": f"k={int(k)}", "seed": seed, **m})
                if scenario != "recovery":
                    m = evaluate_adwin(starts, scores, info)
                    rows.append({"dataset": dataset, "target": target, "scenario": scenario,
                                 "window": window, "step": step, "detector": "adwin",
                                 "param": f"delta={ADWIN_DELTA}", "seed": seed, **m})
                if example is None and dataset == "pacs" and target == "cartoon" and seed == 0 and (window, step) == (256, 128) and scenario == "abrupt":
                    example = (starts, scores, info, thr_by_k[7.0], window)
        print(f"{dataset} {target} seed {seed} done")

    df_out = pd.DataFrame(rows)
    df_out.to_csv(OUT / "drift_trials.csv", index=False)

    keys = ["dataset", "scenario", "window", "step", "detector", "param"]
    def agg_group(df):
        g = df.groupby(keys).agg(
            n_trials=("seed", "size"),
            detection_rate=("drift_detected", "mean"),
            delay_mean=("delay_samples", "mean"),
            delay_median=("delay_samples", "median"),
            delay_std=("delay_samples", "std"),
            delay_mid_mean=("delay_mid_samples", "mean"),
            source_fpr_mean=("source_fpr", "mean"),
            recovery_rate=("recovery_detected", "mean"),
            recovery_delay_mean=("recovery_delay_samples", "mean"),
            post_recovery_fpr_mean=("post_recovery_fpr", "mean"),
            cal_fpr_mean=("cal_fpr", "mean"),
        ).reset_index()
        return g
    summary = agg_group(df_out)
    summary.to_csv(OUT / "summary_by_setting.csv", index=False)
    overall = agg_group(df_out.assign(dataset="ALL"))
    # exclude ALL from per-dataset summary; compute separately
    overall = df_out.assign(dataset="ALL").groupby(["scenario", "window", "step", "detector", "param"]).agg(
        n_trials=("seed", "size"),
        detection_rate=("drift_detected", "mean"),
        delay_mean=("delay_samples", "mean"),
        delay_median=("delay_samples", "median"),
        delay_std=("delay_samples", "std"),
        delay_mid_mean=("delay_mid_samples", "mean"),
        source_fpr_mean=("source_fpr", "mean"),
        recovery_rate=("recovery_detected", "mean"),
        recovery_delay_mean=("recovery_delay_samples", "mean"),
        post_recovery_fpr_mean=("post_recovery_fpr", "mean"),
        cal_fpr_mean=("cal_fpr", "mean"),
    ).reset_index()
    overall.to_csv(OUT / "summary_overall.csv", index=False)

    print("\nPer dataset summary:")
    print(summary.round(3).to_string(index=False))
    print("\nOverall:")
    print(overall.round(3).to_string(index=False))

    # plots: detection rate and delay by scenario / detector / window (using w256_s128)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2), dpi=180)
    sub = summary[(summary.window == 256) & (summary.step == 128)]
    for ax, scenario in zip(axes, ["abrupt", "gradual", "recovery"]):
        s = sub[sub.scenario == scenario]
        for (det, param), g in s.groupby(["detector", "param"]):
            g = g.groupby("dataset").agg(detection_rate=("detection_rate", "mean"),
                                          delay_mean=("delay_mean", "mean"),
                                          source_fpr_mean=("source_fpr_mean", "mean")).reset_index()
            ax.plot(g["dataset"], g["detection_rate"], "o-", label=f"{det}-{param}")
        ax.set_title(f"{scenario}: detection rate (w256/s128)")
        ax.set_ylim(-0.05, 1.05); ax.grid(color="#E5E7EB", linewidth=0.7); ax.set_axisbelow(True)
    axes[0].legend(frameon=False, fontsize=7)
    fig.tight_layout(); fig.savefig(OUT / "drift_detection_rate.png", bbox_inches="tight"); plt.close(fig)

    fig, axes = plt.subplots(2, 1, figsize=(11, 6.2), dpi=180)
    # example MMD curves for PACS cartoon seed0 (use abrupt example + recompute gradual/recovery)
    Xs, Xv, Xt = datasets[("pacs", "cartoon", 0)]
    scorer = MMDScorer(Xv, median_heuristic_gamma(Xv, Xt, seed=0))
    for ax, scenario in zip(axes, ["abrupt", "gradual"]):
        rng = np.random.default_rng(stable_seed("pacs", "cartoon", 0, scenario, 256, 128))
        stream, info = make_stream(scenario, Xs, Xt, rng)
        starts, scores = scorer.score_windows(stream, 256, 128)
        # threshold calibrated as in main
        cal = sample(Xs, 2048, np.random.default_rng(90000 + 0 + 256 + 128))
        _, cal_sc = scorer.score_windows(cal, 256, 128)
        thr = cal_sc.mean() + 7.0 * (cal_sc.std(ddof=1) + 1e-12)
        ax.plot(starts + 256, scores, color="#1F3A5F", lw=1.2)
        ax.axhline(thr, color="#E76F51", ls="--", lw=1.2, label="threshold k=7")
        ax.axvline(info["onset"], color="#111827", ls=":", lw=1.0, label="drift onset")
        if scenario == "gradual":
            ax.axvline(info["mid"], color="#8B7E5A", ls=":", lw=1.0, label="50% mixture")
        ax.set_xlabel("samples observed"); ax.set_ylabel("window MMD")
        ax.set_title(f"PACS cartoon seed0: {scenario}")
        ax.grid(color="#E5E7EB", linewidth=0.7); ax.legend(frameon=False, fontsize=7)
    fig.tight_layout(); fig.savefig(OUT / "example_mmd_streams.png", bbox_inches="tight"); plt.close(fig)

    out = {
        "config": {"seeds": SEEDS, "window_configs": WINDOW_CONFIGS, "ks": KS,
                   "adwin_delta": ADWIN_DELTA, "max_ref": MAX_REF},
        "overall": overall.to_dict(orient="records"),
        "per_dataset": summary.to_dict(orient="records"),
        "n_trials": int(len(df_out)),
    }
    (OUT / "summary.json").write_text(json.dumps(out, ensure_ascii=False, indent=2, default=float), encoding="utf-8")
    lines = [
        "# M1 streaming drift protocol stress test", "",
        "Scenarios: abrupt (2084 source -> 4096 target), gradual (1024 source -> 2048 linear mixture -> 2048 target), "
        "recovery (1024 source -> 2048 target -> 1024 source).",
        "Threshold calibrated on a separate source stream; delay measured in samples from drift onset.", "",
        "## Overall", "", overall.round(3).to_string(index=False), "",
        "## Per dataset", "", summary.round(3).to_string(index=False), "",
    ]
    (OUT / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    print("saved:", OUT)


if __name__ == "__main__":
    main()
