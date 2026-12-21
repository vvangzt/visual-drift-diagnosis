# -*- coding: utf-8 -*-
"""Window-level MMD drift scores and ADWIN change-point detection."""
import numpy as np
from river.drift import ADWIN
from sklearn.metrics.pairwise import pairwise_distances, rbf_kernel


def median_heuristic_gamma(X: np.ndarray, Y: np.ndarray,
                           seed: int = 0, max_samples: int = 512) -> float:
    rng = np.random.default_rng(seed)
    xs = X[rng.choice(len(X), min(len(X), max_samples), replace=False)]
    ys = Y[rng.choice(len(Y), min(len(Y), max_samples), replace=False)]
    z = np.vstack([xs, ys])
    d2 = pairwise_distances(z, squared=True)
    off = d2[d2 > 0]
    med = float(np.median(off)) if off.size else 1.0
    return 1.0 / (2.0 * med) if med > 0 else 1.0 / z.shape[1]


def mmd_rbf(X: np.ndarray, Y: np.ndarray, gamma: float) -> float:
    kxx = rbf_kernel(X, X, gamma=gamma)
    kyy = rbf_kernel(Y, Y, gamma=gamma)
    kxy = rbf_kernel(X, Y, gamma=gamma)
    return float(kxx.mean() + kyy.mean() - 2.0 * kxy.mean())


def make_windows(X: np.ndarray, window: int, step: int):
    starts = list(range(0, len(X) - window + 1, step))
    return [X[s:s + window] for s in starts], starts


def adwin_alarms(series, delta: float = 0.002):
    adwin = ADWIN(delta=delta)
    alarms = []
    for i, value in enumerate(series):
        adwin.update(float(value))
        if adwin.drift_detected:
            alarms.append(i)
    return alarms


def threshold_alarm(m_s, m_t, k: float = 7.0):
    """Calibrate a robust threshold on source windows, then alarm on target windows.

    The first half of the source windows calibrates the threshold; the remaining
    source windows estimate the false-positive rate. This avoids using target
    labels and is suitable for a short MVP stream.
    """
    m_s = np.asarray(m_s, dtype=float)
    m_t = np.asarray(m_t, dtype=float)
    n_cal = max(3, len(m_s) // 2)
    cal, hold = m_s[:n_cal], m_s[n_cal:]
    threshold = float(cal.mean() + k * (cal.std() + 1e-12))
    flags_t = m_t > threshold
    first = np.flatnonzero(flags_t)
    delay = None if first.size == 0 else int(first[0])
    fpr = float((hold > threshold).mean()) if len(hold) else 0.0
    return delay, fpr, threshold, flags_t
