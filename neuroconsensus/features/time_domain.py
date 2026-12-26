from __future__ import annotations

import numpy as np
from scipy.signal import hilbert
from scipy.stats import kurtosis, skew


def _as_1d(x: np.ndarray) -> np.ndarray:
    a = np.asarray(x, dtype=float)
    if a.ndim != 1 or a.size < 3 or not np.isfinite(a).all():
        raise ValueError("expected finite 1D signal with at least 3 samples")
    return a


def line_length(x: np.ndarray) -> float:
    a = _as_1d(x)
    return float(np.abs(np.diff(a)).sum())


def rms(x: np.ndarray) -> float:
    a = _as_1d(x)
    return float(np.sqrt(np.mean(a * a)))


def hjorth(x: np.ndarray) -> tuple[float, float, float]:
    a = _as_1d(x)
    d1 = np.diff(a)
    d2 = np.diff(d1)
    activity = float(np.var(a))
    if activity <= 0:
        return activity, 0.0, 0.0
    mobility = float(np.sqrt(np.var(d1) / activity))
    complexity = 0.0 if mobility == 0 else float(np.sqrt(np.var(d2) / np.var(d1)) / mobility)
    return activity, mobility, complexity


def zero_crossing_rate(x: np.ndarray) -> float:
    a = _as_1d(x)
    centered = a - np.median(a)
    return float(np.count_nonzero(np.diff(np.signbit(centered))) / (a.size - 1))


def time_features(x: np.ndarray, *, abnormal_threshold: float | None = None) -> dict[str, float]:
    a = _as_1d(x)
    activity, mobility, complexity = hjorth(a)
    env = np.abs(hilbert(a))
    threshold = float(abnormal_threshold) if abnormal_threshold is not None else float(np.median(np.abs(a)) * 3)
    return {
        "line_length": line_length(a),
        "rms": rms(a),
        "variance": float(np.var(a)),
        "kurtosis": float(kurtosis(a, fisher=True, bias=False)),
        "skewness": float(skew(a, bias=False)),
        "hjorth_activity": activity,
        "hjorth_mobility": mobility,
        "hjorth_complexity": complexity,
        "zero_crossing_rate": zero_crossing_rate(a),
        "peak_to_peak": float(np.ptp(a)),
        "envelope_mean": float(np.mean(env)),
        "envelope_std": float(np.std(env)),
        "persistence": float(np.mean(np.abs(a) > threshold)),
    }
