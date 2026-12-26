from __future__ import annotations

import numpy as np


def temporal_features(values: np.ndarray, times_s: np.ndarray, *, threshold: float) -> dict[str, float]:
    v = np.asarray(values, dtype=float)
    t = np.asarray(times_s, dtype=float)
    if v.ndim != 1 or t.ndim != 1 or v.size != t.size or v.size < 2:
        raise ValueError("values and times_s must be matching 1D arrays")
    if not np.isfinite(v).all() or not np.isfinite(t).all() or np.any(np.diff(t) <= 0):
        raise ValueError("times must be finite and strictly increasing")
    slope = float(np.polyfit(t, v, 1)[0])
    above = v >= threshold
    crossing = float(t[np.argmax(above)]) if above.any() else float("nan")
    if above.any():
        dt = np.diff(t, append=t[-1] + np.median(np.diff(t)))
        duration = float(np.sum(dt[above]))
    else:
        duration = 0.0
    return {
        "rate_of_increase": slope,
        "time_to_threshold": crossing,
        "maximum_baseline_deviation": float(np.max(np.abs(v))),
        "abnormal_duration": duration,
    }


def activation_order(crossing_times: np.ndarray) -> np.ndarray:
    x = np.asarray(crossing_times, dtype=float)
    finite = np.isfinite(x)
    out = np.full(x.shape, -1, dtype=int)
    idx = np.flatnonzero(finite)
    order = idx[np.argsort(x[finite], kind="stable")]
    out[order] = np.arange(1, order.size + 1)
    return out


class TrainingDerivedAbnormalityThreshold:
    """Learn an abnormality threshold from training-patient trajectories only.

    The caller is responsible for fitting this object inside each training fold. Keeping the
    state explicit makes it impossible for the helper itself to consult held-out trajectories.
    """

    def __init__(self, quantile: float = 0.95):
        if not 0.5 < quantile < 1.0:
            raise ValueError("quantile must be between 0.5 and 1")
        self.quantile = float(quantile)
        self.threshold_: float | None = None

    def fit(self, training_values: list[np.ndarray]) -> "TrainingDerivedAbnormalityThreshold":
        arrays = [np.asarray(x, dtype=float).ravel() for x in training_values]
        if not arrays or any(x.size == 0 or not np.isfinite(x).all() for x in arrays):
            raise ValueError("training trajectories must be non-empty and finite")
        pooled = np.concatenate(arrays)
        self.threshold_ = float(np.quantile(pooled, self.quantile))
        return self

    def transform(self, values: np.ndarray, times_s: np.ndarray) -> dict[str, float]:
        if self.threshold_ is None:
            raise RuntimeError("threshold must be fitted on training data first")
        return temporal_features(values, times_s, threshold=self.threshold_)
