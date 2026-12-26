from __future__ import annotations

import numpy as np

from neuroconsensus.features.spectral import spectral_features
from neuroconsensus.features.time_domain import time_features
from neuroconsensus.preprocessing.artifacts import valid_baseline_windows
from neuroconsensus.preprocessing.core import baseline_z


def _one_second_windows(data: np.ndarray, sfreq: float) -> np.ndarray:
    n = int(round(sfreq))
    usable = data.shape[-1] // n * n
    if usable < n:
        raise ValueError("baseline shorter than one second")
    return data[..., :usable].reshape(*data.shape[:-1], -1, n)


def baseline_normalized_contact_features(
    baseline_signal: np.ndarray,
    target_signal: np.ndarray,
    sfreq: float,
    *,
    lowpass_hz: float = 100.0,
    artifact_mad: float = 8.0,
    min_baseline_windows: int = 20,
    robust_normalization: bool = False,
) -> dict[str, float | bool]:
    b = np.asarray(baseline_signal, dtype=float)
    t = np.asarray(target_signal, dtype=float)
    if b.ndim != 1 or t.ndim != 1:
        raise ValueError("signals must be 1D")
    windows = _one_second_windows(b, sfreq)
    keep = valid_baseline_windows(windows, mad_multiplier=artifact_mad, min_windows=min_baseline_windows)
    windows = windows[keep]
    tf_target = time_features(t)
    sf_target = spectral_features(t, sfreq, lowpass_hz=lowpass_hz)
    out: dict[str, float | bool] = {}
    baseline_time = [time_features(w) for w in windows]
    for name, value in tf_target.items():
        baseline_values = np.asarray([row[name] for row in baseline_time], dtype=float)
        try:
            out[f"{name}_z"] = baseline_z(value, baseline_values, robust=robust_normalization)
        except ValueError:
            out[f"{name}_z"] = float("nan")
    numeric_spectral = [
        k for k, v in sf_target.items() if isinstance(v, float) and not k.endswith("_available")
    ]
    baseline_spectral = [spectral_features(w, sfreq, lowpass_hz=lowpass_hz) for w in windows]
    for name in numeric_spectral:
        value = float(sf_target[name])
        values = np.asarray([float(row[name]) for row in baseline_spectral], dtype=float)
        finite = np.isfinite(values)
        if np.isfinite(value) and finite.sum() >= 2:
            try:
                out[f"{name}_z"] = baseline_z(value, values[finite], robust=robust_normalization)
            except ValueError:
                out[f"{name}_z"] = float("nan")
        else:
            out[f"{name}_z"] = float("nan")
    for name, value in sf_target.items():
        if name.endswith("_available"):
            out[name] = bool(value)
    out["valid_baseline_windows"] = float(windows.shape[0])
    return out
