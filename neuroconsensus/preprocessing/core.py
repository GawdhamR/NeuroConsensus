from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.signal import butter, filtfilt, iirnotch


@dataclass(frozen=True)
class SignalQuality:
    finite: bool
    flatline: bool
    clipping_fraction: float
    saturation_fraction: float
    score: float
    reasons: tuple[str, ...]


def signal_quality(x: np.ndarray, *, clip_quantile: float = 0.999) -> SignalQuality:
    a = np.asarray(x, dtype=float)
    finite = bool(np.isfinite(a).all())
    reasons: list[str] = []
    if not finite:
        reasons.append("NON_FINITE")
        return SignalQuality(False, False, 1.0, 1.0, 0.0, tuple(reasons))
    flatline = bool(np.std(a) < 1e-12 or np.ptp(a) < 1e-10)
    if flatline:
        reasons.append("FLATLINE")
    abs_a = np.abs(a)
    q = float(np.quantile(abs_a, clip_quantile)) if a.size else 0.0
    clipping_fraction = float(np.mean(abs_a >= q)) if q > 0 else float(flatline)
    saturation_fraction = float(np.mean(abs_a >= np.max(abs_a) * 0.999999)) if np.max(abs_a, initial=0) > 0 else 0.0
    if saturation_fraction > 0.01:
        reasons.append("SATURATION")
    score = max(0.0, 1.0 - 0.7 * float(flatline) - min(0.3, saturation_fraction * 3))
    return SignalQuality(True, flatline, clipping_fraction, saturation_fraction, score, tuple(reasons))


def baseline_noise_outliers(data: np.ndarray, *, threshold_mad: float = 8.0) -> set[int]:
    """Flag unusually high baseline RMS relative to a recording's bipolar channels."""
    values = np.asarray(data, dtype=float)
    if values.ndim != 2 or len(values) < 5:
        return set()
    rms = np.sqrt(np.mean(values**2, axis=1))
    valid = np.isfinite(rms)
    if valid.sum() < 5:
        return set()
    median = float(np.median(rms[valid]))
    mad = float(np.median(np.abs(rms[valid] - median))) * 1.4826
    if mad <= np.finfo(float).eps:
        return set()
    return {int(i) for i in np.flatnonzero(valid & (rms > median + threshold_mad * mad))}


def notch_filter(x: np.ndarray, sfreq: float, line_hz: float = 60.0) -> np.ndarray:
    y = np.asarray(x, dtype=float)
    for freq in np.arange(line_hz, sfreq / 2, line_hz):
        b, a = iirnotch(freq, Q=30.0, fs=sfreq)
        y = filtfilt(b, a, y)
    return y


def bandpass_filter(x: np.ndarray, sfreq: float, highpass_hz: float = 1.0, lowpass_hz: float = 100.0) -> np.ndarray:
    nyq = sfreq / 2.0
    hi = min(lowpass_hz, nyq * 0.95)
    if not 0 < highpass_hz < hi:
        raise ValueError("invalid bandpass for sampling frequency")
    sos = butter(4, [highpass_hz, hi], btype="bandpass", fs=sfreq, output="sos")
    from scipy.signal import sosfiltfilt
    return sosfiltfilt(sos, np.asarray(x, dtype=float))


def bipolar_reference(data: np.ndarray, pairs: list[tuple[int, int]]) -> np.ndarray:
    a = np.asarray(data, dtype=float)
    if a.ndim != 2:
        raise ValueError("data must be channels x samples")
    return np.stack([a[i] - a[j] for i, j in pairs], axis=0)


def common_average_reference(data: np.ndarray) -> np.ndarray:
    a = np.asarray(data, dtype=float)
    if a.ndim != 2:
        raise ValueError("data must be channels x samples")
    return a - np.mean(a, axis=0, keepdims=True)


def extract_window(data: np.ndarray, sfreq: float, event_sample: int, start_s: float, end_s: float) -> np.ndarray:
    start = event_sample + round(start_s * sfreq)
    stop = event_sample + round(end_s * sfreq)
    if start < 0 or stop > data.shape[-1] or stop <= start:
        raise ValueError("requested window is incomplete")
    return data[..., start:stop]


def baseline_z(value: float, baseline_values: np.ndarray, *, robust: bool = False) -> float:
    b = np.asarray(baseline_values, dtype=float)
    if b.size < 2 or not np.isfinite(b).all():
        raise ValueError("baseline requires at least two finite values")
    if robust:
        center = float(np.median(b))
        mad = float(np.median(np.abs(b - center))) * 1.4826
        scale = mad
    else:
        center = float(np.mean(b))
        scale = float(np.std(b, ddof=1))
    tolerance = np.finfo(float).eps * max(1.0, abs(center), float(np.max(np.abs(b))))
    if scale <= tolerance:
        raise ValueError("baseline scale is numerically zero")
    return (float(value) - center) / scale
