from __future__ import annotations

import numpy as np
from scipy.signal import welch

BANDS: dict[str, tuple[float, float]] = {
    "delta": (1.0, 4.0),
    "theta": (4.0, 8.0),
    "alpha": (8.0, 13.0),
    "beta": (13.0, 30.0),
    "low_gamma": (30.0, 55.0),
    "high_gamma": (65.0, 100.0),
}


def high_gamma_available(sfreq: float, lowpass_hz: float | None = None) -> bool:
    nyquist = sfreq / 2.0
    cap = nyquist if lowpass_hz is None else min(nyquist, lowpass_hz)
    return sfreq >= 256.0 and cap >= 100.0


def spectral_features(x: np.ndarray, sfreq: float, *, lowpass_hz: float | None = None) -> dict[str, float | bool]:
    a = np.asarray(x, dtype=float)
    if a.ndim != 1 or a.size < 8 or not np.isfinite(a).all():
        raise ValueError("expected finite 1D signal")
    if sfreq <= 0:
        raise ValueError("sfreq must be positive")
    nperseg = min(a.size, max(64, int(sfreq)))
    freqs, psd = welch(a, fs=sfreq, nperseg=nperseg)
    psd = np.maximum(psd, np.finfo(float).tiny)
    out: dict[str, float | bool] = {}
    for name, (lo, hi) in BANDS.items():
        available = hi <= sfreq / 2 and (lowpass_hz is None or hi <= lowpass_hz)
        if name == "high_gamma":
            available = available and high_gamma_available(sfreq, lowpass_hz)
        out[f"{name}_available"] = bool(available)
        mask = (freqs >= lo) & (freqs < hi)
        out[f"{name}_power"] = float(np.trapezoid(psd[mask], freqs[mask])) if available and mask.sum() >= 2 else float("nan")
    prob = psd / psd.sum()
    out["spectral_entropy"] = float(-(prob * np.log2(prob)).sum() / np.log2(prob.size))
    valid = (freqs >= 2) & (freqs <= min(80, sfreq / 2 - 1))
    if valid.sum() >= 3:
        slope = np.polyfit(np.log10(freqs[valid]), np.log10(psd[valid]), 1)[0]
        out["spectral_slope"] = float(slope)
    else:
        out["spectral_slope"] = float("nan")
    out["broadband_power"] = float(np.trapezoid(psd[freqs >= 1], freqs[freqs >= 1]))
    return out
