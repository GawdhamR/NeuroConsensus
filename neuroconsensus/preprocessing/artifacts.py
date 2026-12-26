from __future__ import annotations

import numpy as np


def valid_baseline_windows(windows: np.ndarray, *, mad_multiplier: float = 8.0, min_windows: int = 20) -> np.ndarray:
    w = np.asarray(windows, dtype=float)
    if w.ndim != 2:
        raise ValueError("windows must be window x samples")
    if not np.isfinite(w).all():
        raise ValueError("baseline windows contain non-finite samples")
    rms = np.sqrt(np.mean(w * w, axis=1))
    med = float(np.median(rms))
    mad = float(np.median(np.abs(rms - med)))
    scale = max(mad, np.finfo(float).eps)
    flat = np.std(w, axis=1) <= 1e-12
    keep = (rms <= med + mad_multiplier * scale) & ~flat
    if int(keep.sum()) < min_windows:
        raise ValueError("insufficient valid baseline windows")
    return keep
