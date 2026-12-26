from __future__ import annotations

import numpy as np


def patient_bootstrap_ci(patient_ids: np.ndarray, values: np.ndarray, *, n_boot: int = 2000, alpha: float = 0.05, seed: int = 0) -> tuple[float, float]:
    ids = np.asarray(patient_ids)
    v = np.asarray(values, dtype=float)
    unique = np.unique(ids)
    if unique.size < 2:
        raise ValueError("at least two patients required")
    by_patient = {pid: float(np.mean(v[ids == pid])) for pid in unique}
    rng = np.random.default_rng(seed)
    samples = np.empty(n_boot)
    for i in range(n_boot):
        draw = rng.choice(unique, size=unique.size, replace=True)
        samples[i] = np.mean([by_patient[p] for p in draw])
    return float(np.quantile(samples, alpha / 2)), float(np.quantile(samples, 1 - alpha / 2))
