from __future__ import annotations

import numpy as np
from scipy.signal import hilbert


def amplitude_envelope_correlation(data: np.ndarray) -> np.ndarray:
    x = np.asarray(data, dtype=float)
    if x.ndim != 2:
        raise ValueError("data must be channels x samples")
    env = np.abs(hilbert(x, axis=1))
    return np.corrcoef(env)


def phase_locking_value(data: np.ndarray) -> np.ndarray:
    x = np.asarray(data, dtype=float)
    if x.ndim != 2:
        raise ValueError("data must be channels x samples")
    phase = np.angle(hilbert(x, axis=1))
    n = x.shape[0]
    out = np.eye(n)
    for i in range(n):
        for j in range(i + 1, n):
            value = np.abs(np.mean(np.exp(1j * (phase[i] - phase[j]))))
            out[i, j] = out[j, i] = value
    return out


def node_strength(connectivity: np.ndarray) -> np.ndarray:
    c = np.asarray(connectivity, dtype=float)
    if c.ndim != 2 or c.shape[0] != c.shape[1]:
        raise ValueError("connectivity must be square")
    return np.sum(c - np.diag(np.diag(c)), axis=1)
