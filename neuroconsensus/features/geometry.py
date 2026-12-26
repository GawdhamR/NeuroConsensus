from __future__ import annotations

import numpy as np


def pairwise_distances_mm(coords: np.ndarray) -> np.ndarray:
    c = np.asarray(coords, dtype=float)
    if c.ndim != 2 or c.shape[1] != 3:
        raise ValueError("coords must be n x 3")
    diff = c[:, None, :] - c[None, :, :]
    return np.sqrt(np.sum(diff * diff, axis=2))


def adjacency_from_distance(coords: np.ndarray, *, max_distance_mm: float = 12.0) -> np.ndarray:
    d = pairwise_distances_mm(coords)
    adj = (d > 0) & (d <= max_distance_mm)
    return adj.astype(int)
