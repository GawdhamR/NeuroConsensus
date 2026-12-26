from __future__ import annotations

import numpy as np


def risk_coverage(loss: np.ndarray, uncertainty: np.ndarray, coverages: tuple[float, ...] = (1.0, 0.9, 0.8, 0.7, 0.6, 0.5)) -> list[dict[str, float]]:
    l = np.asarray(loss, dtype=float)
    u = np.asarray(uncertainty, dtype=float)
    if l.shape != u.shape or l.ndim != 1:
        raise ValueError("loss and uncertainty must be matching 1D arrays")
    order = np.argsort(u, kind="stable")
    rows: list[dict[str, float]] = []
    for coverage in coverages:
        if not 0 < coverage <= 1:
            raise ValueError("coverage must be in (0,1]")
        count = max(1, int(np.floor(len(order) * coverage)))
        keep = order[:count]
        rows.append({"coverage": count / len(order), "risk": float(np.mean(l[keep])), "retained": float(count)})
    return rows
