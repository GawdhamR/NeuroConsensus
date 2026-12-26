from __future__ import annotations

from collections import defaultdict

import numpy as np


def cross_seizure_consensus(rows: list[dict], *, contact_key: str = "contact", onset_key: str = "onset_probability", spread_key: str = "spread_probability", stability_key: str = "preprocessing_stability", high_rank_threshold: float = 0.5) -> list[dict]:
    grouped: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        grouped[str(row[contact_key])].append(row)
    result = []
    for contact, group in grouped.items():
        onset = np.asarray([float(r[onset_key]) for r in group])
        spread = np.asarray([float(r[spread_key]) for r in group])
        stability = np.asarray([float(r[stability_key]) for r in group])
        result.append({
            "contact": contact,
            "seizures_observed": len(group),
            "high_rank_recurrence": float(np.mean(onset >= high_rank_threshold)),
            "mean_onset_probability": float(np.mean(onset)),
            "mean_spread_probability": float(np.mean(spread)),
            "onset_variability": float(np.std(onset, ddof=1)) if len(group) > 1 else 0.0,
            "methodological_stability": float(np.mean(stability)),
        })
    return sorted(result, key=lambda r: (-r["mean_onset_probability"], r["contact"]))
