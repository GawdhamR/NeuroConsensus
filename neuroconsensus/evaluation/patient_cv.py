from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.model_selection import GroupKFold

from neuroconsensus.models.elastic_net import ExpandedBinomialElasticNet


@dataclass(frozen=True)
class FoldPrediction:
    held_out_patient: str
    indices: np.ndarray
    probability: np.ndarray
    C: float
    l1_ratio: float


def assert_patient_exclusive(train_groups: np.ndarray, test_groups: np.ndarray) -> None:
    overlap = set(map(str, train_groups)) & set(map(str, test_groups))
    if overlap:
        raise AssertionError(f"patient leakage detected: {sorted(overlap)}")


def _candidate_loss(X: np.ndarray, k: np.ndarray, n: np.ndarray, groups: np.ndarray, C: float, l1_ratio: float, soft: bool) -> float:
    unique = np.unique(groups)
    splits = min(4, unique.size)
    if splits < 2:
        return float("inf")
    cv = GroupKFold(n_splits=splits)
    losses: list[float] = []
    for tr, va in cv.split(X, groups=groups):
        assert_patient_exclusive(groups[tr], groups[va])
        model = ExpandedBinomialElasticNet(C=C, l1_ratio=l1_ratio, random_state=17)
        try:
            if soft:
                model.fit_votes(X[tr], k[tr], n[tr])
            else:
                model.fit_hard(X[tr], (k[tr] > n[tr] / 2).astype(int))
            p = model.predict_proba(X[va])
            losses.append(float(np.sum(k[va] * (1-p)**2 + (n[va]-k[va])*p**2) / np.sum(n[va])))
        except ValueError:
            return float("inf")
    return float(np.mean(losses))


def nested_lopo_elastic_net(X: np.ndarray, k: np.ndarray, n: np.ndarray, patient_ids: np.ndarray, *, soft: bool = True, Cs: tuple[float, ...] = (0.05, 0.2, 1.0, 5.0), l1_ratios: tuple[float, ...] = (0.0, 0.5, 1.0)) -> list[FoldPrediction]:
    X = np.asarray(X, dtype=float)
    k = np.asarray(k, dtype=int)
    n = np.asarray(n, dtype=int)
    patient_ids = np.asarray(patient_ids).astype(str)
    folds: list[FoldPrediction] = []
    for patient in np.unique(patient_ids):
        te = np.flatnonzero(patient_ids == patient)
        tr = np.flatnonzero(patient_ids != patient)
        assert_patient_exclusive(patient_ids[tr], patient_ids[te])
        best: tuple[float, float, float] | None = None
        for C in Cs:
            for l1 in l1_ratios:
                loss = _candidate_loss(X[tr], k[tr], n[tr], patient_ids[tr], C, l1, soft)
                candidate = (loss, C, l1)
                if best is None or candidate < best:
                    best = candidate
        if best is None or not np.isfinite(best[0]):
            raise ValueError(f"non-estimable model fold for patient {patient}")
        _, C, l1 = best
        model = ExpandedBinomialElasticNet(C=C, l1_ratio=l1, random_state=29)
        if soft:
            model.fit_votes(X[tr], k[tr], n[tr])
        else:
            model.fit_hard(X[tr], (k[tr] > n[tr] / 2).astype(int))
        folds.append(FoldPrediction(patient, te, model.predict_proba(X[te]), C, l1))
    return folds
