from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.model_selection import GroupKFold

from neuroconsensus.calibration.core import ProbabilityCalibrator
from neuroconsensus.evaluation.metrics import expert_brier
from neuroconsensus.evaluation.patient_cv import _candidate_loss
from neuroconsensus.models.elastic_net import ExpandedBinomialElasticNet


@dataclass(frozen=True)
class CalibratedFold:
    held_out_patient: str
    indices: np.ndarray
    raw_probability: np.ndarray
    calibrated_probability: np.ndarray
    calibration_method: str
    C: float
    l1_ratio: float


def _expanded_calibration_arrays(
    prob: np.ndarray, k: np.ndarray, n: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    probs: list[float] = []
    labels: list[int] = []
    for p, ki, ni in zip(prob, k.astype(int), n.astype(int), strict=True):
        probs.extend([float(p)] * int(ni))
        labels.extend([1] * int(ki) + [0] * int(ni - ki))
    return np.asarray(probs), np.asarray(labels)


def _select_elastic_hyperparameters(
    X: np.ndarray,
    k: np.ndarray,
    n: np.ndarray,
    groups: np.ndarray,
    *,
    soft: bool,
    Cs: tuple[float, ...],
    l1_ratios: tuple[float, ...],
) -> tuple[float, float]:
    best: tuple[float, float, float] | None = None
    for C in Cs:
        for l1_ratio in l1_ratios:
            loss = _candidate_loss(X, k, n, groups, C, l1_ratio, soft)
            candidate = (loss, C, l1_ratio)
            if best is None or candidate < best:
                best = candidate
    if best is None or not np.isfinite(best[0]):
        raise ValueError("non-estimable elastic-net hyperparameter search")
    return best[1], best[2]


def leakage_safe_lopo_calibrated(
    X: np.ndarray,
    k: np.ndarray,
    n: np.ndarray,
    patient_ids: np.ndarray,
    *,
    soft: bool,
    Cs: tuple[float, ...] = (0.05, 0.2, 1.0, 5.0),
    l1_ratios: tuple[float, ...] = (0.0, 0.5, 1.0),
    calibration_methods: tuple[str, ...] = ("none", "sigmoid", "isotonic"),
) -> list[CalibratedFold]:
    """Nested LOPO evaluation with fold-local tuning and calibration.

    Every transformation in this function uses only outer-training patients. The held-out
    patient's features and labels are touched only by the final prediction/evaluation step.
    """
    X = np.asarray(X, dtype=float)
    k = np.asarray(k, dtype=int)
    n = np.asarray(n, dtype=int)
    groups = np.asarray(patient_ids).astype(str)
    out: list[CalibratedFold] = []
    for held in np.unique(groups):
        train = np.flatnonzero(groups != held)
        test = np.flatnonzero(groups == held)
        inner_groups = groups[train]
        if np.unique(inner_groups).size < 2:
            raise ValueError("insufficient training patients for calibration")

        C, l1_ratio = _select_elastic_hyperparameters(
            X[train], k[train], n[train], inner_groups, soft=soft, Cs=Cs, l1_ratios=l1_ratios
        )

        inner = GroupKFold(n_splits=min(4, np.unique(inner_groups).size))
        oof = np.full(train.size, np.nan)
        for inner_train_local, inner_val_local in inner.split(X[train], groups=inner_groups):
            tr = train[inner_train_local]
            va = train[inner_val_local]
            if set(groups[tr]) & set(groups[va]):
                raise AssertionError("inner patient leakage")
            model = ExpandedBinomialElasticNet(C=C, l1_ratio=l1_ratio, random_state=31)
            if soft:
                model.fit_votes(X[tr], k[tr], n[tr])
            else:
                model.fit_hard(X[tr], (k[tr] > n[tr] / 2).astype(int))
            oof[inner_val_local] = model.predict_proba(X[va])
        if not np.isfinite(oof).all():
            raise ValueError("non-estimable inner calibration predictions")

        best_method = "none"
        best_loss = float("inf")
        fitted: dict[str, ProbabilityCalibrator] = {}
        expanded_prob, expanded_y = _expanded_calibration_arrays(oof, k[train], n[train])
        for method in calibration_methods:
            if method == "isotonic" and expanded_prob.size < 50:
                continue
            calibrator = ProbabilityCalibrator(method).fit(expanded_prob, expanded_y)
            calibrated_oof = calibrator.transform(oof)
            loss = expert_brier(calibrated_oof, k[train], n[train])
            fitted[method] = calibrator
            if (loss, method) < (best_loss, best_method):
                best_loss, best_method = loss, method

        final_model = ExpandedBinomialElasticNet(C=C, l1_ratio=l1_ratio, random_state=37)
        if soft:
            final_model.fit_votes(X[train], k[train], n[train])
        else:
            final_model.fit_hard(X[train], (k[train] > n[train] / 2).astype(int))
        raw = final_model.predict_proba(X[test])
        calibrated = fitted[best_method].transform(raw)
        out.append(
            CalibratedFold(
                held_out_patient=held,
                indices=test,
                raw_probability=raw,
                calibrated_probability=calibrated,
                calibration_method=best_method,
                C=C,
                l1_ratio=l1_ratio,
            )
        )
    return out
