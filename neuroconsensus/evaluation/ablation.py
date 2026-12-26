from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Iterable

import numpy as np
import pandas as pd

from neuroconsensus.evaluation.metrics import patient_macro_expert_brier
from neuroconsensus.pipeline.modeling import TrainedStudyModel, train_study_model


@dataclass(frozen=True)
class PairedComparison:
    metric: str
    estimate: float
    ci_low: float
    ci_high: float
    n_patients: int
    positive_favors: str


def paired_patient_brier_delta(
    frame: pd.DataFrame,
    a_probability: np.ndarray,
    b_probability: np.ndarray,
    *,
    target: str,
    n_boot: int = 2000,
    seed: int = 2026,
    positive_favors: str = "B",
) -> PairedComparison:
    """Patient-cluster paired bootstrap of Brier(A)-Brier(B).

    Each bootstrap draw resamples whole patients and retains every seizure/contact/expert
    decision for the selected patient. This never treats electrodes as independent patients.
    """
    patients = frame["patient_id"].astype(str).to_numpy()
    k = frame[f"{target}_votes"].to_numpy(int)
    n = frame[f"n_{target}_annotators"].to_numpy(int)
    a = np.asarray(a_probability, dtype=float)
    b = np.asarray(b_probability, dtype=float)
    unique = np.unique(patients)
    if unique.size < 2:
        return PairedComparison("patient_macro_expert_brier_delta", float("nan"), float("nan"), float("nan"), int(unique.size), positive_favors)

    def patient_brier(pid: str, p: np.ndarray) -> float:
        idx = patients == pid
        return patient_macro_expert_brier(patients[idx], p[idx], k[idx], n[idx])

    deltas = np.asarray([patient_brier(pid, a) - patient_brier(pid, b) for pid in unique], dtype=float)
    estimate = float(np.mean(deltas))
    rng = np.random.default_rng(seed)
    boots = np.empty(n_boot, dtype=float)
    for i in range(n_boot):
        draw = rng.integers(0, unique.size, size=unique.size)
        boots[i] = float(np.mean(deltas[draw]))
    low, high = np.quantile(boots, [0.025, 0.975])
    return PairedComparison(
        metric="patient_macro_expert_brier_delta",
        estimate=estimate,
        ci_low=float(low),
        ci_high=float(high),
        n_patients=int(unique.size),
        positive_favors=positive_favors,
    )


def _probability_digest(values: np.ndarray) -> str:
    raw = "\n".join(f"{float(x):.12g}" for x in np.asarray(values, dtype=float)).encode()
    return hashlib.sha256(raw).hexdigest()


def _reliability_rows(probability: np.ndarray, k: np.ndarray, n: np.ndarray, *, bins: int = 10) -> list[dict]:
    p = np.asarray(probability, dtype=float)
    k = np.asarray(k, dtype=int)
    n = np.asarray(n, dtype=int)
    edges = np.linspace(0.0, 1.0, bins + 1)
    rows: list[dict] = []
    for i in range(bins):
        lo, hi = float(edges[i]), float(edges[i + 1])
        mask = (p >= lo) & (p <= hi if i == bins - 1 else p < hi)
        if not np.any(mask):
            rows.append({"bin": i + 1, "lower": lo, "upper": hi, "rows": 0, "mean_probability": None, "observed_expert_rate": None, "expert_decisions": 0})
            continue
        decisions = int(n[mask].sum())
        rows.append({
            "bin": i + 1,
            "lower": lo,
            "upper": hi,
            "rows": int(mask.sum()),
            "mean_probability": float(np.mean(p[mask])),
            "observed_expert_rate": float(k[mask].sum() / decisions) if decisions else None,
            "expert_decisions": decisions,
        })
    return rows


def primary_hard_vs_soft_with_predictions(
    frame: pd.DataFrame,
    *,
    target: str = "onset",
    n_boot: int = 2000,
) -> tuple[dict, pd.DataFrame]:
    """Run the frozen comparison once and return the complete patient-exclusive OOF artifact."""
    hard = train_study_model(frame, target=target, label_mode="majority", algorithm="elastic_net")
    soft = train_study_model(frame, target=target, label_mode="soft", algorithm="elastic_net")
    paired = paired_patient_brier_delta(
        frame,
        hard.outer_probability,
        soft.outer_probability,
        target=target,
        n_boot=n_boot,
        positive_favors="soft multi-rater elastic net",
    )
    hard_brier = float(hard.metrics["patient_macro_expert_brier"])
    soft_brier = float(soft.metrics["patient_macro_expert_brier"])
    relative_reduction = (hard_brier - soft_brier) / hard_brier if hard_brier > 0 else float("nan")
    k = frame[f"{target}_votes"].to_numpy(int)
    n = frame[f"n_{target}_annotators"].to_numpy(int)
    result = {
        "target": target,
        "hard": hard.metrics,
        "soft": soft.metrics,
        "paired_brier_delta": paired.__dict__,
        "relative_brier_reduction": float(relative_reduction),
        "hard_outer_prediction_sha256": _probability_digest(hard.outer_probability),
        "soft_outer_prediction_sha256": _probability_digest(soft.outer_probability),
        "patient_fold_ids": sorted(frame["patient_id"].astype(str).unique().tolist()),
        "calibration": {
            "hard_reliability_10_equal_width": _reliability_rows(hard.outer_probability, k, n, bins=10),
            "soft_reliability_10_equal_width": _reliability_rows(soft.outer_probability, k, n, bins=10),
            "hard_outer_fold_methods": dict(zip(sorted(np.unique(hard.patient_ids.astype(str))), hard.calibration_methods, strict=True)),
            "soft_outer_fold_methods": dict(zip(sorted(np.unique(soft.patient_ids.astype(str))), soft.calibration_methods, strict=True)),
            "provenance": "each held-out patient uses a calibrator selected/fitted only within that outer training fold",
        },
        "confirmatory_success": bool(
            np.isfinite(paired.ci_low)
            and paired.ci_low > 0
            and np.isfinite(relative_reduction)
            and relative_reduction >= 0.05
        ),
        "interpretation": "confirmatory_success applies only after all real-data integrity gates pass",
    }
    identity_cols = [
        c for c in (
            "patient_id", "seizure_id", "seizure_type", "electrode_id", "anode_contact", "cathode_contact",
            f"{target}_votes", f"n_{target}_annotators", f"{target}_majority", f"{target}_soft",
            "observed_onset_ambiguity", "source_recording",
        ) if c in frame.columns
    ]
    predictions = frame[identity_cols].copy()
    predictions["hard_outer_raw_probability"] = hard.outer_raw_probability
    predictions["hard_outer_calibrated_probability"] = hard.outer_probability
    predictions["soft_outer_raw_probability"] = soft.outer_raw_probability
    predictions["soft_outer_calibrated_probability"] = soft.outer_probability
    hard_methods = dict(zip(sorted(np.unique(hard.patient_ids.astype(str))), hard.calibration_methods, strict=True))
    soft_methods = dict(zip(sorted(np.unique(soft.patient_ids.astype(str))), soft.calibration_methods, strict=True))
    predictions["outer_fold_id"] = predictions["patient_id"].astype(str)
    predictions["hard_calibration_method"] = predictions["patient_id"].astype(str).map(hard_methods)
    predictions["soft_calibration_method"] = predictions["patient_id"].astype(str).map(soft_methods)
    return result, predictions


def primary_hard_vs_soft_comparison(
    frame: pd.DataFrame,
    *,
    target: str = "onset",
    n_boot: int = 2000,
) -> dict:
    result, _ = primary_hard_vs_soft_with_predictions(frame, target=target, n_boot=n_boot)
    return result


def run_model_ablation_matrix(
    frame: pd.DataFrame,
    *,
    target: str = "onset",
    feature_modes: Iterable[str] = ("signal", "signal_geometry", "signal_connectivity", "signal_geometry_connectivity"),
) -> pd.DataFrame:
    """Run the prespecified model/feature comparisons that are estimable on a feature table.

    Non-estimable combinations are retained as rows with an explicit error instead of being
    silently dropped. Boosted-tree and spread results remain exploratory under the inherited
    frozen protocol.
    """
    rows: list[dict] = []
    for algorithm in ("elastic_net", "boosted_tree"):
        for label_mode in ("majority", "soft"):
            for feature_mode in feature_modes:
                try:
                    model = train_study_model(
                        frame,
                        target=target,
                        label_mode=label_mode,
                        algorithm=algorithm,
                        feature_mode=feature_mode,
                    )
                    rows.append({
                        "target": target,
                        "algorithm": algorithm,
                        "label_mode": label_mode,
                        "feature_mode": feature_mode,
                        "status": "estimable",
                        "patient_macro_expert_brier": model.metrics.get("patient_macro_expert_brier"),
                        "auprc": model.metrics.get("auprc"),
                        "auroc": model.metrics.get("auroc"),
                        "ndcg_at_5": model.metrics.get("ndcg_at_5"),
                        "calibration_slope": model.metrics.get("calibration_slope"),
                        "calibration_intercept": model.metrics.get("calibration_intercept"),
                        "ece_10_equal_width": model.metrics.get("ece_10_equal_width"),
                        "raw_patient_macro_expert_brier": model.metrics.get("raw_patient_macro_expert_brier"),
                        "error": None,
                    })
                except (ValueError, RuntimeError) as exc:
                    rows.append({
                        "target": target,
                        "algorithm": algorithm,
                        "label_mode": label_mode,
                        "feature_mode": feature_mode,
                        "status": "non_estimable",
                        "error": str(exc),
                    })
    return pd.DataFrame(rows)
