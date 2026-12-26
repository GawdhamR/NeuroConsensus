from __future__ import annotations

import hashlib
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from neuroconsensus.data_sources.overlap import OverlapStatus
from neuroconsensus.data_sources.compatibility import require_model_profile_compatibility
from neuroconsensus.evaluation.metrics import expert_brier, expected_calibration_error, patient_macro_expert_brier
from neuroconsensus.evaluation.study_metrics import calibration_slope_intercept, expand_votes
from neuroconsensus.pipeline.modeling import CORE_FEATURES, predict_with_model, train_study_model


class ExternalValidationGuardError(ValueError):
    pass


@dataclass(frozen=True)
class ExternalValidationResult:
    source_dataset: str
    target_dataset: str
    target_definition: str
    n_source_patients: int
    n_target_patients: int
    overlap_status: str
    frozen_feature_schema_hash: str
    frozen_prediction_sha256: str
    metrics: dict[str, float]
    predictions: pd.DataFrame
    ood_summary: dict[str, float]
    calibration_shift: dict[str, float | str]
    model_profile: str


def _prediction_hash(values: np.ndarray) -> str:
    return hashlib.sha256("\n".join(f"{float(x):.12g}" for x in values).encode()).hexdigest()


def _patient_macro_binary_brier(patient_ids: np.ndarray, probability: np.ndarray, label: np.ndarray) -> float:
    patients = np.asarray(patient_ids).astype(str)
    p = np.asarray(probability, dtype=float)
    y = np.asarray(label, dtype=float)
    values = [float(np.mean((p[patients == patient] - y[patients == patient]) ** 2)) for patient in np.unique(patients)]
    return float(np.mean(values))


def _target_metrics(target_frame: pd.DataFrame, probability: np.ndarray, label_target: str) -> tuple[dict[str, float], list[str]]:
    vote_col = f"{label_target}_votes"
    n_col = f"n_{label_target}_annotators"
    patient_ids = target_frame["patient_id"].astype(str).to_numpy()
    if vote_col in target_frame and n_col in target_frame:
        k = target_frame[vote_col].to_numpy(int)
        n = target_frame[n_col].to_numpy(int)
        if np.any(n <= 0):
            raise ExternalValidationGuardError("external multi-rater labels contain zero observed annotators")
        return {
            "expert_brier": float(expert_brier(probability, k, n)),
            "patient_macro_expert_brier": float(patient_macro_expert_brier(patient_ids, probability, k, n)),
        }, [vote_col, n_col]

    consensus_candidates = [f"{label_target}_majority", f"{label_target}_consensus", "clinical_soz_label"]
    label_col = next((c for c in consensus_candidates if c in target_frame), None)
    if label_col is None:
        raise ExternalValidationGuardError(
            "target cohort has neither observed multi-rater vote counts nor a supported clinical-consensus label; "
            "the intended metric is NOT_ESTIMABLE rather than inferred from signal magnitude"
        )
    y = target_frame[label_col].astype(int).to_numpy()
    metrics: dict[str, float] = {
        "brier_consensus": float(np.mean((probability - y) ** 2)),
        "patient_macro_brier_consensus": _patient_macro_binary_brier(patient_ids, probability, y),
    }
    if np.unique(y).size > 1:
        metrics["auprc_consensus"] = float(average_precision_score(y, probability))
        metrics["auroc_consensus"] = float(roc_auc_score(y, probability))
    else:
        metrics["auprc_consensus"] = float("nan")
        metrics["auroc_consensus"] = float("nan")
    return metrics, [label_col]


def _prepare_interictal_soz_frame(frame: pd.DataFrame, *, require_label: bool) -> pd.DataFrame:
    """Map interictal SOZ features into the existing leakage-safe training engine without inventing UEO windows."""
    work = frame.copy()
    if "patient_id" not in work:
        raise ExternalValidationGuardError("MODEL_SCHEMA_MISMATCH: interictal frame lacks patient_id")
    if "seizure_id" not in work:
        if "recording_id" in work:
            work["seizure_id"] = work["recording_id"].astype(str)
        else:
            work["seizure_id"] = "interictal-recording"
    if "electrode_id" not in work:
        if "channel_name" in work:
            work["electrode_id"] = work["channel_name"].astype(str)
        else:
            raise ExternalValidationGuardError("MODEL_SCHEMA_MISMATCH: interictal frame lacks electrode_id/channel_name")

    candidate_sets = [
        {suffix: f"interictal_{suffix}" for suffix in CORE_FEATURES},
        {suffix: suffix for suffix in CORE_FEATURES},
    ]
    mapping = next((candidate for candidate in candidate_sets if all(col in work for col in candidate.values())), None)
    if mapping is None:
        expected = [[candidate[suffix] for suffix in CORE_FEATURES] for candidate in candidate_sets]
        raise ExternalValidationGuardError(
            f"MODEL_SCHEMA_MISMATCH: interictal core feature schema unavailable; expected one of {expected}"
        )
    for suffix, source_col in mapping.items():
        work[f"onset_{suffix}"] = work[source_col]

    if require_label:
        label_col = next((c for c in ("clinical_soz_label", "soz_label", "onset_majority", "onset_consensus") if c in work), None)
        if label_col is None:
            raise ExternalValidationGuardError(
                "target/source interictal training frame lacks a verified clinical SOZ label; NOT_ESTIMABLE"
            )
        work["onset_votes"] = work[label_col].astype(int)
        work["n_onset_annotators"] = 1
    work["observed_onset_ambiguity"] = np.nan
    return work


def validate_external_transfer(
    source: pd.DataFrame,
    target_frame: pd.DataFrame,
    *,
    source_dataset: str,
    target_dataset: str,
    overlap_status: OverlapStatus,
    target_definition: str,
    label_target: str = "onset",
    label_mode: str = "soft",
    model_profile: str = "NC-ONSET-CROSSCOHORT-CORE",
) -> ExternalValidationResult:
    """Train on the source cohort only and evaluate a frozen model on a target cohort.

    Statistical normalization, model fitting, calibration, OOD reference fitting and uncertainty
    thresholds are all inherited from the source training object. The target cohort is never fitted
    independently in this function.
    """
    require_model_profile_compatibility(source_dataset, model_profile)
    require_model_profile_compatibility(target_dataset, model_profile)
    if source_dataset == target_dataset:
        raise ExternalValidationGuardError("source and target datasets must differ")
    if overlap_status in {OverlapStatus.KNOWN_OVERLAP, OverlapStatus.POSSIBLE_OVERLAP, OverlapStatus.UNRESOLVED}:
        raise ExternalValidationGuardError(
            f"independent external validation blocked by overlap status {overlap_status.value}"
        )
    source_patients = set(source["patient_id"].astype(str))
    target_patients = set(target_frame["patient_id"].astype(str))
    # IDs are dataset-scoped, but a global-ID collision is a conservative hard guard until an
    # explicit identity registry has resolved it.
    if source_patients & target_patients:
        raise ExternalValidationGuardError(
            f"cross-dataset patient identifiers overlap: {sorted(source_patients & target_patients)[:10]}"
        )

    if model_profile == "NC-INTERICTAL-SOZ":
        source_model_frame = _prepare_interictal_soz_frame(source, require_label=True)
        target_model_frame = _prepare_interictal_soz_frame(target_frame, require_label=False)
        model = train_study_model(
            source_model_frame, target="onset", label_mode="majority", algorithm="elastic_net",
            preprocessing_version="interictal-soz-core-v1",
        )
    else:
        source_model_frame = source
        target_model_frame = target_frame
        model = train_study_model(source_model_frame, target=label_target, label_mode=label_mode, algorithm="elastic_net")
    missing = [c for c in model.feature_columns if c not in target_model_frame]
    if missing:
        raise ExternalValidationGuardError(f"MODEL_SCHEMA_MISMATCH: missing target features {missing}")
    X_target = target_model_frame[model.feature_columns].to_numpy(float)
    if not np.isfinite(X_target).all():
        raise ExternalValidationGuardError("MODEL_SCHEMA_MISMATCH: target feature matrix contains non-finite values")
    probability = predict_with_model(model, target_model_frame)
    metrics, label_columns = _target_metrics(target_frame, probability, label_target)
    if f"{label_target}_votes" in target_frame and f"n_{label_target}_annotators" in target_frame:
        cal_p, cal_y = expand_votes(
            probability,
            target_frame[f"{label_target}_votes"].to_numpy(int),
            target_frame[f"n_{label_target}_annotators"].to_numpy(int),
        )
    else:
        cal_p = probability
        cal_y = target_frame[label_columns[0]].astype(int).to_numpy()
    slope, intercept = calibration_slope_intercept(cal_p, cal_y)
    target_ece = expected_calibration_error(cal_p, cal_y, 10)
    source_metrics = getattr(model, "metrics", {})
    source_slope = float(source_metrics.get("calibration_slope", float("nan")))
    source_intercept = float(source_metrics.get("calibration_intercept", float("nan")))
    source_ece = float(source_metrics.get("ece_10_equal_width", source_metrics.get("ece_10", float("nan"))))
    calibration_shift = {
        "source_calibration_slope": source_slope,
        "target_calibration_slope": slope,
        "slope_shift": float(slope - source_slope) if np.isfinite(slope) and np.isfinite(source_slope) else float("nan"),
        "source_calibration_intercept": source_intercept,
        "target_calibration_intercept": intercept,
        "intercept_shift": float(intercept - source_intercept) if np.isfinite(intercept) and np.isfinite(source_intercept) else float("nan"),
        "source_ece": source_ece,
        "target_ece": target_ece,
        "ece_shift": float(target_ece - source_ece) if np.isfinite(source_ece) else float("nan"),
        "mode": "FROZEN_SOURCE_MODEL_NO_TARGET_RECALIBRATION",
    }
    ood_score = model.ood_detector.score(X_target)
    ood_flag = model.ood_detector.is_ood(X_target)
    predictions = target_frame[["patient_id", "seizure_id", "electrode_id", *label_columns]].copy()
    predictions["frozen_source_probability"] = probability
    predictions["ood_score"] = ood_score
    predictions["ood"] = ood_flag
    ood_summary = {
        "reference_threshold": float(model.ood_detector.threshold_),
        "target_mean": float(np.mean(ood_score)),
        "target_median": float(np.median(ood_score)),
        "target_ood_fraction": float(np.mean(ood_flag)),
    }
    return ExternalValidationResult(
        source_dataset=source_dataset,
        target_dataset=target_dataset,
        target_definition=target_definition,
        n_source_patients=len(source_patients),
        n_target_patients=len(target_patients),
        overlap_status=overlap_status.value,
        frozen_feature_schema_hash=model.feature_schema_hash,
        frozen_prediction_sha256=_prediction_hash(probability),
        metrics=metrics,
        predictions=predictions,
        ood_summary=ood_summary,
        calibration_shift=calibration_shift,
        model_profile=model_profile,
    )
