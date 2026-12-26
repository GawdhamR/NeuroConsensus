from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

from neuroconsensus.calibration.core import ProbabilityCalibrator
from neuroconsensus.evaluation.calibrated_cv import (
    _expanded_calibration_arrays,
    _select_elastic_hyperparameters,
    leakage_safe_lopo_calibrated,
)
from neuroconsensus.evaluation.metrics import expert_brier, patient_macro_expert_brier, ndcg_at_k
from neuroconsensus.evaluation.study_metrics import comprehensive_oof_metrics, patient_cluster_bootstrap
from neuroconsensus.models.boosted import SoftTargetBoostedTree
from neuroconsensus.models.elastic_net import ExpandedBinomialElasticNet
from neuroconsensus.labels.core import binary_entropy
from neuroconsensus.uncertainty.core import OODDetector
from neuroconsensus.uncertainty.abstention import AbstentionCode

CORE_FEATURES = [
    "line_length_z", "rms_z", "variance_z", "delta_power_z", "theta_power_z",
    "alpha_power_z", "beta_power_z", "low_gamma_power_z", "spectral_entropy_z",
]
BOOSTED_PARAMS = ((2, 0.05, 75), (3, 0.05, 100), (3, 0.1, 75))


@dataclass
class TrainedStudyModel:
    target: str
    label_mode: str
    algorithm: str
    feature_columns: list[str]
    feature_schema_hash: str
    preprocessing_version: str
    estimator: object
    calibrator: ProbabilityCalibrator
    outer_probability: np.ndarray
    outer_raw_probability: np.ndarray
    patient_ids: np.ndarray
    positive_votes: np.ndarray
    n_annotators: np.ndarray
    calibration_methods: list[str]
    metrics: dict[str, float]
    bootstrap_estimators: list[object]
    bootstrap_samples: list[list[str]]
    bootstrap_failures: int
    ood_detector: OODDetector
    epistemic_threshold: float
    signal_quality_threshold: float
    feature_mode: str = "signal"


def feature_columns(
    frame: pd.DataFrame, target: Literal["onset", "spread"], *,
    exclude_suffixes: tuple[str, ...] = (),
    feature_mode: str = "signal",
) -> list[str]:
    allowed_modes = {"signal", "signal_geometry", "signal_connectivity", "signal_geometry_connectivity"}
    if feature_mode not in allowed_modes:
        raise ValueError(f"unsupported feature mode: {feature_mode}")
    cols = [f"{target}_{name}" for name in CORE_FEATURES if name not in exclude_suffixes]
    hg = f"{target}_high_gamma_power_z"
    if hg in frame and np.isfinite(frame[hg].to_numpy(float)).all():
        cols.append(hg)
    if "geometry" in feature_mode:
        geometry = ["geometry_distance_to_centroid_mm", "geometry_nearest_neighbor_mm", "geometry_adjacency_degree"]
        unavailable = [c for c in geometry if c not in frame or not np.isfinite(frame[c].to_numpy(float)).all()]
        if unavailable:
            raise ValueError(f"geometry requested but unavailable: {unavailable}")
        cols.extend(geometry)
    if "connectivity" in feature_mode:
        network = [f"{target}_aec_node_strength_change", f"{target}_plv_node_strength_change"]
        unavailable = [c for c in network if c not in frame or not np.isfinite(frame[c].to_numpy(float)).all()]
        if unavailable:
            raise ValueError(f"connectivity requested but unavailable: {unavailable}")
        cols.extend(network)
    missing = [c for c in cols if c not in frame]
    if missing:
        raise ValueError(f"feature table missing columns: {missing}")
    return cols


def _schema_hash(cols: list[str]) -> str:
    return hashlib.sha256("\n".join(cols).encode()).hexdigest()


def _fit_boosted(
    X: np.ndarray, k: np.ndarray, n: np.ndarray, *, soft: bool, params: tuple[int, float, int], seed: int
) -> SoftTargetBoostedTree:
    depth, lr, iters = params
    model = SoftTargetBoostedTree(
        max_depth=depth, learning_rate=lr, max_iter=iters, random_state=seed
    )
    if soft:
        model.fit_votes(X, k, n)
    else:
        model.fit_hard(X, (k > n / 2).astype(int))
    return model


def _select_boosted_params(
    X: np.ndarray, k: np.ndarray, n: np.ndarray, groups: np.ndarray, *, soft: bool
) -> tuple[int, float, int]:
    if np.unique(groups).size < 2:
        raise ValueError("insufficient training patients for boosted-tree tuning")
    cv = GroupKFold(n_splits=min(3, np.unique(groups).size))
    best: tuple[float, int, float, int] | None = None
    for depth, lr, iters in BOOSTED_PARAMS:
        losses: list[float] = []
        for tr, va in cv.split(X, groups=groups):
            if set(groups[tr]) & set(groups[va]):
                raise AssertionError("inner patient leakage")
            try:
                model = _fit_boosted(
                    X[tr], k[tr], n[tr], soft=soft, params=(depth, lr, iters), seed=13
                )
            except ValueError:
                losses = [float("inf")]
                break
            losses.append(expert_brier(model.predict_proba(X[va]), k[va], n[va]))
        candidate = (float(np.mean(losses)), depth, lr, iters)
        if best is None or candidate < best:
            best = candidate
    if best is None or not np.isfinite(best[0]):
        raise ValueError("non-estimable boosted-tree hyperparameter search")
    return best[1], best[2], best[3]


def _boosted_lopo_calibrated(
    X: np.ndarray, k: np.ndarray, n: np.ndarray, groups: np.ndarray, *, soft: bool
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    raw_all = np.full(len(groups), np.nan)
    calibrated_all = np.full(len(groups), np.nan)
    methods: list[str] = []
    for held in np.unique(groups):
        train = np.flatnonzero(groups != held)
        test = np.flatnonzero(groups == held)
        train_groups = groups[train]
        params = _select_boosted_params(X[train], k[train], n[train], train_groups, soft=soft)

        inner = GroupKFold(n_splits=min(4, np.unique(train_groups).size))
        inner_oof = np.full(train.size, np.nan)
        for tr_local, va_local in inner.split(X[train], groups=train_groups):
            tr = train[tr_local]
            va = train[va_local]
            model = _fit_boosted(X[tr], k[tr], n[tr], soft=soft, params=params, seed=23)
            inner_oof[va_local] = model.predict_proba(X[va])
        if not np.isfinite(inner_oof).all():
            raise ValueError(f"non-estimable boosted-tree calibration fold for {held}")

        expanded_prob, expanded_y = _expanded_calibration_arrays(inner_oof, k[train], n[train])
        choices: list[tuple[float, str, ProbabilityCalibrator]] = []
        for method in ("none", "sigmoid", "isotonic"):
            if method == "isotonic" and expanded_prob.size < 50:
                continue
            cal = ProbabilityCalibrator(method).fit(expanded_prob, expanded_y)
            choices.append((expert_brier(cal.transform(inner_oof), k[train], n[train]), method, cal))
        _, method, calibrator = min(choices, key=lambda x: (x[0], x[1]))

        final = _fit_boosted(X[train], k[train], n[train], soft=soft, params=params, seed=29)
        raw = final.predict_proba(X[test])
        raw_all[test] = raw
        calibrated_all[test] = calibrator.transform(raw)
        methods.append(method)
    return raw_all, calibrated_all, methods


def _fit_final_calibrator(raw_oof: np.ndarray, k: np.ndarray, n: np.ndarray) -> ProbabilityCalibrator:
    expanded_prob, expanded_y = _expanded_calibration_arrays(raw_oof, k, n)
    choices: list[tuple[float, str, ProbabilityCalibrator]] = []
    for method in ("none", "sigmoid", "isotonic"):
        if method == "isotonic" and expanded_prob.size < 50:
            continue
        cal = ProbabilityCalibrator(method).fit(expanded_prob, expanded_y)
        choices.append((expert_brier(cal.transform(raw_oof), k, n), method, cal))
    return min(choices, key=lambda x: (x[0], x[1]))[2]


def _fit_patient_bootstrap_members(
    X: np.ndarray,
    k: np.ndarray,
    n: np.ndarray,
    groups: np.ndarray,
    *,
    soft: bool,
    algorithm: str,
    elastic_params: tuple[float, float] | None,
    boosted_params: tuple[int, float, int] | None,
    n_members: int = 30,
    seed: int = 101,
) -> tuple[list[object], list[list[str]], int]:
    rng = np.random.default_rng(seed)
    unique = np.unique(groups.astype(str))
    members: list[object] = []
    samples: list[list[str]] = []
    failures = 0
    for member_idx in range(n_members):
        draw = rng.choice(unique, size=unique.size, replace=True)
        idx = np.concatenate([np.flatnonzero(groups.astype(str) == pid) for pid in draw])
        try:
            if algorithm == "elastic_net":
                assert elastic_params is not None
                C, l1_ratio = elastic_params
                estimator = ExpandedBinomialElasticNet(C=C, l1_ratio=l1_ratio, random_state=seed + member_idx)
                if soft:
                    estimator.fit_votes(X[idx], k[idx], n[idx])
                else:
                    estimator.fit_hard(X[idx], (k[idx] > n[idx] / 2).astype(int))
            else:
                assert boosted_params is not None
                estimator = _fit_boosted(
                    X[idx], k[idx], n[idx], soft=soft, params=boosted_params, seed=seed + member_idx
                )
            members.append(estimator)
            samples.append(draw.tolist())
        except ValueError:
            failures += 1
    if len(members) < 2:
        raise ValueError("fewer than two usable patient-bootstrap ensemble members")
    return members, samples, failures


def prediction_diagnostics(model: TrainedStudyModel, frame: pd.DataFrame) -> pd.DataFrame:
    """Return calibrated prediction plus separated uncertainty and structured abstention reasons."""
    missing = [c for c in model.feature_columns if c not in frame]
    if missing:
        raise ValueError(f"feature schema mismatch, missing: {missing}")
    X = frame[model.feature_columns].to_numpy(float)
    if not np.isfinite(X).all():
        raise ValueError("feature matrix contains non-finite values")
    raw = model.estimator.predict_proba(X)
    probability = model.calibrator.transform(raw)
    member_probability = np.vstack(
        [model.calibrator.transform(member.predict_proba(X)) for member in model.bootstrap_estimators]
    )
    epistemic = np.std(member_probability, axis=0, ddof=1)
    ood_score = model.ood_detector.score(X)
    ood = ood_score > model.ood_detector.threshold_
    quality_col = f"signal_quality_{model.target}"
    quality = (
        frame[quality_col].to_numpy(float)
        if quality_col in frame
        else np.ones(len(frame), dtype=float)
    )
    instability = (
        frame["methodological_instability"].to_numpy(float)
        if "methodological_instability" in frame
        else np.full(len(frame), np.nan)
    )
    instability_threshold = (
        float(np.nanquantile(instability, 0.95)) if np.isfinite(instability).any() else float("inf")
    )
    high_gamma_required = any(c.endswith("high_gamma_power_z") for c in model.feature_columns)
    sfreq = frame["sfreq"].to_numpy(float) if "sfreq" in frame else np.full(len(frame), np.nan)
    rows: list[dict] = []
    for i, p in enumerate(probability):
        reasons: list[str] = []
        if epistemic[i] > model.epistemic_threshold:
            reasons.append(AbstentionCode.HIGH_EPISTEMIC_UNCERTAINTY.value)
        if bool(ood[i]):
            reasons.append(AbstentionCode.OUT_OF_DISTRIBUTION.value)
        if not np.isfinite(quality[i]) or quality[i] < model.signal_quality_threshold:
            reasons.append(AbstentionCode.POOR_SIGNAL_QUALITY.value)
        if np.isfinite(instability[i]) and instability[i] > instability_threshold:
            reasons.append(AbstentionCode.UNSTABLE_PREPROCESSING.value)
        if high_gamma_required and (not np.isfinite(sfreq[i]) or sfreq[i] < 256.0):
            reasons.append(AbstentionCode.UNSUPPORTED_SAMPLING_FREQUENCY.value)
        metadata_ok = all(
            c in frame and pd.notna(frame.iloc[i][c]) for c in ("patient_id", "seizure_id", "electrode_id")
        )
        if not metadata_ok:
            reasons.append(AbstentionCode.MISSING_REQUIRED_METADATA.value)
        rows.append(
            {
                "probability": float(p),
                "predicted_clinical_ambiguity": float(binary_entropy(float(p))),
                "epistemic_uncertainty": float(epistemic[i]),
                "ood_score": float(ood_score[i]),
                "ood": bool(ood[i]),
                "signal_quality": float(quality[i]) if np.isfinite(quality[i]) else None,
                "methodological_instability": float(instability[i]) if np.isfinite(instability[i]) else None,
                "abstained": bool(reasons),
                "abstention_reasons": reasons,
            }
        )
    return pd.DataFrame(rows)


def train_study_model(
    frame: pd.DataFrame,
    *,
    target: Literal["onset", "spread"],
    label_mode: Literal["majority", "soft"],
    algorithm: Literal["elastic_net", "boosted_tree"],
    preprocessing_version: str = "primary-100hz-v1",
    exclude_feature_suffixes: tuple[str, ...] = (),
    feature_mode: str = "signal",
) -> TrainedStudyModel:
    cols = feature_columns(frame, target, exclude_suffixes=exclude_feature_suffixes, feature_mode=feature_mode)
    X = frame[cols].to_numpy(float)
    if not np.isfinite(X).all():
        raise ValueError("primary feature matrix contains non-finite values")
    k = frame[f"{target}_votes"].to_numpy(int)
    n = frame[f"n_{target}_annotators"].to_numpy(int)
    if np.any(n <= 0):
        raise ValueError("model training requires observed expert annotations for every training row")
    if np.any(k < 0) or np.any(k > n):
        raise ValueError("invalid expert vote counts for model training")
    groups = frame["patient_id"].astype(str).to_numpy()
    if np.unique(groups).size < 3:
        raise ValueError("at least three patients are required for nested patient-exclusive validation")
    soft = label_mode == "soft"

    if algorithm == "elastic_net":
        folds = leakage_safe_lopo_calibrated(X, k, n, groups, soft=soft)
        raw = np.full(len(frame), np.nan)
        calibrated = np.full(len(frame), np.nan)
        methods: list[str] = []
        for fold in folds:
            raw[fold.indices] = fold.raw_probability
            calibrated[fold.indices] = fold.calibrated_probability
            methods.append(fold.calibration_method)
        C, l1_ratio = _select_elastic_hyperparameters(
            X, k, n, groups, soft=soft, Cs=(0.05, 0.2, 1.0, 5.0), l1_ratios=(0.0, 0.5, 1.0)
        )
        elastic_params: tuple[float, float] | None = (C, l1_ratio)
        boosted_params: tuple[int, float, int] | None = None
        estimator = ExpandedBinomialElasticNet(C=C, l1_ratio=l1_ratio, random_state=43)
        if soft:
            estimator.fit_votes(X, k, n)
        else:
            estimator.fit_hard(X, (k > n / 2).astype(int))
    else:
        raw, calibrated, methods = _boosted_lopo_calibrated(X, k, n, groups, soft=soft)
        params = _select_boosted_params(X, k, n, groups, soft=soft)
        elastic_params = None
        boosted_params = params
        estimator = _fit_boosted(X, k, n, soft=soft, params=params, seed=43)

    # Final deployable artifact calibrator is fitted only on patient-exclusive OOF predictions.
    # It is separate from the outer-fold calibrators used to report evaluation metrics above.
    calibrator = _fit_final_calibrator(raw, k, n)
    metrics = comprehensive_oof_metrics(frame, calibrated, target)
    metrics["raw_patient_macro_expert_brier"] = patient_macro_expert_brier(groups, raw, k, n)

    ci_frame = frame.copy()
    ci_frame["_oof_probability"] = calibrated
    brier_ci = patient_cluster_bootstrap(
        ci_frame,
        lambda x: patient_macro_expert_brier(
            x["patient_id"].astype(str).to_numpy(),
            x["_oof_probability"].to_numpy(float),
            x[f"{target}_votes"].to_numpy(int),
            x[f"n_{target}_annotators"].to_numpy(int),
        ),
        n_boot=500,
        seed=2026,
    )
    metrics["patient_macro_expert_brier_ci95"] = [float(brier_ci[0]), float(brier_ci[1])]

    def _macro_ndcg5(x: pd.DataFrame) -> float:
        patient_values: list[float] = []
        for _, patient_group in x.groupby("patient_id", sort=False):
            seizure_values: list[float] = []
            for _, seizure_group in patient_group.groupby("seizure_id", sort=False):
                rel = seizure_group[f"{target}_votes"].to_numpy(float) / seizure_group[f"n_{target}_annotators"].to_numpy(float)
                prob = seizure_group["_oof_probability"].to_numpy(float)
                seizure_values.append(ndcg_at_k(rel, prob, min(5, len(seizure_group))))
            if seizure_values:
                patient_values.append(float(np.nanmean(seizure_values)))
        return float(np.nanmean(patient_values)) if patient_values else float("nan")

    ndcg_ci = patient_cluster_bootstrap(ci_frame, _macro_ndcg5, n_boot=500, seed=2027)
    metrics["ndcg_at_5_ci95"] = [float(ndcg_ci[0]), float(ndcg_ci[1])]
    bootstrap_estimators, bootstrap_samples, bootstrap_failures = _fit_patient_bootstrap_members(
        X, k, n, groups, soft=soft, algorithm=algorithm, elastic_params=elastic_params,
        boosted_params=boosted_params, n_members=30, seed=101,
    )
    training_member_probability = np.vstack(
        [calibrator.transform(member.predict_proba(X)) for member in bootstrap_estimators]
    )
    training_epistemic = np.std(training_member_probability, axis=0, ddof=1)
    epistemic_threshold = float(np.quantile(training_epistemic, 0.95))
    ood_detector = OODDetector(quantile=0.99).fit(X)
    return TrainedStudyModel(
        target=target,
        label_mode=label_mode,
        algorithm=algorithm,
        feature_columns=cols,
        feature_schema_hash=_schema_hash(cols),
        preprocessing_version=preprocessing_version,
        estimator=estimator,
        calibrator=calibrator,
        outer_probability=calibrated,
        outer_raw_probability=raw,
        patient_ids=groups,
        positive_votes=k,
        n_annotators=n,
        calibration_methods=methods,
        metrics=metrics,
        bootstrap_estimators=bootstrap_estimators,
        bootstrap_samples=bootstrap_samples,
        bootstrap_failures=bootstrap_failures,
        ood_detector=ood_detector,
        epistemic_threshold=epistemic_threshold,
        signal_quality_threshold=0.5,
        feature_mode=feature_mode,
    )


def predict_with_model(model: TrainedStudyModel, frame: pd.DataFrame) -> np.ndarray:
    missing = [c for c in model.feature_columns if c not in frame]
    if missing:
        raise ValueError(f"feature schema mismatch, missing: {missing}")
    X = frame[model.feature_columns].to_numpy(float)
    if not np.isfinite(X).all():
        raise ValueError("feature matrix contains non-finite values")
    return model.calibrator.transform(model.estimator.predict_proba(X))
