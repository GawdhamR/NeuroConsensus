from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from neuroconsensus.evaluation.risk_coverage import risk_coverage
from neuroconsensus.evaluation.metrics import ndcg_at_k
from neuroconsensus.pipeline.modeling import (
    TrainedStudyModel,
    _fit_patient_bootstrap_members,
    _select_boosted_params,
    _select_elastic_hyperparameters,
    feature_columns,
)
from neuroconsensus.uncertainty.core import OODDetector


def patient_exclusive_uncertainty(
    frame: pd.DataFrame,
    model: TrainedStudyModel,
    *,
    n_members: int = 20,
    seed: int = 701,
) -> dict:
    """Estimate uncertainty for each outer-held patient without fitting on that patient.

    Epistemic ensembles and OOD detectors are rebuilt from the training patients in each
    outer fold. Their thresholds are also computed from training data only. Methodological
    instability is consumed only when a separate sensitivity analysis has already attached
    held-out instability values to the frame.
    """
    target = model.target
    cols = feature_columns(frame, target, feature_mode=model.feature_mode)
    if cols != model.feature_columns:
        raise ValueError("model and feature table schema do not match")
    X = frame[cols].to_numpy(float)
    groups = frame["patient_id"].astype(str).to_numpy()
    k = frame[f"{target}_votes"].to_numpy(int)
    n = frame[f"n_{target}_annotators"].to_numpy(int)
    soft = model.label_mode == "soft"
    epistemic = np.full(len(frame), np.nan)
    epistemic_threshold = np.full(len(frame), np.nan)
    ood_score = np.full(len(frame), np.nan)
    ood_threshold = np.full(len(frame), np.nan)

    for fold_index, held in enumerate(np.unique(groups)):
        train = np.flatnonzero(groups != held)
        test = np.flatnonzero(groups == held)
        train_groups = groups[train]
        if model.algorithm == "elastic_net":
            elastic = _select_elastic_hyperparameters(
                X[train], k[train], n[train], train_groups, soft=soft,
                Cs=(0.05, 0.2, 1.0, 5.0), l1_ratios=(0.0, 0.5, 1.0),
            )
            boosted = None
        else:
            elastic = None
            boosted = _select_boosted_params(X[train], k[train], n[train], train_groups, soft=soft)
        members, _, _ = _fit_patient_bootstrap_members(
            X[train], k[train], n[train], train_groups,
            soft=soft, algorithm=model.algorithm,
            elastic_params=elastic, boosted_params=boosted,
            n_members=n_members, seed=seed + fold_index * 100,
        )
        train_member = np.vstack([member.predict_proba(X[train]) for member in members])
        test_member = np.vstack([member.predict_proba(X[test]) for member in members])
        train_epi = np.std(train_member, axis=0, ddof=1)
        epistemic[test] = np.std(test_member, axis=0, ddof=1)
        epistemic_threshold[test] = float(np.quantile(train_epi, 0.95))

        detector = OODDetector(quantile=0.99).fit(X[train])
        ood_score[test] = detector.score(X[test])
        ood_threshold[test] = float(detector.threshold_)

    probability = np.asarray(model.outer_probability, dtype=float)
    predicted_ambiguity = np.asarray([
        -(p * np.log2(p) + (1 - p) * np.log2(1 - p)) if 0 < p < 1 else 0.0
        for p in probability
    ])
    observed = frame[f"observed_{target}_ambiguity"].to_numpy(float)
    valid = np.isfinite(observed) & np.isfinite(epistemic)
    epi_entropy_rho = float(spearmanr(epistemic[valid], observed[valid]).statistic) if valid.sum() >= 3 else float("nan")

    rows = frame[["patient_id", "seizure_id", "electrode_id", f"{target}_votes", f"n_{target}_annotators"]].copy()
    rows["probability"] = probability
    rows["predicted_clinical_ambiguity"] = predicted_ambiguity
    rows["epistemic_uncertainty"] = epistemic
    rows["epistemic_threshold"] = epistemic_threshold
    rows["ood_score"] = ood_score
    rows["ood_threshold"] = ood_threshold
    rows["ood"] = rows["ood_score"] > rows["ood_threshold"]
    quality_col = f"signal_quality_{target}"
    rows["signal_quality_uncertainty"] = 1.0 - frame[quality_col].to_numpy(float) if quality_col in frame else np.nan
    rows["methodological_instability"] = frame["methodological_instability"].to_numpy(float) if "methodological_instability" in frame else np.nan

    seizure_rows: list[dict] = []
    for (patient_id, seizure_id), group in rows.groupby(["patient_id", "seizure_id"], sort=False):
        rel = group[f"{target}_votes"].to_numpy(float) / group[f"n_{target}_annotators"].to_numpy(float)
        prob = group["probability"].to_numpy(float)
        order = np.argsort(-prob, kind="stable")[:min(5, len(group))]
        ndcg = ndcg_at_k(rel, prob, min(5, len(group)))
        record = {
            "patient_id": patient_id,
            "seizure_id": seizure_id,
            "ndcg_at_5": float(ndcg),
            "loss": float(1.0 - ndcg),
            "epistemic_uncertainty": float(np.mean(group["epistemic_uncertainty"].to_numpy(float)[order])),
            "predicted_clinical_ambiguity": float(np.mean(group["predicted_clinical_ambiguity"].to_numpy(float)[order])),
            "ood_score": float(np.mean(group["ood_score"].to_numpy(float)[order])),
            "signal_quality_uncertainty": float(np.nanmean(group["signal_quality_uncertainty"].to_numpy(float)[order])),
        }
        instability = group["methodological_instability"].to_numpy(float)[order]
        record["methodological_instability"] = float(np.nanmean(instability)) if np.isfinite(instability).any() else float("nan")
        seizure_rows.append(record)
    seizure_table = pd.DataFrame(seizure_rows)

    curves: dict[str, list[dict[str, float]]] = {}
    for component in (
        "epistemic_uncertainty", "predicted_clinical_ambiguity", "ood_score",
        "signal_quality_uncertainty", "methodological_instability",
    ):
        values = seizure_table[component].to_numpy(float)
        finite = np.isfinite(values)
        if finite.sum() >= 2:
            curves[component] = risk_coverage(
                seizure_table.loc[finite, "loss"].to_numpy(float), values[finite]
            )

    return {
        "row_table": rows,
        "seizure_table": seizure_table,
        "risk_coverage": curves,
        "epistemic_vs_observed_ambiguity_spearman": epi_entropy_rho,
        "thresholds_patient_exclusive": True,
        "outer_predictions_patient_exclusive": True,
    }
