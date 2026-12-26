from __future__ import annotations

import json
from collections.abc import Callable

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import spearmanr
from sklearn.metrics import (
    average_precision_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from neuroconsensus.evaluation.metrics import (
    expected_calibration_error,
    expert_brier,
    ndcg_at_k,
    patient_macro_expert_brier,
)


def expand_votes(prob: np.ndarray, k: np.ndarray, n: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    probs: list[float] = []
    labels: list[int] = []
    for p, ki, ni in zip(prob, k.astype(int), n.astype(int), strict=True):
        probs.extend([float(p)] * int(ni))
        labels.extend([1] * int(ki) + [0] * int(ni - ki))
    return np.asarray(probs, dtype=float), np.asarray(labels, dtype=int)


def calibration_slope_intercept(prob: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    p = np.clip(np.asarray(prob, dtype=float), 1e-6, 1 - 1e-6)
    y = np.asarray(y, dtype=int)
    if np.unique(y).size < 2:
        return float("nan"), float("nan")
    logit = np.log(p / (1 - p))

    def nll(params: np.ndarray) -> float:
        intercept, slope = params
        eta = np.clip(intercept + slope * logit, -35.0, 35.0)
        fitted = 1.0 / (1.0 + np.exp(-eta))
        fitted = np.clip(fitted, 1e-12, 1 - 1e-12)
        return float(-np.sum(y * np.log(fitted) + (1 - y) * np.log(1 - fitted)))

    result = minimize(nll, x0=np.asarray([0.0, 1.0]), method="BFGS")
    if not result.success or not np.isfinite(result.x).all():
        return float("nan"), float("nan")
    intercept, slope = result.x
    return float(slope), float(intercept)


def _threshold_metrics(prob: np.ndarray, y: np.ndarray, threshold: float = 0.5) -> dict[str, float]:
    pred = np.asarray(prob) >= threshold
    y = np.asarray(y, dtype=int)
    tp = int(np.sum(pred & (y == 1)))
    tn = int(np.sum(~pred & (y == 0)))
    fp = int(np.sum(pred & (y == 0)))
    fn = int(np.sum(~pred & (y == 1)))
    return {
        "sensitivity": tp / (tp + fn) if tp + fn else float("nan"),
        "specificity": tn / (tn + fp) if tn + fp else float("nan"),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
    }


def _ranking_metrics(frame: pd.DataFrame, prob: np.ndarray, target: str) -> dict[str, float]:
    work = frame[["patient_id", "seizure_id", f"{target}_votes", f"n_{target}_annotators"]].copy()
    work["probability"] = prob
    rows: list[dict[str, float]] = []
    for _, group in work.groupby(["patient_id", "seizure_id"], sort=False):
        rel = group[f"{target}_votes"].to_numpy(float) / group[f"n_{target}_annotators"].to_numpy(float)
        p = group["probability"].to_numpy(float)
        majority = rel > 0.5
        order = np.lexsort((np.arange(len(p)), -p))
        positive_idx = np.flatnonzero(majority)
        row: dict[str, float] = {}
        for k in (1, 3, 5):
            kk = min(k, len(group))
            row[f"ndcg_at_{k}"] = ndcg_at_k(rel, p, kk)
            row[f"top_{k}_majority_recall"] = (
                float(np.intersect1d(order[:kk], positive_idx).size / positive_idx.size)
                if positive_idx.size
                else float("nan")
            )
        if positive_idx.size:
            ranks = [int(np.flatnonzero(order == idx)[0]) + 1 for idx in positive_idx]
            row["mrr"] = 1.0 / min(ranks)
        else:
            row["mrr"] = float("nan")
        if np.unique(majority.astype(int)).size > 1:
            row["seizure_average_precision"] = float(average_precision_score(majority.astype(int), p))
        else:
            row["seizure_average_precision"] = float("nan")
        rows.append(row)
    out: dict[str, float] = {}
    for key in rows[0] if rows else []:
        vals = np.asarray([row[key] for row in rows], dtype=float)
        out[key] = float(np.nanmean(vals)) if np.isfinite(vals).any() else float("nan")
    return out


def _per_expert(frame: pd.DataFrame, prob: np.ndarray, target: str) -> dict[str, dict[str, float]]:
    key = f"{target}_annotator_labels_json"
    if key not in frame:
        return {}
    parsed = [json.loads(x) if isinstance(x, str) and x else {} for x in frame[key]]
    experts = sorted({expert for row in parsed for expert in row})
    out: dict[str, dict[str, float]] = {}
    for expert in experts:
        indices = [i for i, row in enumerate(parsed) if row.get(expert) is not None]
        if not indices:
            continue
        y = np.asarray([int(bool(parsed[i][expert])) for i in indices], dtype=int)
        p = np.asarray(prob, dtype=float)[indices]
        metrics = {"brier": float(np.mean((p - y) ** 2))}
        if np.unique(y).size > 1:
            metrics["auprc"] = float(average_precision_score(y, p))
            metrics["auroc"] = float(roc_auc_score(y, p))
        else:
            metrics["auprc"] = float("nan")
            metrics["auroc"] = float("nan")
        out[expert] = metrics
    return out


def comprehensive_oof_metrics(frame: pd.DataFrame, prob: np.ndarray, target: str) -> dict:
    k = frame[f"{target}_votes"].to_numpy(int)
    n = frame[f"n_{target}_annotators"].to_numpy(int)
    patients = frame["patient_id"].astype(str).to_numpy()
    p = np.asarray(prob, dtype=float)
    expanded_p, expanded_y = expand_votes(p, k, n)
    slope, intercept = calibration_slope_intercept(expanded_p, expanded_y)
    metrics: dict = {
        "expert_brier": expert_brier(p, k, n),
        "patient_macro_expert_brier": patient_macro_expert_brier(patients, p, k, n),
        "log_loss": float(
            -np.mean(expanded_y * np.log(np.clip(expanded_p, 1e-7, 1)) + (1 - expanded_y) * np.log(np.clip(1 - expanded_p, 1e-7, 1)))
        ),
        "ece_10_equal_width": expected_calibration_error(expanded_p, expanded_y, 10),
        "calibration_slope": slope,
        "calibration_intercept": intercept,
        **_threshold_metrics(expanded_p, expanded_y),
        **_ranking_metrics(frame, p, target),
    }
    if np.unique(expanded_y).size > 1:
        metrics["auprc"] = float(average_precision_score(expanded_y, expanded_p))
        metrics["auroc"] = float(roc_auc_score(expanded_y, expanded_p))
    else:
        metrics["auprc"] = float("nan")
        metrics["auroc"] = float("nan")
    observed = frame[f"observed_{target}_ambiguity"].to_numpy(float)
    predicted_ambiguity = np.asarray(
        [-(x * np.log2(x) + (1 - x) * np.log2(1 - x)) if 0 < x < 1 else 0.0 for x in p]
    )
    valid = np.isfinite(observed)
    rho = spearmanr(predicted_ambiguity[valid], observed[valid]).statistic if valid.sum() >= 3 else float("nan")
    metrics["predicted_vs_observed_ambiguity_spearman"] = float(rho)
    metrics["per_expert"] = _per_expert(frame, p, target)
    return metrics


def patient_cluster_bootstrap(
    frame: pd.DataFrame,
    metric: Callable[[pd.DataFrame], float],
    *,
    n_boot: int = 2000,
    seed: int = 2026,
    alpha: float = 0.05,
) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    ids = frame["patient_id"].astype(str).unique()
    if ids.size < 2:
        return float("nan"), float("nan")
    values: list[float] = []
    for _ in range(n_boot):
        draw = rng.choice(ids, size=ids.size, replace=True)
        parts = []
        for replicate_index, pid in enumerate(draw):
            part = frame[frame["patient_id"].astype(str) == pid].copy()
            # A sampled patient cluster may appear more than once. Give each bootstrap
            # copy a unique cluster id so downstream patient-macro metrics preserve
            # multiplicity rather than collapsing duplicate draws.
            part["patient_id"] = f"{pid}__bootstrap_{replicate_index}"
            parts.append(part)
        sample = pd.concat(parts, ignore_index=True)
        value = float(metric(sample))
        if np.isfinite(value):
            values.append(value)
    if not values:
        return float("nan"), float("nan")
    return float(np.quantile(values, alpha / 2)), float(np.quantile(values, 1 - alpha / 2))
