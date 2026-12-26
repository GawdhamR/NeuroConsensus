from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, log_loss, roc_auc_score


def expert_brier(prob: np.ndarray, positive_votes: np.ndarray, n_annotators: np.ndarray) -> float:
    p = np.asarray(prob, dtype=float)
    k = np.asarray(positive_votes, dtype=float)
    n = np.asarray(n_annotators, dtype=float)
    if not (p.shape == k.shape == n.shape):
        raise ValueError("shape mismatch")
    if np.any(n <= 0) or np.any(k < 0) or np.any(k > n):
        raise ValueError("invalid vote counts")
    return float(np.sum(k * (1 - p) ** 2 + (n - k) * p**2) / np.sum(n))


def patient_macro_expert_brier(patient_ids: np.ndarray, prob: np.ndarray, k: np.ndarray, n: np.ndarray) -> float:
    patient_ids = np.asarray(patient_ids)
    scores = [expert_brier(prob[patient_ids == pid], k[patient_ids == pid], n[patient_ids == pid]) for pid in np.unique(patient_ids)]
    return float(np.mean(scores))


def dcg_at_k(relevance: np.ndarray, score: np.ndarray, k: int) -> float:
    r = np.asarray(relevance, dtype=float)
    s = np.asarray(score, dtype=float)
    order = np.lexsort((np.arange(s.size), -s))[:k]
    gains = np.power(2.0, r[order]) - 1.0
    discounts = np.log2(np.arange(2, order.size + 2))
    return float(np.sum(gains / discounts))


def ndcg_at_k(relevance: np.ndarray, score: np.ndarray, k: int = 5) -> float:
    ideal = dcg_at_k(relevance, np.asarray(relevance), k)
    return 0.0 if ideal == 0 else dcg_at_k(relevance, score, k) / ideal


def expected_calibration_error(prob: np.ndarray, target: np.ndarray, bins: int = 10) -> float:
    p = np.asarray(prob, dtype=float)
    y = np.asarray(target, dtype=float)
    edges = np.linspace(0, 1, bins + 1)
    total = p.size
    ece = 0.0
    for i in range(bins):
        mask = (p >= edges[i]) & (p < edges[i + 1] if i < bins - 1 else p <= edges[i + 1])
        if mask.any():
            ece += mask.mean() * abs(float(p[mask].mean()) - float(y[mask].mean()))
    return float(ece)


def discrimination_metrics(y: np.ndarray, p: np.ndarray) -> dict[str, float]:
    yb = np.asarray(y, dtype=int)
    prob = np.asarray(p, dtype=float)
    out = {"auprc": float("nan"), "auroc": float("nan")}
    if np.unique(yb).size > 1:
        out["auprc"] = float(average_precision_score(yb, prob))
        out["auroc"] = float(roc_auc_score(yb, prob))
    return out


def probability_metrics(y: np.ndarray, p: np.ndarray) -> dict[str, float]:
    yb = np.asarray(y, dtype=int)
    prob = np.clip(np.asarray(p, dtype=float), 1e-7, 1 - 1e-7)
    return {
        "brier": float(np.mean((prob - yb) ** 2)),
        "log_loss": float(log_loss(yb, prob, labels=[0, 1])),
        "ece_10": expected_calibration_error(prob, yb, 10),
    }
