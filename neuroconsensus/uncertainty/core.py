from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.covariance import LedoitWolf
from sklearn.preprocessing import StandardScaler


@dataclass
class OODDetector:
    quantile: float = 0.99

    def fit(self, X: np.ndarray) -> "OODDetector":
        self.scaler = StandardScaler().fit(np.asarray(X, dtype=float))
        z = self.scaler.transform(np.asarray(X, dtype=float))
        self.cov = LedoitWolf().fit(z)
        d = self.cov.mahalanobis(z)
        self.threshold_ = float(np.quantile(d, self.quantile))
        return self

    def score(self, X: np.ndarray) -> np.ndarray:
        z = self.scaler.transform(np.asarray(X, dtype=float))
        return np.asarray(self.cov.mahalanobis(z), dtype=float)

    def is_ood(self, X: np.ndarray) -> np.ndarray:
        return self.score(X) > self.threshold_


def methodological_instability(predictions_by_pipeline: np.ndarray) -> np.ndarray:
    a = np.asarray(predictions_by_pipeline, dtype=float)
    if a.ndim != 2 or a.shape[0] < 2:
        raise ValueError("expected pipeline x observations with at least two pipelines")
    return np.std(a, axis=0, ddof=1)


def epistemic_from_members(member_predictions: np.ndarray) -> np.ndarray:
    a = np.asarray(member_predictions, dtype=float)
    if a.ndim != 2 or a.shape[0] < 2:
        raise ValueError("expected member x observations with at least two members")
    return np.std(a, axis=0, ddof=1)
