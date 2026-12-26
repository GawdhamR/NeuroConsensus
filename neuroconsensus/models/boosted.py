from __future__ import annotations

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

from neuroconsensus.models.elastic_net import ExpandedBinomialElasticNet


class SoftTargetBoostedTree:
    """Gradient boosting with an exactly equivalent annotator-expanded BCE objective."""

    def __init__(self, *, max_depth: int = 3, learning_rate: float = 0.05, max_iter: int = 100, random_state: int = 0) -> None:
        self.model = HistGradientBoostingClassifier(max_depth=max_depth, learning_rate=learning_rate, max_iter=max_iter, random_state=random_state)

    def fit_votes(self, X: np.ndarray, k: np.ndarray, n: np.ndarray) -> "SoftTargetBoostedTree":
        Xe, ye = ExpandedBinomialElasticNet.expand_votes(np.asarray(X, dtype=float), np.asarray(k), np.asarray(n))
        if np.unique(ye).size < 2:
            raise ValueError("training fold has a single class")
        self.model.fit(Xe, ye)
        return self

    def fit_hard(self, X: np.ndarray, y: np.ndarray) -> "SoftTargetBoostedTree":
        yb = np.asarray(y, dtype=int)
        if np.unique(yb).size < 2:
            raise ValueError("training fold has a single class")
        self.model.fit(np.asarray(X, dtype=float), yb)
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return self.model.predict_proba(np.asarray(X, dtype=float))[:, 1]
