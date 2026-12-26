from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler


@dataclass
class ExpandedBinomialElasticNet:
    C: float = 1.0
    l1_ratio: float = 0.5
    random_state: int = 0

    def __post_init__(self) -> None:
        self.scaler = StandardScaler()
        self.model = LogisticRegression(
            solver="saga",
            C=self.C,
            l1_ratio=self.l1_ratio,
            class_weight=None,
            max_iter=10000,
            tol=1e-3,
            random_state=self.random_state,
        )

    @staticmethod
    def expand_votes(X: np.ndarray, positive_votes: np.ndarray, n_annotators: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        rows: list[np.ndarray] = []
        labels: list[int] = []
        for x, k, n in zip(np.asarray(X), positive_votes.astype(int), n_annotators.astype(int), strict=True):
            if n <= 0 or k < 0 or k > n:
                raise ValueError("invalid binomial votes")
            rows.extend([x] * n)
            labels.extend([1] * k + [0] * (n - k))
        return np.asarray(rows, dtype=float), np.asarray(labels, dtype=int)

    def fit_votes(self, X: np.ndarray, positive_votes: np.ndarray, n_annotators: np.ndarray) -> "ExpandedBinomialElasticNet":
        Xe, ye = self.expand_votes(np.asarray(X, dtype=float), np.asarray(positive_votes), np.asarray(n_annotators))
        if np.unique(ye).size < 2:
            raise ValueError("training fold has a single class")
        Xs = self.scaler.fit_transform(Xe)
        self.model.fit(Xs, ye)
        return self

    def fit_hard(self, X: np.ndarray, y: np.ndarray) -> "ExpandedBinomialElasticNet":
        yb = np.asarray(y, dtype=int)
        if np.unique(yb).size < 2:
            raise ValueError("training fold has a single class")
        Xs = self.scaler.fit_transform(np.asarray(X, dtype=float))
        self.model.fit(Xs, yb)
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return self.model.predict_proba(self.scaler.transform(np.asarray(X, dtype=float)))[:, 1]
