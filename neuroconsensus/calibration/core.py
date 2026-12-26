from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression


@dataclass
class ProbabilityCalibrator:
    method: str = "sigmoid"

    def fit(self, raw_prob: np.ndarray, target: np.ndarray) -> "ProbabilityCalibrator":
        p = np.clip(np.asarray(raw_prob, dtype=float), 1e-6, 1 - 1e-6)
        y = np.asarray(target, dtype=float)
        if self.method == "none":
            self._model = None
        elif self.method == "sigmoid":
            if not np.all(np.isin(y, [0, 1])):
                raise ValueError("sigmoid calibrator expects binary expanded targets")
            logits = np.log(p / (1 - p)).reshape(-1, 1)
            self._model = LogisticRegression(C=1e6, solver="lbfgs").fit(logits, y.astype(int))
        elif self.method == "isotonic":
            self._model = IsotonicRegression(out_of_bounds="clip").fit(p, y)
        else:
            raise ValueError(f"unknown calibration method: {self.method}")
        return self

    def transform(self, raw_prob: np.ndarray) -> np.ndarray:
        p = np.clip(np.asarray(raw_prob, dtype=float), 1e-6, 1 - 1e-6)
        if self.method == "none":
            return p
        if self.method == "sigmoid":
            logits = np.log(p / (1 - p)).reshape(-1, 1)
            return self._model.predict_proba(logits)[:, 1]
        return np.asarray(self._model.predict(p), dtype=float)
