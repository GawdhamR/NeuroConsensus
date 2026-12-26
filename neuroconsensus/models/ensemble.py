from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from neuroconsensus.models.elastic_net import ExpandedBinomialElasticNet


@dataclass
class PatientBootstrapEnsemble:
    n_members: int = 30
    C: float = 1.0
    l1_ratio: float = 0.5
    seed: int = 0

    def fit_predict(self, X_train: np.ndarray, k_train: np.ndarray, n_train: np.ndarray, patients_train: np.ndarray, X_test: np.ndarray) -> tuple[np.ndarray, list[list[str]]]:
        rng = np.random.default_rng(self.seed)
        unique = np.unique(patients_train.astype(str))
        member_predictions: list[np.ndarray] = []
        samples: list[list[str]] = []
        for m in range(self.n_members):
            draw = rng.choice(unique, size=unique.size, replace=True)
            idx = np.concatenate([np.flatnonzero(patients_train.astype(str) == pid) for pid in draw])
            model = ExpandedBinomialElasticNet(C=self.C, l1_ratio=self.l1_ratio, random_state=self.seed + m)
            try:
                model.fit_votes(X_train[idx], k_train[idx], n_train[idx])
            except ValueError:
                continue
            member_predictions.append(model.predict_proba(X_test))
            samples.append(draw.tolist())
        if len(member_predictions) < 2:
            raise ValueError("fewer than two usable bootstrap members")
        return np.stack(member_predictions), samples
