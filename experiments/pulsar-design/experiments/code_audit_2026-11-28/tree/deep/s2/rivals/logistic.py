"""Class-balanced, L2-regularized logistic regression with NumPy Newton steps."""

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np

from deep.s2.rivals.common import balance_log_w


@dataclass(frozen=True)
class LogisticFitOptions:
    """Regularization, solver iterations and deterministic subsampling."""

    regularization: float = 1.0
    max_iterations: int = 15
    max_rows: int = 50000
    seed: int = 0

    @classmethod
    def from_dict(cls, settings: Mapping[str, Any]) -> "LogisticFitOptions":
        """Read the original logistic solver names."""
        return cls(
            regularization=settings.get("lam", 1.0),
            max_iterations=settings.get("iters", 15),
            max_rows=settings.get("max_n", 50000),
            seed=settings.get("seed", 0),
        )

    def to_dict(self) -> dict[str, Any]:
        """Serialize settings with the original logistic solver names."""
        return {
            "lam": self.regularization,
            "iters": self.max_iterations,
            "max_n": self.max_rows,
            "seed": self.seed,
        }


class LogisticRegression:
    """Fit balanced class weights and correct the log odds at prediction time."""

    def __init__(self, options: LogisticFitOptions | None = None) -> None:
        self.options = options if options is not None else LogisticFitOptions()
        self.coefficients = np.zeros(0)
        self.logit_shift = 0.0

    def fit(self, features: np.ndarray, labels: np.ndarray) -> "LogisticRegression":
        """Fit floating (row_count, feature_count) inputs and (row_count,) labels."""
        if len(features) > self.options.max_rows:
            rows = np.random.default_rng(self.options.seed).choice(
                len(features), self.options.max_rows, replace=False
            )
            features, labels = features[rows], labels[rows]
        design = np.c_[np.ones(len(features)), features]
        labels = labels.astype(float)
        positive_rate = labels.mean()
        weights = np.where(
            labels > 0.5, 0.5 / max(positive_rate, 1e-6), 0.5 / max(1 - positive_rate, 1e-6)
        )
        self.logit_shift = -balance_log_w(positive_rate)
        self.coefficients = np.zeros(design.shape[1])
        penalty = self.options.regularization * np.eye(design.shape[1])
        penalty[0, 0] = 0.0
        for _ in range(self.options.max_iterations):
            probabilities = 1 / (1 + np.exp(-np.clip(design @ self.coefficients, -30, 30)))
            gradient = design.T @ (weights * (probabilities - labels)) + penalty @ self.coefficients
            hessian = (
                design * (weights * probabilities * (1 - probabilities))[:, None]
            ).T @ design + penalty
            step = np.linalg.solve(hessian + 1e-8 * np.eye(len(hessian)), gradient)
            self.coefficients -= step
            if np.max(np.abs(step)) < 1e-6:
                break
        return self

    def predict_proba(self, features: np.ndarray) -> np.ndarray:
        """Return floating (row_count, 2) probabilities in negative, positive order."""
        design = np.c_[np.ones(len(features)), features]
        probabilities = 1 / (
            1 + np.exp(-np.clip(design @ self.coefficients + self.logit_shift, -30, 30))
        )
        return np.c_[1 - probabilities, probabilities]
