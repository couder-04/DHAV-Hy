"""Ridge means and constant residual spreads for continuous heads."""

from collections.abc import Sequence

import numpy as np

from deep.s2.rivals.common import (
    LAMBDAS,
    SIGMA_MIN,
    RivalDataset,
    RivalFitOptions,
    head_indices,
    sample_training_rows,
)
from deep.s2.rivals.logistic import LogisticRegression


class Ridge:
    """Pair per-head ridge regressors with balanced logistic classifiers."""

    def fit(
        self, data: RivalDataset, kinds: Sequence[str], options: RivalFitOptions | None = None
    ) -> "Ridge":
        """Fit training rows and use validation labels to select lambda and spread."""
        options = options if options is not None else RivalFitOptions()
        features, labels = sample_training_rows(data, options, 300000)
        self.feature_means = features.mean(0)
        self.feature_scales = np.maximum(features.std(0), 1e-9)
        design, validation_design = self._design(features), self._design(data.validation_features)
        self.kinds = kinds
        self.coefficients: dict[int, np.ndarray] = {}
        self.sigmas: dict[int, float] = {}
        self.classifiers: dict[int, LogisticRegression] = {}
        cross_product = design.T @ design
        for head_index, kind in enumerate(kinds):
            truths, validation_truths = labels[:, head_index], data.validation_labels[:, head_index]
            has_truth = np.isfinite(truths)
            if kind == "bern":
                classifier = LogisticRegression().fit(
                    design[has_truth][:, 1:], truths[has_truth] > 0.5
                )
                self.classifiers[head_index] = classifier
                continue
            head_product = (
                cross_product if has_truth.all() else design[has_truth].T @ design[has_truth]
            )
            weights, sigma = _fit_head(
                design[has_truth],
                truths[has_truth],
                validation_design,
                validation_truths,
                head_product,
            )
            self.coefficients[head_index], self.sigmas[head_index] = weights, sigma
        return self

    def _design(self, features: np.ndarray) -> np.ndarray:
        return np.c_[np.ones(len(features)), (features - self.feature_means) / self.feature_scales]

    def predict(
        self, features: np.ndarray, *, is_validation: bool = False
    ) -> dict[str, np.ndarray]:
        """Return floating means, sigmas and probabilities in head order.

        Features have shape (row_count, feature_count). The validation flag
        allows the same call as for Trees. Ridge uses one spread per head.
        """
        design = self._design(features)
        continuous_heads = head_indices(self.kinds, "gauss")
        binary_heads = head_indices(self.kinds, "bern")
        means = (
            np.stack([design @ self.coefficients[index] for index in continuous_heads], 1)
            if continuous_heads
            else np.zeros((len(features), 0))
        )
        sigmas = (
            np.tile([self.sigmas[index] for index in continuous_heads], (len(features), 1))
            if continuous_heads
            else np.zeros((len(features), 0))
        )
        probabilities = (
            np.stack(
                [
                    self.classifiers[index].predict_proba(design[:, 1:])[:, 1]
                    for index in binary_heads
                ],
                1,
            )
            if binary_heads
            else np.zeros((len(features), 0))
        )
        return {"mu": means, "sigma": sigmas, "p": probabilities}

    def n_params(self) -> int:
        """Count fitted coefficients for all heads, including intercepts."""
        return int(
            sum(len(weights) for weights in self.coefficients.values())
            + sum(classifier.coefficients.size for classifier in self.classifiers.values())
        )


def _fit_head(
    design: np.ndarray,
    truths: np.ndarray,
    validation_design: np.ndarray,
    validation_truths: np.ndarray,
    cross_product: np.ndarray,
) -> tuple[np.ndarray, float]:
    has_validation_truth = np.isfinite(validation_truths)
    best = None
    for regularization in LAMBDAS:
        weights = np.linalg.solve(
            cross_product + regularization * np.eye(design.shape[1]), design.T @ truths
        )
        if not has_validation_truth.any():
            if regularization == 1.0:
                best = (float(np.mean((design @ weights - truths) ** 2)), weights)
            continue
        error = np.mean(
            (
                validation_design[has_validation_truth] @ weights
                - validation_truths[has_validation_truth]
            )
            ** 2
        )
        if best is None or error < best[0]:
            best = (error, weights)
    assert best is not None
    return best[1], max(float(np.sqrt(best[0])), SIGMA_MIN)
