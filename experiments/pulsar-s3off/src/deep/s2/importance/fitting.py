"""Fit a ridge predictor and binary calibration from training folds."""

import numpy as np

from deep.s2.importance.moments import HeadMoments

PROBABILITY_CLIP = 1e-6


def fit_ridge(
    moments: HeadMoments, regularization: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray | float]:
    """Return raw-unit weights, intercept and residual variance."""
    scales = np.sqrt(np.maximum(np.diag(moments.feature_covariance), 0.0))
    is_constant = scales <= 1e-12 * (
        1 + np.abs(moments.feature_means)
    )  # a constant column carries nothing
    scales = np.where(is_constant, 1.0, scales)
    correlation = moments.feature_covariance / np.outer(scales, scales)
    normalized_label_covariance = moments.label_covariance / scales
    correlation[is_constant, :] = 0.0
    correlation[:, is_constant] = 0.0
    normalized_label_covariance = np.where(is_constant, 0.0, normalized_label_covariance)
    beta = (
        np.linalg.solve(
            correlation + regularization * np.eye(len(correlation)), normalized_label_covariance
        )
        if len(correlation)
        else np.zeros(0)
    )
    weights = beta / scales
    residual_variance = (
        moments.label_variance
        - 2 * weights @ moments.label_covariance
        + weights @ moments.feature_covariance @ weights
    )
    return (
        weights,
        moments.label_mean - moments.feature_means @ weights,
        max(residual_variance, 1e-12 * max(moments.label_variance, 1e-300), 1e-300),
    )


def fit_platt(
    scores: np.ndarray, truths: np.ndarray, max_iterations: int = 50, regularization: float = 1e-4
) -> tuple[float, float, float, float]:
    """Fit a sigmoid to float64 ridge scores and binary truths of shape (row_count,)."""
    if len(scores) == 0 or truths.min() == truths.max():
        return 0.0, 0.0, 0.0, 1.0
    mean, scale = scores.mean(), max(scores.std(), 1e-12)
    standardized_scores = (scores - mean) / scale
    design = np.stack([standardized_scores, np.ones_like(standardized_scores)], 1)
    parameters = np.array(
        [
            0.0,
            np.log(
                np.clip(truths.mean(), PROBABILITY_CLIP, 1 - PROBABILITY_CLIP)
                / np.clip(1 - truths.mean(), PROBABILITY_CLIP, 1)
            ),
        ]
    )
    for _ in range(max_iterations):
        probabilities = 1 / (1 + np.exp(-np.clip(design @ parameters, -50, 50)))
        gradient = design.T @ (probabilities - truths) + regularization * parameters * len(
            standardized_scores
        )
        hessian = (
            design * (probabilities * (1 - probabilities))[:, None]
        ).T @ design + regularization * len(standardized_scores) * np.eye(2)
        step = np.linalg.solve(hessian, gradient)
        parameters = parameters - step
        if np.abs(step).max() < 1e-10:
            break
    return parameters[0], parameters[1], mean, scale


def quantile_edges(values: np.ndarray, bin_count: int) -> np.ndarray:
    """Return the distinct interior quantiles of a float64 vector."""
    if len(values) == 0:
        return np.zeros(0)
    return np.unique(np.quantile(values, np.linspace(0, 1, bin_count + 1)[1:-1]))


def histogram_information(counts: np.ndarray) -> float:
    """Estimate mutual information in nats from float64 histogram counts."""
    total_count = counts.sum()
    if total_count < 2:
        return float("nan")

    def entropy(masses: np.ndarray) -> float:
        masses = masses[masses > 0]
        return float(
            -(masses / total_count * np.log(masses / total_count)).sum()
            + (len(masses) - 1) / (2 * total_count)
        )

    return entropy(counts.sum(1)) + entropy(counts.sum(0)) - entropy(counts.ravel())
