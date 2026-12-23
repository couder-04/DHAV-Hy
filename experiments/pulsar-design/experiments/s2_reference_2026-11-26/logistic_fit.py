"""Fit independent logistic regressions on a bounded disk-backed train sample."""

import numpy as np
from scipy.special import expit

LOGISTIC_ROWS = 300_000
LOGISTIC_EPOCHS = 8
LOGISTIC_BATCH = 2048
LOGISTIC_L2 = 1e-3
LOGISTIC_SEED = 812102


def train_sample(features: np.ndarray, labels: np.ndarray, base_rates: np.ndarray) -> np.ndarray:
    """Minimize masked binary cross-entropy plus L2 using full sample epochs.

    The sample is shuffled by contiguous block and read a batch at a time.
    Each column has its own weights and Adam moments. The intercept is unpenalized.

    Parameters
    ----------
    features : ndarray
        Sampled H1 inputs of shape (ticks, features including intercept).
    labels : ndarray
        Binary labels of shape (ticks, Bernoulli heads), with NaN for
        missing labels.
    base_rates : ndarray
        Train-set probabilities in Bernoulli head order.

    Returns
    -------
    ndarray
        Float32 matrix of shape (features including intercept, Bernoulli
        heads) for predicting logits. Unsampled heads have NaN weights.
    """
    weights = np.zeros((features.shape[1], labels.shape[1]), dtype=np.float32)
    probability = np.clip(base_rates, 1e-4, 1 - 1e-4)
    weights[-1] = np.log(probability / (1 - probability))
    first, second = np.zeros_like(weights), np.zeros_like(weights)
    block_starts = np.arange(0, len(features), LOGISTIC_BATCH)
    generator = np.random.default_rng(LOGISTIC_SEED)
    train_count = np.zeros(labels.shape[1], np.int64)
    for start in block_starts:
        train_count += np.isfinite(labels[start : start + LOGISTIC_BATCH]).sum(0)
    step = 0
    for epoch in range(LOGISTIC_EPOCHS):
        for start in generator.permutation(block_starts):
            step += 1
            rows = features[start : start + LOGISTIC_BATCH]
            truth = labels[start : start + LOGISTIC_BATCH]
            valid = np.isfinite(truth)
            residual = np.where(valid, expit(rows @ weights) - truth, 0.0)
            norm = np.maximum(train_count * len(rows) / len(features), 1).astype(np.float32)
            gradient = (rows.T @ residual) / norm
            gradient[:-1] += LOGISTIC_L2 * weights[:-1]
            first = 0.9 * first + 0.1 * gradient
            second = 0.999 * second + 0.001 * gradient**2
            rate = 0.003 / np.sqrt(1 + epoch)
            weights -= (
                rate * (first / (1 - 0.9**step)) / (np.sqrt(second / (1 - 0.999**step)) + 1e-8)
            )
    weights[:, train_count == 0] = np.nan
    return weights
