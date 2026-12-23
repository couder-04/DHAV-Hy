"""Fit independent L2 logistic regressions on a bounded train sample with Adam."""

import numpy as np
from scipy.special import expit

LOGISTIC_ROWS = 300_000
LOGISTIC_EPOCHS = 8
LOGISTIC_BATCH = 2048
LOGISTIC_L2 = 1e-3
LOGISTIC_SEED = 812102
LOGISTIC_LEARNING_RATE = 0.003
ADAM_BETA_FIRST = 0.9
ADAM_BETA_SECOND = 0.999
# Written out, not as 1 - beta, so the updates match the reference bit for bit.
ADAM_GAIN_FIRST = 0.1
ADAM_GAIN_SECOND = 0.001
ADAM_EPSILON = 1e-8
PROBABILITY_CLIP = 1e-4


def train_sample(features: np.ndarray, labels: np.ndarray, base_rates: np.ndarray) -> np.ndarray:
    """Minimize masked binary cross-entropy plus L2 over full-sample epochs.

    Batches are contiguous blocks in a shuffled order; each column has its own
    weights and Adam moments; the intercept is not penalized.

    Parameters
    ----------
    features : ndarray
        Float32 (sample_count, width) H1 inputs, last column the intercept.
    labels : ndarray
        Float32 (sample_count, bern_head_count) 0/1 labels, NaN missing.
    base_rates : ndarray
        (bern_head_count,) train base rates.

    Returns
    -------
    ndarray
        Float32 (width, bern_head_count) logit weights, NaN for heads without samples.
    """
    weights = np.zeros((features.shape[1], labels.shape[1]), dtype=np.float32)
    probability = np.clip(base_rates, PROBABILITY_CLIP, 1 - PROBABILITY_CLIP)
    weights[-1] = np.log(probability / (1 - probability))
    first_moment, second_moment = np.zeros_like(weights), np.zeros_like(weights)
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
            is_valid = np.isfinite(truth)
            residual = np.where(is_valid, expit(rows @ weights) - truth, 0.0)
            norm = np.maximum(train_count * len(rows) / len(features), 1).astype(np.float32)
            gradient = (rows.T @ residual) / norm
            gradient[:-1] += LOGISTIC_L2 * weights[:-1]
            first_moment = ADAM_BETA_FIRST * first_moment + ADAM_GAIN_FIRST * gradient
            second_moment = ADAM_BETA_SECOND * second_moment + ADAM_GAIN_SECOND * gradient**2
            rate = LOGISTIC_LEARNING_RATE / np.sqrt(1 + epoch)
            corrected_first = first_moment / (1 - ADAM_BETA_FIRST**step)
            corrected_second = second_moment / (1 - ADAM_BETA_SECOND**step)
            weights -= rate * corrected_first / (np.sqrt(corrected_second) + ADAM_EPSILON)
    weights[:, train_count == 0] = np.nan
    return weights
