"""Oracle input columns and episode-level shuffled-label controls."""

import numpy as np


def oracle_columns(labels: np.ndarray, scaler: tuple[np.ndarray, np.ndarray]) -> np.ndarray:
    """Return float32 (tick, 2 * head) standardized truths followed by missing indicators."""
    mean, deviation = scaler
    is_missing = ~np.isfinite(labels)
    standardized = np.where(is_missing, 0.0, (labels - mean) / deviation)
    return np.concatenate((standardized, is_missing), axis=-1).astype(np.float32)


def donor_indices(episode_count: int, seed: int) -> np.ndarray:
    """Draw a seeded permutation of the training episode indices with no fixed points."""
    if episode_count < 2:
        raise ValueError("train.shuffled_labels needs at least two training episodes")
    generator = np.random.default_rng(seed)
    recipients = np.arange(episode_count)
    while True:
        donors = generator.permutation(episode_count)
        if np.all(donors != recipients):
            return donors


def donor_labels(
    labels: np.ndarray, mask: np.ndarray, receiver_length: int
) -> tuple[np.ndarray, np.ndarray]:
    """Fit donor float labels (tick, head) and bool mask (tick,) to the receiver's ticks."""
    overlap = min(len(labels), receiver_length)
    aligned_labels = np.full((receiver_length, labels.shape[1]), np.nan, dtype=np.float32)
    aligned_mask = np.zeros(receiver_length, dtype=bool)
    aligned_labels[:overlap] = labels[:overlap]
    aligned_mask[:overlap] = mask[:overlap]
    return aligned_labels, aligned_mask
