"""Data, fit settings and probability calibration shared by the classical rivals."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np

LAMBDAS = (1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0, 1000.0)
CROSS_FOLDS = 5
SIGMA_MIN = 1e-9


@dataclass(frozen=True)
class RivalDataset:
    """Training and validation features, labels and validation episode IDs.

    Features and labels are floating (row_count, feature_count) and
    (row_count, head_count) arrays, respectively. Labels are in target
    units or binary. The optional (validation_count,) IDs are integers.
    """

    train_features: np.ndarray
    train_labels: np.ndarray
    validation_features: np.ndarray
    validation_labels: np.ndarray
    validation_episode_ids: np.ndarray | None = None


@dataclass(frozen=True)
class RivalFitOptions:
    """Limits and seed for deterministic training-row selection."""

    max_rows: int | None = None
    seed: int = 0

    @classmethod
    def from_dict(cls, settings: Mapping[str, int | None]) -> "RivalFitOptions":
        """Read the original max_n and seed names."""
        seed = settings.get("seed", 0)
        return cls(max_rows=settings.get("max_n"), seed=0 if seed is None else seed)

    def to_dict(self) -> dict[str, int | None]:
        """Serialize options with their original names."""
        return {"max_n": self.max_rows, "seed": self.seed}


def sample_training_rows(
    data: RivalDataset, options: RivalFitOptions, default_max_rows: int
) -> tuple[np.ndarray, np.ndarray]:
    """Return aligned floating features and labels, with the model's row cap."""
    features, labels = data.train_features, data.train_labels
    max_rows = default_max_rows if options.max_rows is None else options.max_rows
    rng = np.random.default_rng(options.seed)
    if len(features) > max_rows:
        rows = rng.choice(len(features), max_rows, replace=False)
        features, labels = features[rows], labels[rows]
    return features, labels


def balance_log_w(positive_rate: float) -> float:
    """Return the log weight applied to positives by a class-balanced fit."""
    positive_rate = float(np.clip(positive_rate, 1e-6, 1 - 1e-6))
    return float(np.log((1 - positive_rate) / positive_rate))


def honest(probabilities: np.ndarray, log_weight: float) -> np.ndarray:
    """Undo class balancing on unitless floating probabilities of arbitrary shape."""
    probabilities = np.clip(probabilities, 1e-12, 1 - 1e-12)
    return 1 / (
        1
        + np.exp(-np.clip(np.log(probabilities) - np.log(1 - probabilities) - log_weight, -30, 30))
    )


def head_indices(kinds: Sequence[str], kind: str) -> list[int]:
    """Select columns in their original head order."""
    return [index for index, head_kind in enumerate(kinds) if head_kind == kind]


class ConstantSpread:
    """One training-residual spread for a head with no validation labels."""

    def __init__(self, spread: float) -> None:
        self.spread = max(spread, SIGMA_MIN)

    def predict(self, features: np.ndarray) -> np.ndarray:
        """Broadcast the spread in target units to each feature row."""
        return np.full(len(features), self.spread)
