"""Shared masks and head ordering for Stage 2 scoring."""

from collections.abc import Mapping, Sequence

import numpy as np

Predictions = Mapping[str, np.ndarray]


def finite_rows(*values: np.ndarray) -> np.ndarray:
    """Return the rows where every aligned (sample_count,) vector is finite."""
    is_finite = np.ones(len(values[0]), bool)
    for vector in values:
        is_finite &= np.isfinite(vector)
    return is_finite


def heads_of_kind(head_kinds: Sequence[str], kind: str) -> list[int]:
    """Return label column positions in the model's order."""
    return [index for index, head_kind in enumerate(head_kinds) if head_kind == kind]
