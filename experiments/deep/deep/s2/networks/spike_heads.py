"""Fit point masses on finite training labels in each head's physical units."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

SPIKE_TOLERANCE_FRACTION = 1e-6
CONSTANT_TOLERANCE = 1e-12
MINIMUM_LABEL_SD = 1e-6
AUTO_SPIKE_SHARE = 0.5


@dataclass(frozen=True)
class SpikeFit:
    """Training statistics for one Gaussian head with a point mass.

    The value, tolerance, mean and standard deviation use the head's
    physical units. The share is unitless and the position indexes the
    Gaussian outputs.
    """

    position: int
    value: float
    tolerance: float
    share: float
    off_spike_mean: float
    off_spike_sd: float


def fit_spike(
    labels: NDArray[np.floating], position: int, *, is_automatic: bool
) -> SpikeFit | None:
    """Fit a point mass from physical labels (training tick,) and their exact mode."""
    finite_labels = labels[np.isfinite(labels)].astype(np.float64)
    if finite_labels.size == 0:
        return None
    values, counts = np.unique(finite_labels, return_counts=True)
    spike_value = float(values[counts.argmax()])
    deviation = float(finite_labels.std()) if values.size > 1 else 0.0
    tolerance = SPIKE_TOLERANCE_FRACTION * deviation if deviation else CONSTANT_TOLERANCE
    is_at_spike = np.abs(finite_labels - spike_value) < tolerance
    share = float(is_at_spike.mean())
    if is_automatic and share < AUTO_SPIKE_SHARE:
        return None
    off_spike = finite_labels[~is_at_spike]
    gaussian_labels = off_spike if off_spike.size >= 2 else finite_labels
    return SpikeFit(
        position,
        spike_value,
        tolerance,
        share,
        float(gaussian_labels.mean()),
        max(float(gaussian_labels.std()), MINIMUM_LABEL_SD),
    )
