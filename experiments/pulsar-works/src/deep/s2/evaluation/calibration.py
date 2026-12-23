"""Calibration of standardized Gaussian prediction errors."""

from collections.abc import Sequence

import numpy as np
from scipy import stats


def calibration_curve(
    standardized_errors: np.ndarray,
    levels: Sequence[float] = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9),
) -> dict[str, float]:
    """Return coverage by nominal level for unitless floating residuals."""
    return {
        f"{level:.1f}": float(
            np.mean(np.abs(standardized_errors) <= stats.norm.ppf(0.5 + level / 2))
        )
        for level in levels
    }


def kl_hist_vs_normal(
    standardized_errors: np.ndarray, bin_count: int = 40, limit: float = 6.0
) -> float:
    """Measure histogram KL in nats against the truncated standard normal."""
    standardized_errors = np.clip(standardized_errors, -limit, limit)
    counts, edges = np.histogram(standardized_errors, bins=bin_count, range=(-limit, limit))
    observed_mass = counts / max(counts.sum(), 1)
    normal_mass = np.diff(stats.norm.cdf(edges))
    normal_mass = normal_mass / normal_mass.sum()
    has_observations = observed_mass > 0
    return float(
        np.sum(
            observed_mass[has_observations]
            * np.log(
                observed_mass[has_observations] / np.maximum(normal_mass[has_observations], 1e-12)
            )
        )
    )
