"""Low-tail reliability of p_fall on held-out rows (D39 fix 3: calibration at 1 %, not AUC)."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray


@dataclass(frozen=True)
class ReliabilityBin:
    """One probability bin [lower, upper): row count, mean prediction, observed rate."""

    lower: float
    upper: float
    row_count: int
    mean_predicted: float
    observed_rate: float


@dataclass(frozen=True)
class ReliabilityReport:
    """Bins, expected calibration error over all rows, and the counts behind it."""

    bins: tuple[ReliabilityBin, ...]
    expected_calibration_error: float
    row_count: int
    event_count: int


def reliability_report(
    predicted: ArrayLike, label: ArrayLike, bin_edges: ArrayLike
) -> ReliabilityReport:
    """Bin predictions by ``bin_edges`` and compare with the observed event rate.

    Parameters
    ----------
    predicted : (n,) p_fall in [0, 1].
    label : (n,) 0 / 1 unsafe event; NaN rows are dropped.
    bin_edges : increasing edges from 0 to 1; dense near 0 for the low tail
        (for example 0, 0.001, 0.01, 0.05, 1). The last bin includes 1.

    Returns
    -------
    ReliabilityReport
        Empty bins report NaN means. ECE = sum_b (n_b / n) |mean_b - rate_b|.
    """
    predicted = np.asarray(predicted, dtype=np.float64)
    label = np.asarray(label, dtype=np.float64)
    edges = np.asarray(bin_edges, dtype=np.float64)
    if edges[0] != 0 or edges[-1] != 1 or np.any(np.diff(edges) <= 0):
        raise ValueError("bin_edges must rise strictly from 0 to 1")
    has_label = np.isfinite(label)
    predicted, label = predicted[has_label], label[has_label]
    if not np.isfinite(predicted).all():
        raise ValueError("predictions with a finite label must be finite")
    bin_index = np.clip(np.searchsorted(edges, predicted, side="right") - 1, 0, len(edges) - 2)
    bins: list[ReliabilityBin] = []
    calibration_error = 0.0 if len(label) else float("nan")
    for index in range(len(edges) - 1):
        in_bin: NDArray[np.bool_] = bin_index == index
        count = int(in_bin.sum())
        mean_predicted = float(predicted[in_bin].mean()) if count else float("nan")
        observed_rate = float(label[in_bin].mean()) if count else float("nan")
        if count:
            calibration_error += count / len(label) * abs(mean_predicted - observed_rate)
        bins.append(
            ReliabilityBin(
                float(edges[index]), float(edges[index + 1]), count, mean_predicted, observed_rate
            )
        )
    return ReliabilityReport(tuple(bins), calibration_error, int(len(label)), int(label.sum()))
