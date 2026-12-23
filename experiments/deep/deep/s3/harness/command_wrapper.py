"""Limit the scripted stick to the policy's deploy contract."""

from collections.abc import Sequence

import numpy as np
from numpy.typing import ArrayLike, NDArray

from deep.s3.harness.grid import Cell


def ramp(initial_value: float, target_value: float, rate: float, elapsed_s: float) -> float:
    """Move toward the target at rate per second without passing it."""
    difference = target_value - initial_value
    moved = min(abs(difference), rate * max(elapsed_s, 0))
    return initial_value + moved if difference >= 0 else initial_value - moved


def clip_stick(command: Sequence[float], lower: ArrayLike, upper: ArrayLike) -> NDArray[np.float64]:
    """Return an axis-wise clipped (vx, vy, yaw rate) stick of shape (3,)."""
    if not any(command):
        return np.zeros(3)
    return np.clip(command, lower, upper)


def out_of_range(cell: Cell, lower: Sequence[float], upper: Sequence[float]) -> bool:
    """Check every prescribed extremum. T8c targets the smaller of 6 and vx max."""
    return any(
        not low <= value <= high
        for value, low, high in zip(
            (cell.speed_m_s, 0.0, cell.yaw_rad_s), lower, upper, strict=True
        )
    ) or (cell.test == "T8a" and cell.reverse_target_m_s < lower[0])
