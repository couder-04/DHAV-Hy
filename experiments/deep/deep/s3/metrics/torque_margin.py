"""Nominal and lower-bound motor torque usage by joint group."""

import numpy as np
from numpy.typing import NDArray

JOINT_GROUPS = ("hipside", "thigh", "knee", "wheel")
MINIMUM_LIMIT_NM = 1e-3


def torque_ratio(torque_nm: NDArray, limits_nm: tuple[NDArray, NDArray]) -> NDArray:
    """Return the directional ratio for (16,) applied torque and motor limits."""
    lower_nm, upper_nm = limits_nm
    directional_nm = np.where(torque_nm >= 0, upper_nm, -lower_nm)
    return np.abs(torque_nm) / np.maximum(directional_nm, MINIMUM_LIMIT_NM)


def margin_metrics(trace: dict) -> dict:
    """Summarize (N, 16) torque ratios using any joint over 0.8 per group tick."""
    return {
        motor: {
            group: {
                "share_over_0_8": float(np.mean(np.any(values[:, index::4] > 0.8, axis=1))),
                "peak_ratio": float(np.max(values[:, index::4])),
            }
            for index, group in enumerate(JOINT_GROUPS)
        }
        for motor, values in (
            ("nominal", trace["nominal_torque_ratio"]),
            ("lower_bound", trace["lower_torque_ratio"]),
        )
    }
