"""Motion and stance deviation over each contiguous zero-command window."""

import numpy as np
from numpy.typing import NDArray

from deep.s3.metrics.torque_margin import JOINT_GROUPS
from deep.s3.metrics.tracking import rms


def standstill_metrics(trace: dict, stance_rad: NDArray, period_s: float) -> list[dict]:
    """Summarize zero-stick spans, separating adjacent spans with different phase tags."""
    zero_indices = np.flatnonzero(np.all(trace["stick"] == 0, axis=1))
    if not len(zero_indices):
        return []
    phases = trace["phase"][zero_indices]
    cuts = np.flatnonzero((np.diff(zero_indices) != 1) | (np.diff(phases) != 0)) + 1
    windows = []
    for indices in np.split(zero_indices, cuts):
        position_m = trace["position_m"][indices, :2]
        heading_rad = np.unwrap(trace["rpy_rad"][indices, 2])
        deviation_rad = trace["joint_position_rad"][indices] - stance_rad
        windows.append(
            {
                "phase": int(trace["phase"][indices[0]]),
                "start_s": float(trace["time_s"][indices[0]]),
                "duration_s": len(indices) * period_s,
                "position_drift_m": float(np.linalg.norm(position_m[-1] - position_m[0])),
                "heading_drift_rad": float(abs(heading_rad[-1] - heading_rad[0])),
                "fall": bool(trace["fall"][indices].any()),
                "leg_hit": bool(trace["leg_hit"][indices].any()),
                "joint_deviation": {
                    group: {
                        "rms_rad": rms(deviation_rad[:, index::4]),
                        "max_rad": float(np.abs(deviation_rad[:, index::4]).max()),
                    }
                    for index, group in enumerate(JOINT_GROUPS)
                },
            }
        )
    return windows
