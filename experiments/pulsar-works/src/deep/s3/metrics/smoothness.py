"""Joint and action smoothness of one phase, for the S3 acceleration and jerk budgets (D80-D82)."""

import numpy as np
from numpy.typing import NDArray

from deep.s3.metrics.gate import action_rms
from deep.s3.metrics.tracking import rms

# Policy order is (hip, thigh, knee, wheel) per leg FL, FR, RL, RR.
LEG_GROUP_INDICES = {"hip": [0, 4, 8, 12], "thigh": [1, 5, 9, 13], "knee": [2, 6, 10, 14]}
LEG_JOINT_INDICES = sorted(index for indices in LEG_GROUP_INDICES.values() for index in indices)
_GROUP_KEYS = (
    "joint_acceleration_rms_rad_s2",
    "joint_acceleration_peak_rad_s2",
    "joint_acceleration_peak_to_rms",
    "joint_jerk_rms_rad_s3",
)
SMOOTHNESS_KEYS = tuple(f"{key}_{group}" for group in LEG_GROUP_INDICES for key in _GROUP_KEYS) + (
    "joint_jerk_rms_rad_s3",
    "torque_rate_rms_nm_s",
    "action_rate_rms_per_s",
    "action_second_difference_rms",
)


def _group_values(acceleration_rad_s2: NDArray, jerk_rad_s3: NDArray, group: str) -> dict:
    indices = LEG_GROUP_INDICES[group]
    acceleration_rms = rms(acceleration_rad_s2[:, indices])
    acceleration_peak = float(np.abs(acceleration_rad_s2[:, indices]).max(initial=0.0))
    return {
        f"joint_acceleration_rms_rad_s2_{group}": acceleration_rms,
        f"joint_acceleration_peak_rad_s2_{group}": acceleration_peak,
        f"joint_acceleration_peak_to_rms_{group}": (
            acceleration_peak / acceleration_rms if acceleration_rms > 0 else 0.0
        ),
        f"joint_jerk_rms_rad_s3_{group}": rms(jerk_rad_s3[:, indices]),
    }


def smoothness_metrics(trace: dict[str, NDArray], period_s: float) -> dict[str, float]:
    """Summarize the smoothness of one phase's ticks.

    Differences are taken inside the phase only, so a step at a phase
    boundary is not counted. RMS and peaks run over ticks and joints.

    Parameters
    ----------
    trace
        ``joint_speed_rad_s`` and ``joint_torque_nm`` float (tick_count, 16)
        in rad/s and N m, ``sent_action`` float (tick_count, 16) in policy
        action units, all in policy joint order.
    period_s
        Policy tick period in seconds.

    Returns
    -------
    dict
        ``SMOOTHNESS_KEYS``: joint acceleration RMS (rad/s^2), peak and
        peak-to-RMS ratio, and joint jerk RMS (rad/s^3) per leg group
        (hip, thigh, knee) and over all 12 leg joints; leg torque rate RMS
        (N m/s); action rate RMS (units/s) and action second difference
        RMS (units per tick^2) over all 16 joints. Empty inputs give 0; the action
        values are None when the policy sent a non-finite action in the phase.
    """
    speed_rad_s = trace["joint_speed_rad_s"]
    acceleration_rad_s2 = np.diff(speed_rad_s, axis=0) / period_s
    jerk_rad_s3 = np.diff(speed_rad_s, n=2, axis=0) / period_s**2
    torque_rate_nm_s = np.diff(trace["joint_torque_nm"][:, LEG_JOINT_INDICES], axis=0) / period_s
    action_delta = np.diff(trace["sent_action"], axis=0)
    metrics = {}
    for group in LEG_GROUP_INDICES:
        metrics |= _group_values(acceleration_rad_s2, jerk_rad_s3, group)
    return metrics | {
        "joint_jerk_rms_rad_s3": rms(jerk_rad_s3[:, LEG_JOINT_INDICES]),
        "torque_rate_rms_nm_s": rms(torque_rate_nm_s),
        "action_rate_rms_per_s": action_rms(action_delta / period_s),
        "action_second_difference_rms": action_rms(np.diff(action_delta, axis=0)),
    }
