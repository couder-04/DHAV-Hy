"""Command tracking, step response and braking metrics."""

import numpy as np
from numpy.typing import NDArray

from deep.s2.targets import WHEEL_NAMES


def rms(values: NDArray[np.floating]) -> float:
    """Return the scalar root mean square in the input units."""
    return float(np.sqrt(np.mean(np.square(values)))) if values.size else 0.0


def step_response(
    time_s: NDArray[np.floating],
    actual: NDArray[np.floating],
    start: float,
    target: float,
    band_fraction: float = 0.05,
) -> dict:
    """Measure an axis over a (N,) fixed-target window in seconds and axis units."""
    amplitude = target - start
    if not amplitude or not len(actual):
        return {"overshoot_pct": 0.0, "settling_s": 0.0, "settled": False}
    progress = (actual - start) / amplitude
    outside = np.flatnonzero(np.abs(progress - 1) > band_fraction)
    settled_index = int(outside[-1] + 1) if len(outside) else 0
    settled = settled_index < len(actual)
    return {
        "overshoot_pct": float(100 * max(0, np.max(progress) - 1)),
        "settling_s": float(time_s[min(settled_index, len(actual) - 1)] - time_s[0]),
        "settled": settled,
    }


def command_steps(trace: dict) -> list[dict]:
    """Measure abrupt changes followed by at least two ticks of constant command."""
    command, motion, time_s = trace["stick"], trace["motion"], trace["time_s"]
    steps = []
    for axis_index, axis in enumerate(("vx", "vy", "yaw_rate")):
        axis_command = command[:, axis_index]
        changes = np.flatnonzero(np.abs(np.diff(axis_command)) > 1e-8) + 1
        if not changes.size:
            continue
        windows = zip([0, *changes[:-1]], changes, [*changes[1:], len(time_s)], strict=True)
        for previous, start, stop in windows:
            if (previous and start - previous < 2) or stop - start < 2:
                continue
            steps.append(
                {
                    "axis": axis,
                    "phase": int(trace["phase"][start]),
                    "time_s": float(time_s[start]),
                    **step_response(
                        time_s[start:stop],
                        motion[start:stop, axis_index],
                        axis_command[start - 1],
                        axis_command[start],
                    ),
                }
            )
    return steps


def tracking_metrics(trace: dict, period_s: float, *, braking: bool = False) -> dict:
    """Summarize the selected ticks' motion, slip and optional braking performance."""
    motion = trace["motion"]
    speed_m_s = np.linalg.norm(motion[:, :2], axis=1)
    error = motion - trace["stick"]
    pure_forward = (np.abs(trace["stick"][:, 0]) > 0) & (trace["stick"][:, 2] == 0)
    metrics = {
        "top_speed_m_s": float(speed_m_s.max()),
        "mean_speed_m_s": float(speed_m_s.mean()),
        "vx_error_rms_m_s": rms(error[:, 0]),
        "vy_error_rms_m_s": rms(error[:, 1]),
        "yaw_rate_error_rms_rad_s": rms(error[:, 2]),
        "pure_vx_yaw_error_rms_rad_s": rms(error[pure_forward, 2]),
        "peak_slip_m_s": dict(zip(WHEEL_NAMES, np.abs(trace["slip_m_s"]).max(axis=0), strict=True)),
    }
    if braking:
        displacement_m = np.linalg.norm(np.diff(trace["position_m"][:, :2], axis=0), axis=1)
        acceleration_m_s2 = np.diff(motion[:, 0]) / period_s
        metrics.update(
            stop_distance_m=float(displacement_m.sum()),
            peak_deceleration_m_s2=float(max(0, *(-acceleration_m_s2))),
        )
    return metrics
