"""Phase-local derivatives and geometry statistics for the gate review."""

import numpy as np

from deep.s3.metrics.tracking import rms


def gate_derivatives(trace: dict, period_s: float) -> dict:
    """Compute episode-wide differences, each ending at its later tick."""
    jerk_m_s3 = np.diff(trace["position_m"], n=3, axis=0) / period_s**3
    action_delta = np.diff(trace["sent_action"], axis=0)
    return {
        "jerk_rms_m_s3": np.linalg.norm(jerk_m_s3, axis=1),
        "action_rate_rms_per_s": action_delta / period_s,
        "action_second_difference_rms": np.diff(action_delta, axis=0),
        "joint_acceleration_rms_rad_s2": np.diff(trace["joint_speed_rad_s"], axis=0) / period_s,
    }


ACTION_DERIVATIVE_KEYS = ("action_rate_rms_per_s", "action_second_difference_rms")


def non_finite_action_ticks(sent_action: np.ndarray) -> int:
    """Return how many ticks of float (tick_count, 16) actions hold a NaN or inf."""
    return int((~np.isfinite(sent_action)).any(axis=1).sum()) if sent_action.size else 0


def action_rms(values: np.ndarray) -> float | None:
    """RMS of action differences; None when the policy sent non-finite actions (kept visible)."""
    return rms(values) if np.isfinite(values).all() else None


def gate_metrics(
    trace: dict, period_s: float, stance_clearance_m: float, *, derivatives: dict | None = None
) -> dict:
    """Summarize (tick_count,) samples and (tick_count, channel_count) channels."""
    moving = np.linalg.norm(trace["motion"][:, :2], axis=1) > 0.2
    heights_m = trace["base_clearance_m"][moving]
    height_errors_m = np.abs(heights_m - stance_clearance_m)
    if derivatives is None:
        derivatives = gate_derivatives(trace, period_s)
    metrics = {
        **{
            name: action_rms(values) if name in ACTION_DERIVATIVE_KEYS else rms(values)
            for name, values in derivatives.items()
        },
        "moving_height_error_mean_m": float(height_errors_m.mean()) if heights_m.size else 0.0,
        "moving_height_error_max_m": float(height_errors_m.max(initial=0)),
        "moving_height_std_m": float(heights_m.std()) if heights_m.size else 0.0,
        "moving_height_ticks": int(heights_m.size),
        "max_abs_roll_rad": float(np.abs(trace["rpy_rad"][:, 0]).max()),
        "max_abs_pitch_rad": float(np.abs(trace["rpy_rad"][:, 1]).max()),
        "peak_pitch_rate_rad_s": float(np.abs(trace["body_rate_rad_s"][:, 1]).max()),
        "min_front_body_clearance_m": float(trace["front_clearance_m"].min()),
        "mean_abs_hipside_rad": float(np.abs(trace["joint_position_rad"][:, ::4]).mean()),
        "min_front_wheel_minus_com_m": float(trace["front_wheel_minus_com_m"].min()),
        "min_leg_wheel_pair_m": float(trace["pair_distance_m"].min()),
    }
    # Added only when it happens, so finite episodes keep their old record (c787840 sends NaN
    # actions at standstill after a low-grip brake: job C pilot, 1 Dec 2026).
    bad_ticks = non_finite_action_ticks(trace["sent_action"])
    if bad_ticks:
        metrics["non_finite_action_ticks"] = bad_ticks
    return metrics
