"""Per-run wheel speed, kinematics, torque saturation, 100 m dash and launch/brake metrics."""

import numpy as np
from numpy.typing import NDArray

from deep.s1.frame_layout import WHEEL_JOINTS
from deep.s3.harness.run_options import LEG_INDICES, OFFICIAL_WHEEL_TARGET_CLIP_RAD_S
from deep.s3.harness.timeline import Phase
from deep.s4.battery.config import DASH_DISTANCE_M, WHEEL_RADIUS_M, WheelCapModel
from deep.s4.battery.scenarios import Scenario

WHEEL_NAMES = ("fl", "fr", "rl", "rr")
WHEEL_STALL_TORQUE_NM = 14.0  # Official DC wheel motor stall torque (N*m)
TORQUE_SAT_RATIO = 0.95
SUSTAINED_PEAK_WINDOW_S = 0.5
STOP_SPEED_THRESHOLD_M_S = 0.2


def wheel_velocities_rad_s(trace: dict) -> NDArray[np.float64] | None:
    """Return ground-truth wheel speeds of shape ``(tick_count, 4)`` in rad/s, or None."""
    if "wheel_vel_rad_s" in trace:
        values = np.asarray(trace["wheel_vel_rad_s"], dtype=np.float64)
        return values if values.size else None
    joint_speed = trace.get("joint_speed_rad_s")
    if joint_speed is None:
        return None
    values = np.asarray(joint_speed, dtype=np.float64)
    return values[:, WHEEL_JOINTS] if values.size else None


def wheel_torques_nm(trace: dict) -> NDArray[np.float64] | None:
    """Return wheel joint torques of shape ``(tick_count, 4)`` in N*m, or None."""
    if "wheel_torque_nm" in trace:
        values = np.asarray(trace["wheel_torque_nm"], dtype=np.float64)
        return values if values.size else None
    joint_torque = trace.get("joint_torque_nm")
    if joint_torque is None:
        return None
    values = np.asarray(joint_torque, dtype=np.float64)
    return values[:, WHEEL_JOINTS] if values.size else None


def _finite_float(value: object) -> float | None:
    if value is None:
        return None
    number = float(value)
    return number if np.isfinite(number) else None


def _max_optional(first: float | None, second: float | None) -> float | None:
    candidates = [value for value in (first, second) if value is not None]
    return max(candidates) if candidates else None


def _phase_label(phase_value: object) -> str:
    try:
        return Phase(int(phase_value)).name
    except (TypeError, ValueError):
        return str(phase_value)


def sustained_peak_vx_m_s(
    time_s: NDArray[np.floating],
    vx_m_s: NDArray[np.floating],
    window_s: float = SUSTAINED_PEAK_WINDOW_S,
) -> float | None:
    """Return the maximum rolling mean of ``vx_m_s`` over ``window_s`` seconds (m/s)."""
    if not vx_m_s.size:
        return None
    if vx_m_s.size < 2:
        return float(vx_m_s[0])
    dt_s = float(np.median(np.diff(time_s)))
    step_count = max(1, int(round(window_s / dt_s))) if dt_s > 0.0 else 1
    if step_count >= vx_m_s.size:
        return float(np.mean(vx_m_s))
    kernel = np.ones(step_count, dtype=np.float64) / step_count
    rolling_m_s = np.convolve(np.asarray(vx_m_s, dtype=np.float64), kernel, mode="valid")
    return float(rolling_m_s.max())


def motor_driven_peak_rad_s(
    wheel_vel_rad_s: NDArray[np.float64], wheel_torque_nm: NDArray[np.float64] | None
) -> float | None:
    """Return max ``|w|`` (rad/s) where motor torque and speed have strictly the same sign."""
    if wheel_torque_nm is None or not wheel_vel_rad_s.size:
        return None
    is_driving = (wheel_vel_rad_s * wheel_torque_nm) > 0.0
    return float(np.abs(wheel_vel_rad_s)[is_driving].max()) if is_driving.any() else 0.0


def wheel_speed_columns(  # noqa: PLR0913
    row: dict,
    trace: dict,
    mask: NDArray[np.bool_],
    *,
    cap_rad_s: float | None,
    cap_model: WheelCapModel,
    near_margin_rad_s: float,
) -> dict:
    """Compute whole-episode actual and motor-driven wheel peaks plus settled-window cap metrics."""
    wheel_vel = wheel_velocities_rad_s(trace)
    wheel_torque = wheel_torques_nm(trace)
    physics_peak = _finite_float(
        row.get("physics_peak_wheel_speed_rad_s", row.get("peak_wheel_speed_rad_s"))
    )
    physics_driven = _finite_float(
        row.get(
            "physics_peak_motor_driven_wheel_speed_rad_s",
            row.get("peak_motor_driven_wheel_speed_rad_s"),
        )
    )
    if wheel_vel is None:
        return {
            "wheel_speed_cap_rad_s": cap_rad_s,
            "wheel_cap_model": cap_model,
            "peak_wheel_speed_rad_s": physics_peak,
            "trace_peak_wheel_speed_rad_s": None,
            "physics_peak_wheel_speed_rad_s": physics_peak,
            "peak_motor_driven_wheel_speed_rad_s": physics_driven,
            "physics_peak_motor_driven_wheel_speed_rad_s": physics_driven,
        }
    abs_vel = np.abs(wheel_vel)
    peak_per_wheel = abs_vel.max(axis=0)
    trace_peak = float(peak_per_wheel.max())
    effective_peak = _max_optional(trace_peak, physics_peak)
    trace_driven = motor_driven_peak_rad_s(wheel_vel, wheel_torque)
    effective_driven = _max_optional(trace_driven, physics_driven)
    peak_tick = int(np.argmax(abs_vel.max(axis=1)))
    result: dict = {
        "wheel_speed_cap_rad_s": cap_rad_s,
        "wheel_cap_model": cap_model,
        "peak_wheel_speed_rad_s": effective_peak,
        "trace_peak_wheel_speed_rad_s": trace_peak,
        "physics_peak_wheel_speed_rad_s": physics_peak,
        "peak_motor_driven_wheel_speed_rad_s": effective_driven,
        "physics_peak_motor_driven_wheel_speed_rad_s": physics_driven,
        "peak_wheel_speed_time_s": float(trace["time_s"][peak_tick]),
        "peak_wheel_speed_phase": _phase_label(trace["phase"][peak_tick]),
        **{
            f"peak_wheel_speed_{name}_rad_s": float(peak_per_wheel[index])
            for index, name in enumerate(WHEEL_NAMES)
        },
    }
    if cap_rad_s is not None and effective_peak is not None:
        result["wheel_over_cap_margin_rad_s"] = effective_peak - cap_rad_s
        result["wheel_motor_driven_over_cap_margin_rad_s"] = (
            None if effective_driven is None else effective_driven - cap_rad_s
        )
        result["wheel_over_cap_ticks"] = int(np.count_nonzero(abs_vel.max(axis=1) > cap_rad_s))
    if mask.any():
        window_abs = abs_vel[mask]
        mean_per_wheel = window_abs.mean(axis=0)
        result |= {
            "mean_wheel_speed_rad_s": float(window_abs.mean()),
            "wheel_speed_asymmetry_rad_s": float(mean_per_wheel.max() - mean_per_wheel.min()),
            **{
                f"mean_wheel_speed_{name}_rad_s": float(mean_per_wheel[index])
                for index, name in enumerate(WHEEL_NAMES)
            },
        }
        if cap_rad_s is not None:
            threshold = cap_rad_s - near_margin_rad_s
            result["wheel_at_cap_fraction"] = float((window_abs.max(axis=1) >= threshold).mean())
            result["wheel_all_at_cap_fraction"] = float(
                (window_abs.mean(axis=1) >= threshold).mean()
            )
    return result


def wheel_kinematics_columns(trace: dict, mask: NDArray[np.bool_]) -> dict:
    """Compute wheel rolling speed, slip and leg-skate share on the settled test window."""
    keys = (
        "wheel_rolling_speed_mean_m_s",
        "leg_skate_speed_mean_m_s",
        "leg_skate_speed_peak_m_s",
        "leg_skate_share",
        "wheel_slip_rms_m_s",
        "wheel_spinout_mean_m_s",
        "wheel_slip_ratio_mean",
    )
    wheel_vel = wheel_velocities_rad_s(trace)
    if wheel_vel is None or not mask.any():
        return dict.fromkeys(keys, None)
    vx_m_s = np.asarray(trace["motion"][mask, 0], dtype=np.float64)
    wheel_roll_m_s = wheel_vel[mask] * WHEEL_RADIUS_M
    mean_roll_m_s = wheel_roll_m_s.mean(axis=1)
    skate_m_s = vx_m_s - mean_roll_m_s
    slip_m_s = wheel_roll_m_s - vx_m_s[:, None]
    direction = np.where(vx_m_s >= 0.0, 1.0, -1.0)[:, None]
    spinout_m_s = np.maximum(0.0, direction * slip_m_s)
    denom_m_s = np.maximum(np.maximum(np.abs(wheel_roll_m_s), np.abs(vx_m_s[:, None])), 0.5)
    mean_vx_m_s = float(vx_m_s.mean())
    return {
        "wheel_rolling_speed_mean_m_s": float(mean_roll_m_s.mean()),
        "leg_skate_speed_mean_m_s": float(skate_m_s.mean()),
        "leg_skate_speed_peak_m_s": float(skate_m_s.max()),
        "leg_skate_share": float(skate_m_s.mean() / mean_vx_m_s) if mean_vx_m_s >= 0.5 else None,
        "wheel_slip_rms_m_s": float(np.sqrt(np.mean(slip_m_s**2))),
        "wheel_spinout_mean_m_s": float(spinout_m_s.mean()),
        "wheel_slip_ratio_mean": float(np.mean(np.abs(slip_m_s) / denom_m_s)),
    }


def torque_saturation_columns(
    trace: dict,
    mask: NDArray[np.bool_],
    *,
    cap_rad_s: float | None,
    cap_model: WheelCapModel,
) -> dict:
    """Compute settled-window wheel and leg torque saturation diagnostics."""
    keys = (
        "wheel_torque_sat_fraction",
        "wheel_cutoff_fraction",
        "wheel_torque_rms_nm",
        "wheel_torque_peak_nm",
        "leg_torque_sat_fraction",
    )
    wheel_vel = wheel_velocities_rad_s(trace)
    wheel_torque = wheel_torques_nm(trace)
    if wheel_vel is None or wheel_torque is None or not mask.any():
        return dict.fromkeys(keys, None)
    abs_vel = np.abs(wheel_vel[mask])
    abs_torque = np.abs(wheel_torque[mask])
    line_limit = (
        cap_rad_s
        if cap_rad_s is not None and cap_model == "torque_line"
        else OFFICIAL_WHEEL_TARGET_CLIP_RAD_S
    )
    available_nm = np.maximum(0.0, WHEEL_STALL_TORQUE_NM * (1.0 - abs_vel / line_limit))
    if cap_rad_s is not None and cap_model == "clip":
        available_nm = np.where(abs_vel >= cap_rad_s, 0.0, available_nm)
    is_saturated = (available_nm > 0.0) & (abs_torque >= TORQUE_SAT_RATIO * available_nm)
    cutoff_fraction = float((abs_vel >= cap_rad_s).mean()) if cap_rad_s is not None else 0.0
    leg_ratio = trace.get("nominal_torque_ratio")
    leg_sat = (
        float(
            (
                np.abs(np.asarray(leg_ratio, dtype=np.float64)[mask][:, LEG_INDICES])
                >= TORQUE_SAT_RATIO
            ).mean()
        )
        if leg_ratio is not None and np.asarray(leg_ratio).size
        else None
    )
    return {
        "wheel_torque_sat_fraction": float(is_saturated.mean()),
        "wheel_cutoff_fraction": cutoff_fraction,
        "wheel_torque_rms_nm": float(np.sqrt(np.mean(abs_torque**2))),
        "wheel_torque_peak_nm": float(abs_torque.max()),
        "leg_torque_sat_fraction": leg_sat,
    }


def dash_100m_columns(trace: dict, test_start_s: float | None, duration_s: float) -> dict:
    """Compute distance covered, measured 100 m time and projected 100 m time in Phase.TEST."""
    empty = {"distance_covered_m": None, "time_to_100m_s": None, "projected_100m_time_s": None}
    if test_start_s is None:
        return empty
    time_s = np.asarray(trace["time_s"], dtype=np.float64)
    in_test = (
        (trace["phase"] == Phase.TEST)
        & (time_s >= test_start_s - 1e-9)
        & (time_s <= test_start_s + duration_s + 1e-9)
    )
    if np.count_nonzero(in_test) < 2:
        return empty
    t_test = time_s[in_test]
    vx_test = np.asarray(trace["motion"][in_test, 0], dtype=np.float64)
    dt_s = np.diff(t_test)
    incremental_m = 0.5 * (vx_test[:-1] + vx_test[1:]) * dt_s
    distance_m = np.concatenate(([0.0], np.cumsum(incremental_m)))
    total_m = float(distance_m[-1])
    elapsed_s = float(t_test[-1] - t_test[0])
    crossed = np.flatnonzero(distance_m >= DASH_DISTANCE_M)
    if crossed.size:
        index = int(crossed[0])
        if index == 0:
            time_to_100m_s = 0.0
        else:
            prev_m, curr_m = distance_m[index - 1], distance_m[index]
            frac = (DASH_DISTANCE_M - prev_m) / max(curr_m - prev_m, 1e-12)
            time_to_100m_s = float((t_test[index - 1] - t_test[0]) + frac * dt_s[index - 1])
        return {
            "distance_covered_m": total_m,
            "time_to_100m_s": time_to_100m_s,
            "projected_100m_time_s": time_to_100m_s,
        }
    mean_vx_m_s = float(vx_test.mean())
    projected_s = (
        elapsed_s + (DASH_DISTANCE_M - total_m) / mean_vx_m_s if mean_vx_m_s > 0.0 else None
    )
    return {
        "distance_covered_m": total_m,
        "time_to_100m_s": None,
        "projected_100m_time_s": projected_s,
    }


def launch_brake_columns(trace: dict, scenario: Scenario, test_start_s: float | None) -> dict:
    """Compute launch time-to-90%-speed, braking distance/time and segment wheel speed peaks."""
    empty = dict.fromkeys(
        (
            "time_to_90pct_vx_s",
            "stopping_distance_m",
            "stopping_time_s",
            "launch_peak_wheel_speed_rad_s",
            "brake_peak_wheel_speed_rad_s",
        ),
        None,
    )
    if test_start_s is None or len(scenario.segments) < 2:
        return empty
    time_s = np.asarray(trace["time_s"], dtype=np.float64)
    vx_m_s = np.asarray(trace["motion"][:, 0], dtype=np.float64)
    wheel_vel = wheel_velocities_rad_s(trace)
    launch_peaks, brake_peaks = [], []
    time_to_90pct_s, stopping_time_s, stopping_distance_m = None, None, None
    seg_start_s = test_start_s
    for index, segment in enumerate(scenario.segments):
        seg_end_s = seg_start_s + segment.duration_s
        in_seg = (
            (trace["phase"] == Phase.TEST)
            & (time_s >= seg_start_s - 1e-9)
            & (time_s < seg_end_s - 1e-9)
        )
        if in_seg.any():
            if wheel_vel is not None:
                peak = float(np.abs(wheel_vel[in_seg]).max())
                (launch_peaks if segment.vx_m_s > 0.0 else brake_peaks).append(peak)
            t_seg, vx_seg = time_s[in_seg], vx_m_s[in_seg]
            if index == 0 and segment.vx_m_s > 0.0:
                tail = vx_seg[t_seg >= seg_start_s + 0.5 * segment.duration_s - 1e-9]
                steady_vx = float(tail.mean()) if tail.size else float(vx_seg.mean())
                if steady_vx > 0.0:
                    reached = np.flatnonzero(vx_seg >= 0.9 * steady_vx)
                    time_to_90pct_s = (
                        float(t_seg[reached[0]] - seg_start_s) if reached.size else None
                    )
            if index == 1 and segment.vx_m_s == 0.0:
                stopped = np.flatnonzero(np.abs(vx_seg) < STOP_SPEED_THRESHOLD_M_S)
                stop_idx = int(stopped[0]) if stopped.size else len(t_seg) - 1
                stopping_time_s = float(t_seg[stop_idx] - seg_start_s) if stopped.size else None
                if stop_idx > 0:
                    dt_s = np.diff(t_seg[: stop_idx + 1])
                    pos_vx = np.maximum(0.0, vx_seg[: stop_idx + 1])
                    stopping_distance_m = float(np.sum(0.5 * (pos_vx[:-1] + pos_vx[1:]) * dt_s))
                else:
                    stopping_distance_m = 0.0
        seg_start_s = seg_end_s
    return {
        "time_to_90pct_vx_s": time_to_90pct_s,
        "stopping_distance_m": stopping_distance_m,
        "stopping_time_s": stopping_time_s,
        "launch_peak_wheel_speed_rad_s": max(launch_peaks) if launch_peaks else None,
        "brake_peak_wheel_speed_rad_s": max(brake_peaks) if brake_peaks else None,
    }
