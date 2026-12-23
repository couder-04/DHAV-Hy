"""Reduce one battery episode (S3 row + trace) to the run record the battery reports."""

from dataclasses import dataclass, replace

import numpy as np
from numpy.typing import NDArray

from deep.s3.harness.timeline import Phase
from deep.s3.metrics.tracking import rms
from deep.s4.battery.config import (
    LONG_RUN_SCORE_WINDOW_S,
    WHEEL_CAP_NEAR_MARGIN_RAD_S,
    WHEEL_CAP_SET,
    OrganiserFallRule,
    WheelCapModel,
    band_label,
)
from deep.s4.battery.scenarios import ORGANISER_SET, Scenario
from deep.s4.battery.wheel_cap_metrics import (
    dash_100m_columns,
    launch_brake_columns,
    motor_driven_peak_rad_s,
    sustained_peak_vx_m_s,
    torque_saturation_columns,
    wheel_kinematics_columns,
    wheel_speed_columns,
    wheel_torques_nm,
    wheel_velocities_rad_s,
)

# Test-phase S3 gate / effort values copied into the record so floors can name them.
COPIED_TEST_METRICS = {
    "jerk_rms_m_s3": ("gate", "jerk_rms_m_s3"),
    "joint_acceleration_rms_rad_s2": ("gate", "joint_acceleration_rms_rad_s2"),
    "action_rate_rms_per_s": ("gate", "action_rate_rms_per_s"),
    "cot": ("effort", "cot"),
}


@dataclass(frozen=True, kw_only=True)
class RunRules:
    """Fall tilt limit (rad), speed window skip (s), near-miss clearance (m) and wheel cap."""

    tilt_limit_rad: float
    speed_window_skip_s: float
    near_miss_clearance_m: float
    measure_each_segment: bool = True
    organiser_fall: OrganiserFallRule | None = None
    wheel_speed_cap_rad_s: float | None = None
    wheel_cap_model: WheelCapModel = "target_clip"
    wheel_near_cap_margin_rad_s: float = WHEEL_CAP_NEAR_MARGIN_RAD_S


def tilt_rad(rpy_rad: NDArray[np.floating]) -> NDArray[np.float64]:
    """Return the (tick_count,) body tilt (rad) from (tick_count, 3) roll, pitch, yaw."""
    cosine = np.cos(rpy_rad[:, 0]) * np.cos(rpy_rad[:, 1])
    return np.arccos(np.clip(cosine, -1.0, 1.0))


def _fall_columns(trace: dict, rules: RunRules, test_start_s: float | None) -> dict:
    tilt = tilt_rad(trace["rpy_rad"])
    beyond = np.flatnonzero(tilt > rules.tilt_limit_rad)
    fall_s = float(trace["time_s"][beyond[0]]) if beyond.size else None
    return {
        "fell": fall_s is not None,
        "fall_time_s": fall_s,
        "fall_time_after_command_s": (
            None if fall_s is None or test_start_s is None else fall_s - test_start_s
        ),
        "max_tilt_deg": float(np.degrees(tilt.max())) if tilt.size else None,
    }


def organiser_fall_columns(
    trace: dict, rule: OrganiserFallRule, window_s: tuple[float, float]
) -> dict:
    """Return the public evaluator's fall verdict over one command window (D109 Q28)."""
    start_s, end_s = window_s
    time_s = trace["time_s"]
    in_run = (time_s >= start_s - 1e-9) & (time_s < end_s)
    settled = in_run & (time_s >= start_s + rule.discard_s - 1e-9)
    gravity_down = np.cos(trace["rpy_rad"][:, 0]) * np.cos(trace["rpy_rad"][:, 1])
    upright = gravity_down[in_run] > rule.upright_gravity_z
    upright_fraction = float(upright.mean()) if upright.size else 0.0
    heights_m = np.asarray(trace["position_m"])[settled, 2]
    height_mean_m = float(heights_m.mean()) if heights_m.size else None
    is_low = height_mean_m is None or height_mean_m < rule.mean_height_min_m
    return {
        "upright_fraction": upright_fraction,
        "height_mean_m": height_mean_m,
        "organiser_fell": bool(upright_fraction < rule.upright_fraction_min or is_low),
    }


def _event_columns(row: dict, trace: dict) -> dict:
    events = row.get("events", [])
    return {
        "harness_fall_events": sum(event["kind"] == "fall" for event in events),
        "leg_hit_events": sum(event["kind"] == "leg_hit" for event in events),
        "leg_hit_ticks": int(np.count_nonzero(trace["leg_hit"])),
        "leg_hit_pairs": sorted(
            {pair for event in events if event["kind"] == "leg_hit" for pair in event["pairs"]}
        ),
    }


def _self_contact_columns(row: dict, rules: RunRules) -> dict:
    metrics = row.get("self_contact_metrics")
    if metrics is None:
        raise ValueError("battery runs need self-contact recording (--self-contact)")
    clearance_m = metrics["min_clearance_m"]
    has_contact = metrics["self_contact_ticks"] > 0
    return {
        "self_contact_ticks": metrics["self_contact_ticks"],
        "self_contact_max_force_n": metrics["max_normal_force_n"],
        "self_contact_pairs": sorted(metrics["pair_ticks"]),
        "min_self_clearance_m": clearance_m,
        "min_self_clearance_pair": metrics["min_clearance_pair"],
        "is_near_miss": (
            not has_contact
            and clearance_m is not None
            and clearance_m < rules.near_miss_clearance_m
        ),
    }


def speed_window(trace: dict, rules: RunRules, window_s: tuple[float, float]) -> NDArray[np.bool_]:
    """Return the (tick_count,) test-phase mask from ``start + skip`` to ``end`` seconds."""
    start_s, end_s = window_s
    time_s = trace["time_s"]
    is_test = trace["phase"] == Phase.TEST
    return is_test & (time_s >= start_s + rules.speed_window_skip_s - 1e-9) & (time_s < end_s)


def _speed_columns(trace: dict, mask: NDArray[np.bool_]) -> dict:
    vx_m_s = trace["motion"][mask, 0]
    if not vx_m_s.size:
        return dict.fromkeys(
            (
                "peak_vx_m_s",
                "mean_vx_m_s",
                "sustained_peak_vx_m_s",
                "vx_error_rms_m_s",
                "applied_vx_m_s",
                "vy_error_rms_m_s",
                "yaw_error_rms_rad_s",
                "mean_vy_m_s",
            ),
            None,
        ) | {"window_ticks": 0}
    vy_m_s = trace["motion"][mask, 1]
    yaw_rad_s = trace["motion"][mask, 2]
    return {
        "window_ticks": int(vx_m_s.size),
        "peak_vx_m_s": float(vx_m_s.max()),
        "mean_vx_m_s": float(vx_m_s.mean()),
        "sustained_peak_vx_m_s": sustained_peak_vx_m_s(trace["time_s"][mask], vx_m_s),
        "vx_error_rms_m_s": rms(vx_m_s - trace["stick"][mask, 0]),
        "applied_vx_m_s": float(trace["stick"][mask, 0].mean()),
        "vy_error_rms_m_s": rms(vy_m_s - trace["stick"][mask, 1]),
        "yaw_error_rms_rad_s": rms(yaw_rad_s - trace["stick"][mask, 2]),
        "mean_vy_m_s": float(vy_m_s.mean()),
    }


def _slide_back_columns(trace: dict, mask: NDArray[np.bool_]) -> dict:
    vx_m_s = trace["motion"][mask, 0]
    if not vx_m_s.size:
        return {"slide_back_mean_m_s": None, "slide_back_peak_m_s": None}
    return {
        "slide_back_mean_m_s": float(max(0.0, -vx_m_s.mean())),
        "slide_back_peak_m_s": float(max(0.0, -vx_m_s.min())),
    }


def _segment_speed_mask(
    trace: dict, scenario: Scenario, rules: RunRules, start_s: float
) -> NDArray[np.bool_]:
    mask = np.zeros(len(trace["time_s"]), dtype=bool)
    for segment in scenario.segments:
        end_s = start_s + segment.duration_s
        mask |= speed_window(trace, rules, (start_s, end_s - 1e-9))
        start_s = end_s
    return mask


def _per_minute(
    trace: dict,
    rules: RunRules,
    test_start_s: float,
    schedule_s: float,
    segment_mask: NDArray[np.bool_] | None = None,
) -> list[dict]:
    minutes = []
    window_count = int(np.ceil(schedule_s / LONG_RUN_SCORE_WINDOW_S - 1e-9))
    tilt = tilt_rad(trace["rpy_rad"])
    has_self_contact = "self_contact_count" in trace
    wheel_vel = wheel_velocities_rad_s(trace)
    wheel_torque = wheel_torques_nm(trace)
    for minute_index in range(window_count):
        start_s = test_start_s + minute_index * LONG_RUN_SCORE_WINDOW_S
        end_s = min(start_s + LONG_RUN_SCORE_WINDOW_S, test_start_s + schedule_s)
        in_minute = (trace["time_s"] >= start_s - 1e-9) & (trace["time_s"] < end_s)
        mask = (
            speed_window(trace, rules, (start_s, end_s))
            if segment_mask is None
            else segment_mask & in_minute
        )
        minute_wheel_vel = wheel_vel[in_minute] if wheel_vel is not None else None
        minute_wheel_torque = wheel_torque[in_minute] if wheel_torque is not None else None
        minutes.append(
            {
                "minute": minute_index + 1,
                "fell": bool((tilt[in_minute] > rules.tilt_limit_rad).any()),
                "leg_hit_ticks": int(np.count_nonzero(trace["leg_hit"][in_minute])),
                "self_contact_ticks": (
                    int(np.count_nonzero(trace["self_contact_count"][in_minute] > 0))
                    if has_self_contact
                    else None
                ),
                "peak_wheel_speed_rad_s": (
                    float(np.abs(minute_wheel_vel).max())
                    if minute_wheel_vel is not None and minute_wheel_vel.size
                    else None
                ),
                "peak_motor_driven_wheel_speed_rad_s": (
                    motor_driven_peak_rad_s(minute_wheel_vel, minute_wheel_torque)
                    if minute_wheel_vel is not None and minute_wheel_vel.size
                    else None
                ),
                **_speed_columns(trace, mask),
            }
        )
    return minutes


def _resolve_record_wheel_cap(
    row: dict, scenario: Scenario, rules: RunRules
) -> tuple[float | None, WheelCapModel]:
    cap_rad_s = (
        scenario.wheel_speed_cap_rad_s
        if scenario.wheel_speed_cap_rad_s is not None
        else row.get("wheel_speed_cap_rad_s", rules.wheel_speed_cap_rad_s)
    )
    cap_model = scenario.wheel_cap_model or row.get("wheel_cap_model") or rules.wheel_cap_model
    return cap_rad_s, cap_model


def run_record(row: dict, trace: dict, scenario: Scenario, rules: RunRules) -> dict:
    """Return the flat battery record of one scenario run."""
    test_ticks = np.flatnonzero(trace["phase"] == Phase.TEST)
    test_start_s = float(trace["time_s"][test_ticks[0]]) if test_ticks.size else None
    fall_rule = (
        rules.organiser_fall if scenario.scenario_set in (ORGANISER_SET, WHEEL_CAP_SET) else None
    )
    if fall_rule is not None:
        rules = replace(rules, speed_window_skip_s=fall_rule.discard_s)
    falls = _fall_columns(trace, rules, test_start_s)
    events = _event_columns(row, trace)
    if test_start_s is None:
        if not falls["fell"] and not events["harness_fall_events"]:
            raise ValueError(f"{scenario.name}: the run has no test phase or recorded fall")
        falls["fell"] = True
        mask = np.zeros(len(trace["time_s"]), dtype=bool)
    elif rules.measure_each_segment:
        mask = _segment_speed_mask(trace, scenario, rules, test_start_s)
    else:
        mask = speed_window(trace, rules, (test_start_s, test_start_s + scenario.duration_s))
    cap_rad_s, cap_model = _resolve_record_wheel_cap(row, scenario, rules)
    record = {
        "scenario": scenario.name,
        "scenario_set": scenario.scenario_set,
        "kind": scenario.kind,
        "command_m_s": scenario.command_m_s,
        "band": band_label(scenario.command_m_s),
        "slope_deg": scenario.slope_deg,
        "payload_kg": scenario.payload_kg,
        "seed": row.get("seed"),
        **falls,
        **events,
        **_self_contact_columns(row, rules),
        **_speed_columns(trace, mask),
        **wheel_speed_columns(
            row,
            trace,
            mask,
            cap_rad_s=cap_rad_s,
            cap_model=cap_model,
            near_margin_rad_s=rules.wheel_near_cap_margin_rad_s,
        ),
        **wheel_kinematics_columns(trace, mask),
        **torque_saturation_columns(trace, mask, cap_rad_s=cap_rad_s, cap_model=cap_model),
    }
    if scenario.scenario_set == WHEEL_CAP_SET:
        record |= dash_100m_columns(trace, test_start_s, scenario.duration_s)
    if scenario.kind == "cap_launch_brake":
        record |= launch_brake_columns(trace, scenario, test_start_s)
    if fall_rule is not None and test_start_s is not None:
        record |= organiser_fall_columns(
            trace, fall_rule, (test_start_s, test_start_s + scenario.duration_s)
        )
    elif fall_rule is not None:
        record |= {"upright_fraction": 0.0, "height_mean_m": None, "organiser_fell": True}
    is_zero_command = scenario.command_m_s == 0 and (
        not rules.measure_each_segment or all(segment.vx_m_s == 0 for segment in scenario.segments)
    )
    if is_zero_command:
        record |= _slide_back_columns(trace, mask)
    test_phase = row.get("phases", {}).get("test", {})
    for name, (group, key) in COPIED_TEST_METRICS.items():
        record[name] = test_phase.get(group, {}).get(key)
    if scenario.kind in ("long_run", "cap_long_run"):
        record["per_minute"] = (
            []
            if test_start_s is None
            else _per_minute(
                trace,
                rules,
                test_start_s,
                scenario.duration_s,
                mask if rules.measure_each_segment else None,
            )
        )
    return record
