"""Reduce one battery episode (S3 row + trace) to the run record the battery reports."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from deep.s3.harness.timeline import Phase
from deep.s3.metrics.tracking import rms
from deep.s4.battery.config import LONG_RUN_SCORE_WINDOW_S, band_label
from deep.s4.battery.scenarios import Scenario

# Test-phase S3 gate / effort values copied into the record so floors can name them.
COPIED_TEST_METRICS = {
    "jerk_rms_m_s3": ("gate", "jerk_rms_m_s3"),
    "joint_acceleration_rms_rad_s2": ("gate", "joint_acceleration_rms_rad_s2"),
    "action_rate_rms_per_s": ("gate", "action_rate_rms_per_s"),
    "cot": ("effort", "cot"),
}


@dataclass(frozen=True, kw_only=True)
class RunRules:
    """Fall tilt limit (rad), speed window skip (s) and near-miss clearance (m)."""

    tilt_limit_rad: float
    speed_window_skip_s: float
    near_miss_clearance_m: float


def tilt_rad(rpy_rad: NDArray[np.floating]) -> NDArray[np.float64]:
    """Return the (tick_count,) body tilt (rad) from (tick_count, 3) roll, pitch, yaw.

    For the ZYX angles of the S3 trace, R[2, 2] = cos(roll) cos(pitch).
    """
    cosine = np.cos(rpy_rad[:, 0]) * np.cos(rpy_rad[:, 1])
    return np.arccos(np.clip(cosine, -1.0, 1.0))


def _fall_columns(trace: dict, rules: RunRules, test_start_s: float) -> dict:
    tilt = tilt_rad(trace["rpy_rad"])
    beyond = np.flatnonzero(tilt > rules.tilt_limit_rad)
    fall_s = float(trace["time_s"][beyond[0]]) if beyond.size else None
    return {
        "fell": fall_s is not None,
        "fall_time_s": fall_s,
        "fall_time_after_command_s": None if fall_s is None else fall_s - test_start_s,
        "max_tilt_deg": float(np.degrees(tilt.max())),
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
            ("peak_vx_m_s", "mean_vx_m_s", "vx_error_rms_m_s", "applied_vx_m_s"), None
        ) | {"window_ticks": 0}
    return {
        "window_ticks": int(vx_m_s.size),
        "peak_vx_m_s": float(vx_m_s.max()),
        "mean_vx_m_s": float(vx_m_s.mean()),
        "vx_error_rms_m_s": rms(vx_m_s - trace["stick"][mask, 0]),
        "applied_vx_m_s": float(trace["stick"][mask, 0].mean()),
    }


def _slide_back_columns(trace: dict, mask: NDArray[np.bool_]) -> dict:
    """Backward speed at a zero command (positive = sliding back, m/s)."""
    vx_m_s = trace["motion"][mask, 0]
    if not vx_m_s.size:
        return {"slide_back_mean_m_s": None, "slide_back_peak_m_s": None}
    return {
        "slide_back_mean_m_s": float(max(0.0, -vx_m_s.mean())),
        "slide_back_peak_m_s": float(max(0.0, -vx_m_s.min())),
    }


def _per_minute(trace: dict, rules: RunRules, test_start_s: float, schedule_s: float) -> list[dict]:
    minutes = []
    window_count = int(np.ceil(schedule_s / LONG_RUN_SCORE_WINDOW_S - 1e-9))
    tilt = tilt_rad(trace["rpy_rad"])
    has_self_contact = "self_contact_count" in trace
    for minute_index in range(window_count):
        start_s = test_start_s + minute_index * LONG_RUN_SCORE_WINDOW_S
        end_s = min(start_s + LONG_RUN_SCORE_WINDOW_S, test_start_s + schedule_s)
        in_minute = (trace["time_s"] >= start_s - 1e-9) & (trace["time_s"] < end_s)
        mask = speed_window(trace, rules, (start_s, end_s))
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
                **_speed_columns(trace, mask),
            }
        )
    return minutes


def run_record(row: dict, trace: dict, scenario: Scenario, rules: RunRules) -> dict:
    """Return the flat battery record of one scenario run.

    Parameters
    ----------
    row, trace
        S3 ``EpisodeResult.row`` and ``.trace`` (trace arrays have
        tick_count rows; ``motion`` (tick_count, 3) is vx, vy in m/s and yaw
        rate in rad/s; ``rpy_rad`` (tick_count, 3)).
    scenario
        The scenario that was run.
    rules
        Fall, speed-window and near-miss rules.
    """
    test_ticks = np.flatnonzero(trace["phase"] == Phase.TEST)
    if not test_ticks.size:
        raise ValueError(f"{scenario.name}: the run has no test phase")
    test_start_s = float(trace["time_s"][test_ticks[0]])
    mask = speed_window(trace, rules, (test_start_s, test_start_s + scenario.duration_s))
    record = {
        "scenario": scenario.name,
        "scenario_set": scenario.scenario_set,
        "kind": scenario.kind,
        "command_m_s": scenario.command_m_s,
        "band": band_label(scenario.command_m_s),
        "slope_deg": scenario.slope_deg,
        "payload_kg": scenario.payload_kg,
        "seed": row.get("seed"),
        **_fall_columns(trace, rules, test_start_s),
        **_event_columns(row, trace),
        **_self_contact_columns(row, rules),
        **_speed_columns(trace, mask),
    }
    if scenario.command_m_s == 0:
        record |= _slide_back_columns(trace, mask)
    test_phase = row.get("phases", {}).get("test", {})
    for name, (group, key) in COPIED_TEST_METRICS.items():
        record[name] = test_phase.get(group, {}).get(key)
    if scenario.kind == "long_run":
        record["per_minute"] = _per_minute(trace, rules, test_start_s, scenario.duration_s)
    return record
