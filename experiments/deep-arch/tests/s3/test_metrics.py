"""Analytic signal checks for S3 metric and comparison equations."""

from pathlib import Path

import numpy as np

from deep.s3.formulas import (
    BrakeCurve,
    brake_grip_m_s2,
    lean_m_s2,
    mirrored_stop_distance_m,
    pitch_limit_m_s2,
    push_capture_m_s,
    rollover_m_s2,
    stop_distance_m,
    turn_grip_m_s2,
)
from deep.s3.harness.timeline import Phase
from deep.s3.metrics.effort import effort_metrics
from deep.s3.metrics.gate import gate_metrics
from deep.s3.metrics.standstill import standstill_metrics
from deep.s3.metrics.torque_margin import margin_metrics, torque_ratio
from deep.s3.metrics.tracking import command_steps, step_response, tracking_metrics
from tests.s3 import run_checks


def test_gate_on_cubic(_output: Path) -> None:
    """Check gate derivatives, moving heights and sampled geometry."""
    time_s = np.arange(6) * 0.25
    trace = {
        "position_m": np.column_stack((time_s**3, time_s * 0, time_s * 0)),
        "motion": np.tile([1, 0, 0], (6, 1)),
        "base_clearance_m": np.array([1, 2] * 3),
        "sent_action": np.tile(time_s[:, None] ** 2, (1, 16)),
        "joint_speed_rad_s": np.tile(2 * time_s[:, None], (1, 16)),
        "rpy_rad": np.tile([0.1, -0.2, 0], (6, 1)),
        "body_rate_rad_s": np.tile([0, -0.3, 0], (6, 1)),
        "front_clearance_m": np.full(6, 0.12),
        "joint_position_rad": np.full((6, 16), -0.25),
        "front_wheel_minus_com_m": np.full(6, 0.15),
        "pair_distance_m": np.full(6, 0.215),
    }
    expected = {
        "jerk_rms_m_s3": 6,
        "action_rate_rms_per_s": np.sqrt(2.0625),
        "action_second_difference_rms": 0.125,
        "joint_acceleration_rms_rad_s2": 2,
        "moving_height_error_mean_m": 0.5,
        "moving_height_error_max_m": 1,
        "moving_height_std_m": 0.5,
        "moving_height_ticks": 6,
        "max_abs_roll_rad": 0.1,
        "max_abs_pitch_rad": 0.2,
        "peak_pitch_rate_rad_s": 0.3,
        "min_front_body_clearance_m": 0.12,
        "mean_abs_hipside_rad": 0.25,
        "min_front_wheel_minus_com_m": 0.15,
        "min_leg_wheel_pair_m": 0.215,
    }
    actual = gate_metrics(trace, 0.25, 1)
    assert actual.keys() == expected.keys()
    np.testing.assert_allclose(list(actual.values()), list(expected.values()))


def test_gate_with_non_finite_actions(_output: Path) -> None:
    """NaN actions (c787840 at standstill, job C pilot) give None action RMS and a tick count."""
    trace = {
        "position_m": np.zeros((6, 3)),
        "motion": np.zeros((6, 3)),
        "base_clearance_m": np.ones(6),
        "sent_action": np.zeros((6, 16)),
        "joint_speed_rad_s": np.zeros((6, 16)),
        "rpy_rad": np.zeros((6, 3)),
        "body_rate_rad_s": np.zeros((6, 3)),
        "front_clearance_m": np.ones(6),
        "joint_position_rad": np.zeros((6, 16)),
        "front_wheel_minus_com_m": np.ones(6),
        "pair_distance_m": np.ones(6),
    }
    assert "non_finite_action_ticks" not in gate_metrics(trace, 0.25, 1)
    trace["sent_action"][4:, 3] = np.nan
    actual = gate_metrics(trace, 0.25, 1)
    assert actual["action_rate_rms_per_s"] is None
    assert actual["action_second_difference_rms"] is None
    assert actual["non_finite_action_ticks"] == 2
    assert actual["joint_acceleration_rms_rad_s2"] == 0


def test_tracking_and_steps(_output: Path) -> None:
    """Check motion, slip and a measured 10 percent command overshoot."""
    time_s = np.arange(6) * 0.25
    measured = np.array([0, 0.5, 1.1, 1.04, 1.0, 1.0])
    response = step_response(time_s[1:], measured[1:], 0, 1)
    np.testing.assert_allclose([response["overshoot_pct"], response["settling_s"]], [10, 0.5])
    assert response["settled"]
    stick = np.column_stack((np.r_[0, np.ones(5)], np.zeros((6, 2))))
    trace = {
        "time_s": time_s,
        "phase": np.full(6, Phase.TEST),
        "stick": stick,
        "motion": np.column_stack((measured, np.zeros((6, 2)))),
        "position_m": np.column_stack((time_s * 2, np.zeros((6, 2)))),
        "slip_m_s": np.tile([0.1, -0.2, 0.3, -0.4], (6, 1)),
    }
    assert len(command_steps(trace)) == 1 and command_steps(trace)[0]["axis"] == "vx"
    metrics = tracking_metrics(trace, 0.25, braking=True)
    assert metrics["top_speed_m_s"] == 1.1
    assert np.isclose(metrics["mean_speed_m_s"], 5.0 / 6 - 0.36 / 6)
    assert np.isclose(metrics["vx_error_rms_m_s"], np.sqrt((0.25 + 0.01 + 0.0016) / 6))
    assert metrics["vy_error_rms_m_s"] == metrics["yaw_rate_error_rms_rad_s"] == 0
    assert metrics["pure_vx_yaw_error_rms_rad_s"] == 0
    np.testing.assert_allclose(list(metrics["peak_slip_m_s"].values()), [0.1, 0.2, 0.3, 0.4])
    assert metrics["stop_distance_m"] == 2.5
    assert np.isclose(metrics["peak_deceleration_m_s2"], 0.24)
    trace["stick"][:, 0] = (0, 0.25, 0.5, 0.75, 0.75, 0.75)
    assert command_steps(trace) == []


def test_effort_and_low_speed_cot(_output: Path) -> None:
    """Evaluate COT at constant positive power and exclude a 0.5 m/s window."""
    trace = {
        "joint_torque_nm": np.full((3, 16), 2.0),
        "joint_speed_rad_s": np.tile([3.0, -3.0] * 8, (3, 1)),
        "motion": np.tile([2.0, 0, 0], (3, 1)),
        "contact_force_n": np.array([10, 20, 15]),
    }
    result = effort_metrics(trace, mass_kg=12)
    assert result["mean_mechanical_power_w"] == 48 and result["peak_contact_force_n"] == 20
    assert result["sum_torque_squared_nm2"] == 192
    assert np.isclose(result["cot"], 48 / (12 * 9.81 * 2))
    trace["motion"][:, 0] = 0.5
    assert effort_metrics(trace, 12)["cot"] is None


def test_margin_and_standstill(_output: Path) -> None:
    """Check directional torque ratios, zero spans, drift and joint deviation."""
    ratios = torque_ratio(np.tile([3, -3, 1, 1], 4), (np.full(16, -3), np.full(16, 6)))
    np.testing.assert_allclose(ratios[:4], [0.5, 1, 1 / 6, 1 / 6])
    margins = margin_metrics(
        {
            "nominal_torque_ratio": np.vstack((ratios, ratios / 2)),
            "lower_torque_ratio": np.vstack((ratios, ratios)) * 2,
        }
    )
    assert margins["nominal"]["thigh"] == {"share_over_0_8": 0.5, "peak_ratio": 1}
    assert margins["lower_bound"]["hipside"] == {"share_over_0_8": 1, "peak_ratio": 1}
    trace = {
        "phase": np.array([Phase.STAND, Phase.TEST, Phase.STANDSTILL, Phase.STANDSTILL]),
        "time_s": np.arange(4) * 0.5,
        "stick": np.column_stack(([0, 1, 0, 0], np.zeros((4, 2)))),
        "position_m": np.column_stack((np.arange(4), np.zeros((4, 2)))),
        "rpy_rad": np.column_stack((np.zeros((4, 2)), np.arange(4) * 0.1)),
        "joint_position_rad": np.full((4, 16), 0.5),
        "fall": np.array([False, True, False, False]),
        "leg_hit": np.array([False, False, True, False]),
    }
    first, last = standstill_metrics(trace, np.zeros(16), 0.5)
    assert first["duration_s"] == 0.5
    assert last["phase"] == Phase.STANDSTILL and last["duration_s"] == 1
    assert last["position_drift_m"] == 1 and np.isclose(last["heading_drift_rad"], 0.1)
    assert last["leg_hit"] and not last["fall"]
    assert last["joint_deviation"]["wheel"] == {"rms_rad": 0.5, "max_rad": 0.5}


def test_worked_formulas(_output: Path) -> None:
    """Check the section 8 comparison equations against numeric examples."""
    assert round(rollover_m_s2(0.395, 0.354), 2) == 5.47
    assert round(brake_grip_m_s2(0.8, np.deg2rad(8)), 3) == 6.406
    assert np.isclose(turn_grip_m_s2(0.8), 7.848)
    np.testing.assert_allclose(
        [lean_m_s2(np.deg2rad(roll)) for roll in (5, 10, 15)],
        [0.858264, 1.729768, 2.628582],
        atol=1e-6,
    )
    assert np.isclose(pitch_limit_m_s2(0.2, 0.4), 4.905)
    assert np.isclose(pitch_limit_m_s2(0.3, 0.4), 7.3575)
    assert np.isclose(stop_distance_m(4, 0.02, 2), 4.08)
    assert np.isclose(mirrored_stop_distance_m(4, 0.02, 4, 10, BrakeCurve([0, 4], [20, 20])), 4.08)
    assert np.isclose(push_capture_m_s(0.2, 0.4), 0.990454441)


def run(output_dir: Path) -> list[tuple[str, str, str]]:
    """Run metric checks in the repository suite."""
    return run_checks(output_dir, globals())
