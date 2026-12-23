"""Torch caps against deep.s3.formulas and the actuator curve, plus the cap envelope."""

from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from deep.data.collection.actuators import leg_curve
from deep.s3 import formulas
from deep.s3.limiter import caps
from deep.s3.limiter.belief_layout import gauss_column
from deep.s3.limiter.envelope import CapEnvelope
from deep.s3.limiter.torque_margin import TorqueAvailable
from tests.s3 import run_checks
from tests.s3.limiter_fixtures import level_frame, make_config, nominal_belief


def _compare(torch_function, numpy_function, arrays: list[np.ndarray]) -> None:
    for dtype, tolerance in ((torch.float64, 1e-6), (torch.float32, 1e-4)):
        expected = np.array([numpy_function(*row) for row in zip(*arrays, strict=True)])
        actual = torch_function(*(torch.tensor(array, dtype=dtype) for array in arrays))
        assert actual.dtype == dtype
        np.testing.assert_allclose(actual.numpy(), expected, rtol=tolerance, atol=tolerance)


def test_caps_match_formulas(_output: Path) -> None:
    rng = np.random.default_rng(0)
    grip, angle = rng.uniform(0.1, 1.2, 200), rng.uniform(-0.4, 0.4, 200)
    width, height = rng.uniform(0.2, 0.6, 200), rng.uniform(0.2, 0.6, 200)
    speed, delay, decel = rng.uniform(0, 9, 200), rng.uniform(0, 0.1, 200), rng.uniform(-1, 8, 200)
    _compare(caps.brake_grip_m_s2, formulas.brake_grip_m_s2, [grip, angle])
    _compare(caps.turn_grip_m_s2, formulas.turn_grip_m_s2, [grip])
    _compare(caps.rollover_m_s2, formulas.rollover_m_s2, [width, height])
    _compare(caps.lean_m_s2, formulas.lean_m_s2, [angle])
    _compare(caps.pitch_limit_m_s2, formulas.pitch_limit_m_s2, [width, height])
    _compare(caps.stop_distance_m, formulas.stop_distance_m, [speed, delay, decel])
    _compare(caps.push_capture_m_s, formulas.push_capture_m_s, [width, height])


def test_stop_speed_inverts_stop_distance(_output: Path) -> None:
    rng = np.random.default_rng(1)
    distance = torch.tensor(rng.uniform(0.1, 20, 100), dtype=torch.float64)
    delay = torch.tensor(rng.uniform(0, 0.1, 100), dtype=torch.float64)
    decel = torch.tensor(rng.uniform(0.5, 8, 100), dtype=torch.float64)
    speed = caps.stop_speed_cap_m_s(distance, delay, decel)
    torch.testing.assert_close(caps.stop_distance_m(speed, delay, decel), distance)
    zero = caps.stop_speed_cap_m_s(distance[:1], delay[:1], torch.zeros(1, dtype=torch.float64))
    assert float(zero) == 0.0


def test_motor_curves(_output: Path) -> None:
    speed = np.linspace(0, 50, 101)
    np.testing.assert_allclose(caps.leg_curve_nm(torch.tensor(speed)).numpy(), leg_curve(speed))
    np.testing.assert_allclose(
        caps.knee_curve_nm(torch.tensor(speed)).numpy(), 2 * leg_curve(2 * speed)
    )
    wheel = caps.wheel_line_nm(torch.tensor([0.0, 10.0, 30.0, 60.0], dtype=torch.float64))
    np.testing.assert_allclose(wheel.numpy(), [14.0, 10.888889, 4.666667, 0.0], atol=1e-5)


def _envelope_caps(belief, frame, *, holds=(False, False), config=None) -> torch.Tensor:
    envelope = CapEnvelope(config or make_config())
    mean, sigma, _ = belief
    hold_tensors = (torch.tensor([holds[0]]), torch.tensor([holds[1]]))
    return envelope((mean, sigma), frame, torch.zeros(1, 3), hold_tensors)[0]


def test_envelope_worked_flat(_output: Path) -> None:
    caps_now = _envelope_caps(nominal_belief(1), level_frame(1))
    grip_lb = 0.8 - 2.0 * 0.05
    slope_rad = np.deg2rad(2.0 * 0.01)  # |slope| upper bound = 0 + k sigma
    brake_grip = 9.81 * (0.5 * grip_lb * np.cos(slope_rad) - np.sin(slope_rad))
    brake = min(brake_grip, 9.81 * 0.27 / 0.354)
    accel = min(9.81 * (grip_lb * np.cos(slope_rad) - np.sin(slope_rad)), 9.81 * 0.27 / 0.354)
    vw = min(9.81 * grip_lb, 9.81 * 0.395 / 0.708, 9.81 * np.tan(0.1745))
    delay_s = (20 + 0.02 + 10 + 0.02) / 1000
    stop_speed = brake * (np.sqrt(delay_s**2 + 2 * 10.0 / brake) - delay_s)
    expected = [min(stop_speed, 10), -1.0, 1.0, 2.0, brake, accel, vw]
    np.testing.assert_allclose(caps_now.numpy(), expected, rtol=1e-5)


def test_envelope_slope_payload_standstill(_output: Path) -> None:
    belief = nominal_belief(1)
    flat = _envelope_caps(belief, level_frame(1))
    belief[0][:, gauss_column("slope")] = 10.0
    sloped = _envelope_caps(belief, level_frame(1))
    assert sloped[4] < flat[4] and sloped[5] < flat[5]
    frame = level_frame(1)
    frame[:, 6], frame[:, 8] = -np.sin(0.4), -np.cos(0.4)
    pitched = _envelope_caps(nominal_belief(1), frame)
    assert pitched[4] < flat[4]
    safe = _envelope_caps(nominal_belief(1), level_frame(1), holds=(True, False))
    assert safe[0] <= 2.0 and safe[4] < flat[4]
    pushed = _envelope_caps(nominal_belief(1), level_frame(1), holds=(False, True))
    assert pushed[0] <= 1.5 and pushed[1] >= -1.5
    assert torch.isfinite(flat).all()  # standstill: speed 0 keeps wz_max finite


def test_torque_available(_output: Path) -> None:
    config = make_config()
    mean, sigma, _ = nominal_belief(1)
    frame = level_frame(1)
    frame[:, 25 + 3] = 20.0 * 0.05  # one wheel at 20 rad/s
    bound = TorqueAvailable(config)(mean, sigma, frame)[0]
    motor_lb = 1.0 - 2.0 * 0.01
    expected = [
        38.71 * motor_lb * 0.9 - 0.5,
        38.71 * motor_lb * 0.9 - 0.5,
        2 * 38.71 * motor_lb * 0.9 - 0.5,
        14 * (1 - 20 / 45) * motor_lb * 0.9 - 0.2,
    ]
    np.testing.assert_allclose(bound.numpy(), expected, rtol=1e-5)


def test_envelope_clamps_adverse_slope(_output: Path) -> None:
    belief = nominal_belief(1)
    belief[0][:, gauss_column("slope")] = 270.0
    config = replace(make_config(), clamp_adverse_slope=True)
    caps_now = _envelope_caps(belief, level_frame(1), config=config)
    assert caps_now[4] == 0 and caps_now[5] == 0


def test_yaw_cap_uses_previous_planar_speed(_output: Path) -> None:
    config = replace(make_config(), use_planar_command_speed=True)
    envelopes = CapEnvelope(config)
    mean, sigma, _ = nominal_belief(1)
    holds = (torch.zeros(1, dtype=torch.bool),) * 2
    result = envelopes((mean, sigma), level_frame(1), torch.tensor([[0.0, 1.5, 0.0]]), holds)
    torch.testing.assert_close(result[:, 3], result[:, 6] / 1.5)


def run(output_dir: Path) -> list[tuple[str, str, str]]:
    """Run cap checks."""
    return run_checks(output_dir, globals())
