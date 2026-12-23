"""D109 Q15-Q18 limiter additions (B0 forms) against hand-computed values."""

import math
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from deep.s3.limiter import caps
from deep.s3.limiter.belief_layout import gauss_column
from deep.s3.limiter.config import B0Formulas
from deep.s3.limiter.envelope import CapEnvelope
from deep.s3.limiter.export import script_limiter
from deep.s3.limiter.limiter import S3Limiter
from deep.s3.limiter.speed_caps import TorqueHeadroomSpeedCap
from tests.s3 import run_checks
from tests.s3.limiter_fixtures import level_frame, make_config, nominal_belief

GRAVITY = 9.81
B0 = B0Formulas(torque_headroom_margin=0.2)  # test margin, not a design number


def _one(value: float) -> torch.Tensor:
    return torch.tensor([value], dtype=torch.float64)


def test_slope_and_side_slope_formulas(_output: Path) -> None:
    angle = math.radians(10.0)
    pitch = caps.slope_pitch_limit_m_s2(_one(0.27), _one(0.354), _one(angle))
    expected = GRAVITY * (0.27 * math.cos(angle) / 0.354 - math.sin(angle))
    assert abs(float(pitch) - expected) < 1e-9
    flat = caps.slope_pitch_limit_m_s2(_one(0.27), _one(0.354), _one(0.0))
    assert abs(float(flat) - float(caps.pitch_limit_m_s2(_one(0.27), _one(0.354)))) < 1e-12
    roll = caps.side_slope_rollover_m_s2(_one(0.395), _one(0.354), _one(angle))
    expected = GRAVITY * (0.395 * math.cos(angle) / (2 * 0.354) - math.sin(angle))
    assert abs(float(roll) - expected) < 1e-9


def test_payload_height(_output: Path) -> None:
    shifted = caps.payload_stance_height_m(_one(0.354), 22.9, _one(10.0), _one(0.5))
    assert abs(float(shifted) - (22.9 * 0.354 + 10 * 0.5) / 32.9) < 1e-12
    unloaded = caps.payload_stance_height_m(_one(0.354), 22.9, _one(-1.0), _one(0.5))
    assert abs(float(unloaded) - 0.354) < 1e-12


def _payload_belief():
    mean, sigma, probability = nominal_belief(1)
    mean[:, gauss_column("payload")] = 10.0
    mean[:, gauss_column("payload_z")] = 0.1
    return mean, sigma


def _caps(config, mean, sigma, frame=None) -> torch.Tensor:
    holds = (torch.zeros(1, dtype=torch.bool),) * 2
    frame = level_frame(1) if frame is None else frame
    return CapEnvelope(config)((mean, sigma), frame, torch.zeros(1, 3), holds)[0]


def test_envelope_payload_slope_and_side_slope(_output: Path) -> None:
    mean, sigma = _payload_belief()
    mean[:, gauss_column("slope")] = 8.0
    mean[:, gauss_column("side_slope")] = -6.0
    # A wide lean cap so roll-over, not lean, binds vw (test value).
    old_config = replace(make_config(), lean_max_rad=1.2)
    caps_now = _caps(replace(old_config, b0=B0), mean, sigma).double().numpy()
    # Upper bounds: k = 2, every sigma 0.01 (test fixture).
    payload_height_m = (0.354 + 0.02) + (0.1 + 0.02)
    height_m = (22.9 * 0.354 + 10.02 * payload_height_m) / (22.9 + 10.02)
    slope_rad, side_rad = math.radians(8.02), math.radians(6.02)
    grip_lb = 0.8 - 2 * 0.05
    nosedive = GRAVITY * (0.27 * math.cos(slope_rad) / height_m - math.sin(slope_rad))
    brake = min(GRAVITY * (0.5 * grip_lb * math.cos(slope_rad) - math.sin(slope_rad)), nosedive)
    accel = min(GRAVITY * (grip_lb * math.cos(slope_rad) - math.sin(slope_rad)), nosedive)
    rollover = GRAVITY * (0.395 * math.cos(side_rad) / (2 * height_m) - math.sin(side_rad))
    vw = min(GRAVITY * grip_lb, rollover, GRAVITY * math.tan(1.2))
    np.testing.assert_allclose(caps_now[4:7], [brake, accel, vw], rtol=1e-5)
    old = _caps(old_config, mean, sigma).double().numpy()
    assert old[6] > caps_now[6]  # payload and side slope both lower roll-over


def test_reverse_and_lateral_caps(_output: Path) -> None:
    mean, sigma, _ = nominal_belief(1)
    wide = replace(make_config(), declared=replace(make_config().declared, vx_min_m_s=-3.0))
    wide = replace(wide, declared=replace(wide.declared, vy_max_m_s=2.5))
    old = _caps(wide, mean, sigma)
    new = _caps(replace(wide, b0=B0), mean, sigma)
    assert float(old[1]) < -2.0 and float(old[2]) > 1.5
    assert abs(float(new[1]) + 2.0) < 1e-6 and abs(float(new[2]) - 1.5) < 1e-6


def test_torque_headroom_speed_cap(_output: Path) -> None:
    mean, sigma, _ = nominal_belief(1)
    mean[:, gauss_column("torque_headroom")] = 0.5
    sigma[:, gauss_column("torque_headroom")] = 0.05
    frame = level_frame(1)
    frame[:, 25 + 7] = 20.0 * 0.05  # fastest wheel 20 rad/s (frame stores x 0.05)
    frame[:, 25 + 3] = 10.0 * 0.05
    cap = TorqueHeadroomSpeedCap(B0, headroom_k=2.0).speed_cap_m_s(mean, sigma, frame)
    torque_use = 1 - (0.5 - 2 * 0.05)
    target_nm = torque_use * 14 * (1 - 20 / 45) / (1 - 0.2)
    expected = 45 * (1 - target_nm / 14) * 0.086
    assert abs(float(cap) - expected) < 1e-5, (float(cap), expected)  # 2.2575 m/s
    # headroom_lb == margin holds the current wheel speed.
    mean[:, gauss_column("torque_headroom")] = 0.2 + 2 * 0.05
    held = TorqueHeadroomSpeedCap(B0, headroom_k=2.0).speed_cap_m_s(mean, sigma, frame)
    assert abs(float(held) - 20 * 0.086) < 1e-5


def test_root_sum_square_spread(_output: Path) -> None:
    limiter = S3Limiter(replace(make_config(), b0=B0), 1)
    widened = limiter._widen_sigma(torch.tensor([[0.03]]), torch.tensor([[0.04]]))
    assert abs(float(widened) - 0.05) < 1e-7
    old = S3Limiter(make_config(), 1)._widen_sigma(torch.tensor([[0.03]]), torch.tensor([[0.04]]))
    assert abs(float(old) - 0.07) < 1e-7


def test_b0_limiter_scripts_and_caps_vx(_output: Path) -> None:
    config = replace(make_config(), b0=B0)
    mean, sigma, probability = nominal_belief(2)
    mean[:, gauss_column("torque_headroom")] = 0.1  # below the margin: cap below current
    frame = level_frame(2)
    frame[:, 25 + 3 : 25 + 16 : 4] = 30.0 * 0.05
    inputs = (
        torch.tensor([[9.0, 0.0, 0.0], [5.0, 0.4, 0.2]]),
        (mean, sigma, probability),
        torch.full_like(mean, 0.01),
        frame,
    )
    eager = S3Limiter(config, 2).eval()
    scripted = script_limiter(S3Limiter(config, 2))
    with torch.no_grad():
        eager_output, scripted_output = eager(*inputs), scripted(*inputs)
    torch.testing.assert_close(scripted_output, eager_output)
    assert (eager_output[:, 3] < 30 * 0.086).all()  # vx_max below the current wheel speed


def run(output_dir: Path) -> list[tuple[str, str, str]]:
    """Run the D109 limiter checks."""
    return run_checks(output_dir, globals())
