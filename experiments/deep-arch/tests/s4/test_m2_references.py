"""M2.1 checks: fade schedule, G1 / G2 reference on a sine gait, Deepak's stepping reference."""

import math
import traceback
from dataclasses import replace

import numpy as np
import torch

from deep.s2.baselines import CALF_REST_ANGLES_RAD, THIGH_LENGTH_M, THIGH_REST_ANGLES_RAD
from deep.s2.features.kinematics import (
    SIDE_SIGNS,
    THIGH_LATERAL_M,
    WHEEL_BELOW_CALF_M,
    WHEEL_LATERAL_M,
)
from deep.s4.fading import FadeSchedule
from deep.s4.references.gait_cycle import JOINT_NAMES, run_rhythm
from deep.s4.references.joint_reference import GaitReference
from deep.s4.references.priors import (
    GaitPriorConfig,
    GaitReferencePrior,
    SteppingPriorConfig,
    SteppingReferencePrior,
)
from deep.s4.references.stepping import SteppingGait, SteppingReference
from deep.s4.state import LEG_JOINT_INDICES, zero_state

PERIOD_S = 0.02
LEG_PHASE_RAD = {"FL": 0.0, "FR": np.pi, "RL": np.pi, "RR": 0.0}  # trot, as test_references
AMPLITUDE_RAD = {"hip": 0.05, "thigh": 0.4, "knee": 0.6}
FADE = FadeSchedule(
    start_weight=1.0, fade_start_fraction=0.35, fade_end_fraction=0.75, shape="linear"
)


def _sine_angles_rad(phase_rad: np.ndarray) -> np.ndarray:
    """(tick_count, 12) gait angles at the given FL-thigh phases (rad)."""
    return np.column_stack(
        [
            0.1 * index
            + AMPLITUDE_RAD[name.split("_")[1]]
            * np.sin(phase_rad + LEG_PHASE_RAD[name.split("_")[0]])
            for index, name in enumerate(JOINT_NAMES)
        ]
    )


def _extracted(frequencies_hz: dict[float, float]) -> dict:
    """Extractor-format references of the sine gait at several speeds (30 s windows).

    Frequencies that divide 50 Hz evenly (2.0 Hz = 25 ticks per stride) put every sample on
    a bin edge, which biases the extractor's bin means by half a bin; the tests use 2.3 and
    2.7 Hz, as a recorded gait would rarely be commensurate.
    """
    time_s = np.arange(1500) * PERIOD_S
    cycles, rhythms = {}, {}
    for speed_m_s, frequency_hz in frequencies_hz.items():
        rhythm = run_rhythm(_sine_angles_rad(2 * np.pi * frequency_hz * time_s), time_s)
        cycles[f"{speed_m_s:g}"] = rhythm.mean_cycle_rad.tolist()
        rhythms[f"{speed_m_s:g}"] = {"frequency_hz": rhythm.frequency_hz}
    return {
        "joint_order": list(JOINT_NAMES),
        "g1_mean_cycle_rad": cycles | {"5": None},
        "g2_rhythm": rhythms,
    }


def test_fade_schedule_start_mid_end():
    assert FADE.weight_at(0.0) == 1.0 and FADE.weight_at(0.35) == 1.0
    assert abs(FADE.weight_at(0.55) - 0.5) < 1e-12
    assert FADE.weight_at(0.75) == 0.0 and FADE.weight_at(1.0) == 0.0
    cosine = FadeSchedule(
        start_weight=2.0, fade_start_fraction=0.0, fade_end_fraction=0.5, shape="cosine"
    )
    assert abs(cosine.weight_at(0.25) - 1.0) < 1e-12 and cosine.weight_at(0.5) == 0.0
    try:
        FadeSchedule(
            start_weight=1.0, fade_start_fraction=0.5, fade_end_fraction=0.5, shape="linear"
        )
    except ValueError:
        return
    raise AssertionError("a fade that never runs must be rejected")


def test_reference_reproduces_sine_gait_and_rhythm():
    reference = GaitReference(_extracted({6.0: 2.3, 8.0: 2.7}))
    speeds_m_s = torch.tensor([6.0, 7.0, 9.0, 3.0])
    expected_hz = torch.tensor([2.3, 2.5, 2.7, 2.3])
    torch.testing.assert_close(reference.frequency_hz(speeds_m_s), expected_hz, atol=0.02, rtol=0)
    phases_rad = torch.linspace(0.0, 2 * math.pi, 37)[:-1]
    for speed_m_s in (6.0, 7.0, 8.0):
        angles_rad = reference.joint_angles_rad(phases_rad, torch.full((36,), speed_m_s))
        expected_rad = torch.tensor(_sine_angles_rad(phases_rad.numpy()), dtype=torch.float32)
        # Bin means plus linear interpolation between bin centres: error ~ A (2 pi / 50)^2 / 8.
        torch.testing.assert_close(angles_rad, expected_rad, atol=0.01, rtol=0)


def test_gait_reference_preserves_original_speed_key():
    extracted = _extracted({6.0: 2.3})
    for field in ("g1_mean_cycle_rad", "g2_rhythm"):
        extracted[field]["6.0"] = extracted[field].pop("6")
    reference = GaitReference(extracted)
    torch.testing.assert_close(
        reference.frequency_hz(torch.tensor([6.0])), torch.tensor([2.3]), atol=0.02, rtol=0
    )


def test_gait_reference_matches_input_device():
    reference = GaitReference(_extracted({6.0: 2.3, 8.0: 2.7}))
    inputs = torch.zeros(2, device="meta")
    assert reference.frequency_hz(inputs).is_meta
    assert reference.joint_angles_rad(inputs, inputs).shape == (2, 12)
    assert all(buffer.is_meta for buffer in reference.buffers())


def test_prior_can_reset_at_equal_episode_time():
    config = GaitPriorConfig(
        kernel_width_rad=0.1,
        minimum_forward_command_m_s=5.0,
        fade=FADE,
        reset_on_equal_episode_time=True,
    )
    prior = GaitReferencePrior(GaitReference(_extracted({6.0: 2.3})), config)
    oscillator = prior.oscillator
    speed_m_s = torch.tensor([6.0])
    assert oscillator.advance(speed_m_s, torch.tensor([0.0])).item() == 0
    assert oscillator.advance(speed_m_s, torch.tensor([0.02])).item() > 0
    assert oscillator.advance(speed_m_s, torch.tensor([0.02])).item() == 0


def test_priors_reject_invalid_kernel_widths():
    gait = GaitPriorConfig(kernel_width_rad=0.1, minimum_forward_command_m_s=5.0, fade=FADE)
    stepping = SteppingPriorConfig(
        kernel_width_rad=0.1,
        full_lateral_command_m_s=0.3,
        full_yaw_command_rad_s=0.5,
        forward_gate_full_m_s=0.4,
        forward_gate_zero_m_s=0.8,
        fade=FADE,
    )
    for config in (gait, stepping):
        for width_rad in (0.0, -0.1, math.inf, math.nan):
            try:
                replace(config, kernel_width_rad=width_rad)
            except ValueError as error:
                assert "kernel_width_rad" in str(error)
            else:
                raise AssertionError("invalid kernel width accepted")


def test_stepping_reference_matches_input_device():
    reference = SteppingReference(SteppingGait())
    phases = torch.zeros(2, device="meta")
    commands = torch.zeros(2, 3, device="meta")
    angles_rad = reference.joint_angles_rad(phases, commands)
    assert angles_rad.is_meta and angles_rad.shape == (2, 12)
    assert all(buffer.is_meta for buffer in reference.buffers())


def _gait_state(tick_index: int):
    """Robots 0 and 2 on the 2.3 Hz sine gait at tick k, robot 1 off by 0.1 rad everywhere."""
    state = zero_state(3)
    state.velocity_commands[:, 0] = torch.tensor([6.0, 6.0, 4.0])
    state.episode_time_s[:] = tick_index * PERIOD_S
    phase_rad = 2 * np.pi * 2.3 * tick_index * PERIOD_S
    angles_rad = torch.tensor(_sine_angles_rad(np.array([phase_rad])), dtype=torch.float32)
    state.joint_positions_rad[:, list(LEG_JOINT_INDICES)] = angles_rad
    state.joint_positions_rad[1, list(LEG_JOINT_INDICES)] += 0.1
    return state


def test_gait_prior_follows_reference_and_is_zero_at_weight_zero():
    reference = GaitReference(_extracted({6.0: 2.3, 8.0: 2.7}))
    config = GaitPriorConfig(kernel_width_rad=0.1, minimum_forward_command_m_s=5.0, fade=FADE)
    prior = GaitReferencePrior(reference, config)
    for tick_index in range(30):
        values = prior(_gait_state(tick_index))
    assert float(values[0]) > 0.99, values
    assert abs(float(values[1]) - math.exp(-1.0)) < 0.02, values  # one sigma off
    assert float(values[2]) == 0.0  # below the prior's command range
    prior.weight.set_training_fraction(0.55)
    assert abs(float(prior(_gait_state(30))[0]) - 0.5) < 0.01
    prior.weight.set_training_fraction(1.0)
    assert torch.count_nonzero(prior(_gait_state(31))) == 0
    # A new episode (clock back to 0) restarts the phase at 0.
    assert float(prior.oscillator.advance(torch.full((3,), 6.0), torch.zeros(3))[0]) == 0.0


def _foot_from_angles(angles_rad: torch.Tensor) -> tuple[torch.Tensor, ...]:
    """Independent forward kinematics: (forward, lateral, up) per leg from the hip axis (m)."""
    legs = angles_rad.reshape(-1, 4, 3)
    hip_rad, thigh_rad, calf_rad = legs.unbind(dim=2)
    forward_m = -THIGH_LENGTH_M * torch.sin(thigh_rad) - WHEEL_BELOW_CALF_M * torch.sin(
        thigh_rad + calf_rad
    )
    plane_up_m = -THIGH_LENGTH_M * torch.cos(thigh_rad) - WHEEL_BELOW_CALF_M * torch.cos(
        thigh_rad + calf_rad
    )
    leg_lateral_m = torch.tensor(SIDE_SIGNS, dtype=torch.float32) * (
        THIGH_LATERAL_M + WHEEL_LATERAL_M
    )
    lateral_m = torch.cos(hip_rad) * leg_lateral_m - torch.sin(hip_rad) * plane_up_m
    up_m = torch.sin(hip_rad) * leg_lateral_m + torch.cos(hip_rad) * plane_up_m
    return forward_m, lateral_m, up_m


def test_stepping_reference_on_hand_made_commands():
    reference = SteppingReference(SteppingGait())
    rest_rad = torch.tensor(
        [[0.0, THIGH_REST_ANGLES_RAD[leg], CALF_REST_ANGLES_RAD[leg]] for leg in range(4)],
        dtype=torch.float32,
    ).reshape(1, 12)
    # Phase 0.2 of a cycle: FL and RR at mid-swing (0.2 / 0.4), FR and RL in stance.
    phase_rad = torch.tensor([0.4 * math.pi])
    standing = reference.joint_angles_rad(phase_rad, torch.zeros(1, 3))
    rest_forward, rest_lateral, rest_up = _foot_from_angles(rest_rad)
    forward_m, lateral_m, up_m = _foot_from_angles(standing)
    torch.testing.assert_close(forward_m, rest_forward, atol=1e-5, rtol=0)
    lift_m = up_m - rest_up
    torch.testing.assert_close(lift_m, torch.tensor([[0.06, 0.0, 0.0, 0.06]]), atol=1e-5, rtol=0)
    # Phase 0: FL and RR start their swing at -d / 2, d = vy (1 - 0.4) / 1.6 s; FR and RL are
    # 1/6 into stance, at d (1/2 - 1/6) = d / 3.
    sideways = reference.joint_angles_rad(torch.zeros(1), torch.tensor([[0.0, 0.3, 0.0]]))
    forward_m, lateral_m, up_m = _foot_from_angles(sideways)
    step_m = 0.3 * 0.6 / 1.6
    expected_shift_m = torch.tensor([[-step_m / 2, step_m / 3, step_m / 3, -step_m / 2]])
    torch.testing.assert_close(lateral_m - rest_lateral, expected_shift_m, atol=1e-5, rtol=0)
    torch.testing.assert_close(forward_m, rest_forward, atol=1e-5, rtol=0)
    torch.testing.assert_close(up_m, rest_up, atol=1e-5, rtol=0)
    # Turning in place counter-clockwise: the FL hip moves backwards and to the left.
    forward_step_m, lateral_step_m = reference.stance_displacement_m(
        torch.tensor([[0.0, 0.0, 1.0]])
    )
    assert forward_step_m[0, 0] < 0 < lateral_step_m[0, 0]
    assert forward_step_m[0, 3] > 0 > lateral_step_m[0, 3]


def test_stepping_prior_gate_and_weight():
    config = SteppingPriorConfig(
        kernel_width_rad=0.1,
        full_lateral_command_m_s=0.3,
        full_yaw_command_rad_s=0.5,
        forward_gate_full_m_s=0.4,
        forward_gate_zero_m_s=0.8,
        fade=FADE,
    )
    prior = SteppingReferencePrior(config)
    commands = torch.tensor(
        [[0.0, 0.3, 0.0], [0.0, 0.0, 0.25], [0.6, 0.3, 0.0], [1.0, 0.3, 0.0], [0.0, 0.0, 0.0]]
    )
    torch.testing.assert_close(prior.command_gate(commands), torch.tensor([1.0, 0.5, 0.5, 0, 0]))
    state = zero_state(5)
    state.velocity_commands[:] = commands
    reference_rad = prior.reference.joint_angles_rad(torch.zeros(5), commands)
    state.joint_positions_rad[:, list(LEG_JOINT_INDICES)] = reference_rad
    torch.testing.assert_close(prior(state), torch.tensor([1.0, 0.5, 0.5, 0, 0]))
    prior.weight.set_training_fraction(0.9)
    assert torch.count_nonzero(prior(state)) == 0


def run():
    results = []
    for name, check in sorted(globals().items()):
        if name.startswith("test_"):
            try:
                check()
                results.append((name, "pass", ""))
            except Exception:
                results.append((name, "FAIL", traceback.format_exc()))
    return results


if __name__ == "__main__":
    for name, status, note in run():
        print(f"[{status}] {name}" + (f"\n{note}" if note else ""))
