"""CPU unit tests for 33-35 rad/s sprint-unblocking costs, skating rewards, prior, and dual-mix."""

import dataclasses
import math
from pathlib import Path

import numpy as np
import torch

from deep.s4.costs import (
    CostConfig,
    body_jerk_and_impacts,
    cost_of_transport,
    height_and_hips,
    short_stance,
    wheel_slip_and_speed,
)
from deep.s4.env.actuator_curves import wheel_torque_limits_nm
from deep.s4.env.config import WheelSpeedCapConfig
from deep.s4.env.mjlab_reader import MjlabReader
from deep.s4.env.state_builder import S4StateBuilder, TickContext
from deep.s4.env.wheel_speed import WheelSpeedCaps
from deep.s4.references.joint_reference import GaitReference
from deep.s4.references.priors import GaitPriorConfig, GaitReferencePrior
from deep.s4.rewards import (
    HIGHSTRIDE_AIR_TIME_TERM_NAME,
    STANCE_RETRACT_TERM_NAME,
    WHEEL_PRESPIN_TERM_NAME,
    RewardConfig,
    SkatingRewardConfig,
    highstride_air_time,
    stance_retract_vel,
    wheel_prespin,
)
from deep.s4.state import LEG_JOINT_INDICES, THIGH_JOINT_INDICES, WHEEL_JOINT_INDICES, zero_state
from deep.s4.terms import (
    TERM_NAMES,
    build_terms,
    evaluate_terms,
    skating_reward_terms,
    with_extra_reward_terms,
)
from tests.s3 import run_checks
from tests.s4.test_m2_references import FADE, _extracted, _sine_angles_rad
from tests.s4.test_mjlab_reader import ENV_COUNT as READER_ENV_COUNT
from tests.s4.test_mjlab_reader import MARGIN_M, _robot, _sensors


def _cost_config(**overrides) -> CostConfig:
    return CostConfig(
        self_clearance_floor_m=0.03,
        torque_shaping_weight=2.0,
        body_jerk_weight_s=0.01,
        **overrides,
    )


def _reward_config() -> RewardConfig:
    return RewardConfig(
        heading_sigma_rad=0.4,
        pose_height_sigma_m=0.05,
        pose_pitch_sigma_rad=0.2,
        pose_roll_sigma_rad=0.2,
    )


def test_c9_live_wheel_cap_and_signed_touchdown_slip(_out_dir: Path) -> None:
    velocities = torch.zeros(2, 16)
    velocities[0, list(WHEEL_JOINT_INDICES)] = 35.0
    velocities[1, list(WHEEL_JOINT_INDICES)] = 33.5
    caps = torch.tensor([[34.0] * 4, [35.0] * 4])
    state = dataclasses.replace(
        zero_state(2),
        joint_velocities_rad_s=velocities,
        wheel_contacts=torch.ones(2, 4, dtype=torch.bool),
        wheel_speed_cap_rad_s=caps,
    )
    # Default uses fixed 44 rad/s limit -> zero overspeed at 35 rad/s.
    torch.testing.assert_close(wheel_slip_and_speed(state, _cost_config()), torch.zeros(2))
    # Live cap minus 1 rad/s: env 0 limit=33 (2 rad/s over x 4 wheels), env 1 limit=34 (0 over).
    live_cost = wheel_slip_and_speed(state, _cost_config(use_live_wheel_cap_limit=True))
    torch.testing.assert_close(
        live_cost, torch.tensor([4.0 * 2.0 * 0.086, 0.0]), atol=1e-6, rtol=0
    )

    # Signed slip via MjlabReader: v_con_x = (v_hub + w x (0, 0, -R))_x.
    robot = _robot()
    robot.data.body_link_lin_vel_w[:, :, 0] = 3.0  # hubs moving forward at +3.0 m/s
    robot.data.body_link_ang_vel_w = torch.zeros_like(robot.data.body_link_lin_vel_w)
    wheel_body_ids = [robot.body_names.index(f"{leg}_wheel") for leg in ("FL", "FR", "RL", "RR")]
    # Env 0: slow wheel (omega_y = 20 rad/s -> rim 1.72 m/s < 3.0 -> +1.28 m/s braking slip).
    # Env 1: fast wheel (omega_y = 45 rad/s -> rim 3.87 m/s > 3.0 -> -0.87 m/s spinout slip).
    robot.data.body_link_ang_vel_w[0, wheel_body_ids, 1] = 20.0
    robot.data.body_link_ang_vel_w[1, wheel_body_ids, 1] = 45.0
    reader = MjlabReader(robot, _sensors(), MARGIN_M, signed_touchdown_slip=True)
    ones = torch.ones(READER_ENV_COUNT, 16)
    reading = reader.read(ones, ones)
    torch.testing.assert_close(
        reading.wheel_contact_slip_m_s[0], torch.full((4,), 3.0 - 20.0 * 0.086), atol=1e-5, rtol=0
    )
    torch.testing.assert_close(
        reading.wheel_contact_slip_m_s[1], torch.full((4,), 3.0 - 45.0 * 0.086), atol=1e-5, rtol=0
    )

    # Asymmetric deadbands (+0.15 brake, -0.35 spinout) and 3x on first_contact.
    slip_state = dataclasses.replace(
        zero_state(3),
        wheel_contacts=torch.ones(3, 4, dtype=torch.bool),
        wheel_is_first_contact=torch.tensor(
            [[True, False, False, False], [False, False, False, False], [True, False, False, False]]
        ),
        wheel_contact_slip_m_s=torch.tensor(
            [
                [0.55, 0.10, 0.0, 0.0],  # +0.55 brake on TD (3x*(0.55-0.15)=1.20), +0.10 deadband
                [-0.50, -0.30, 0.0, 0.0],  # -0.50 spinout steady (1x*(0.50-0.35)=0.15), -0.30 dead
                [0.10, -0.25, 0.0, 0.0],  # inside both deadbands -> 0
            ]
        ),
    )
    signed_cost = wheel_slip_and_speed(slip_state, _cost_config(signed_touchdown_slip=True))
    torch.testing.assert_close(signed_cost, torch.tensor([1.20, 0.15, 0.0]), atol=1e-5, rtol=0)


def test_c10_stance_gate_and_c8_hip_height_floor(_out_dir: Path) -> None:
    stance_state = dataclasses.replace(
        zero_state(2),
        wheel_is_first_air=torch.tensor([[True, False, False, False]] * 2),
        wheel_last_stance_s=torch.tensor([[0.035, 0.1, 0.1, 0.1]] * 2),
        velocity_commands=torch.tensor([[2.0, 0.0, 0.0], [3.5, 0.0, 0.0]]),
    )
    torch.testing.assert_close(short_stance(stance_state, _cost_config()), torch.tensor([1.0, 1.0]))
    torch.testing.assert_close(
        short_stance(stance_state, _cost_config(stance_max_command_m_s=2.5)),
        torch.tensor([1.0, 0.0]),
    )

    positions = torch.zeros(2, 16)
    positions[:, 0] = 0.25  # between 0.15 tight limit and 0.30 relaxed limit
    airborne = torch.tensor([[False, True, True, True], [False, True, True, True]])
    posture_state = dataclasses.replace(
        zero_state(2),
        base_height_m=torch.tensor([0.36, 0.44]),
        joint_positions_rad=positions,
        wheel_contacts=airborne,
        velocity_commands=torch.tensor([[6.0, 0.0, 0.0], [1.0, 0.3, 0.0]]),
    )
    # Default relaxes hip on airborne wheels (both envs get 0 hip excess).
    default_c8 = height_and_hips(posture_state, _cost_config())
    torch.testing.assert_close(default_c8, torch.tensor([0.05, 0.0]), atol=1e-6, rtol=0)
    # Strafe-only relax + quadratic height floor at 0.40 m (weight 150):
    # Env 0: linear 0.05 + hip (0.25-0.15=0.10) + quad 150*(0.04^2)=0.24 = 0.39.
    # Env 1: strafe vy=0.3 relaxes hip -> 0.0.
    sprint_c8 = height_and_hips(
        posture_state,
        _cost_config(
            strafe_only_hip_relax=True,
            low_height_floor_m=0.40,
            low_height_penalty_weight=150.0,
        ),
    )
    torch.testing.assert_close(sprint_c8, torch.tensor([0.39, 0.0]), atol=1e-5, rtol=0)


def test_c11_cot_taper_and_c6_high_speed_impact_threshold(_out_dir: Path) -> None:
    torques = torch.zeros(3, 16)
    velocities = torch.zeros(3, 16)
    torques[:, 0] = 10.0
    velocities[:, 0] = 4.0
    cot_state = dataclasses.replace(
        zero_state(3),
        applied_torques_nm=torques,
        joint_velocities_rad_s=velocities,
        total_mass_kg=torch.full((3,), 20.0),
        velocity_commands=torch.tensor([[3.0, 0.0, 0.0], [5.5, 0.0, 0.0], [8.0, 0.0, 0.0]]),
    )
    base_cot = cost_of_transport(cot_state, _cost_config())
    tapered_cot = cost_of_transport(
        cot_state,
        _cost_config(cot_taper_start_m_s=4.5, cot_taper_end_m_s=6.5, cot_taper_min_scale=0.05),
    )
    torch.testing.assert_close(
        tapered_cot, base_cot * torch.tensor([1.0, 0.525, 0.05]), atol=1e-6, rtol=0
    )

    accel = torch.tensor([[0.0, 0.0, 2.5 * 9.81], [0.0, 0.0, 2.5 * 9.81], [0.0, 0.0, 4.0 * 9.81]])
    impact_state = dataclasses.replace(
        zero_state(3),
        base_linear_acceleration_body_m_s2=accel,
        previous_base_linear_acceleration_body_m_s2=accel,
        velocity_commands=torch.tensor([[3.0, 0.0, 0.0], [5.0, 0.0, 0.0], [5.0, 0.0, 0.0]]),
    )
    lifted = body_jerk_and_impacts(
        impact_state,
        _cost_config(high_speed_impact_onset_m_s=4.5, high_speed_impact_threshold_g=3.5),
    )
    torch.testing.assert_close(
        lifted, torch.tensor([1.0 * 9.81, 0.0, 0.5 * 9.81]), atol=1e-5, rtol=0
    )


def test_skating_reward_terms_and_air_time_tracking(_out_dir: Path) -> None:
    cfg = SkatingRewardConfig()
    # 1. wheel_prespin: swing-only, targets live cap - 3.0 = 31 rad/s for cap=34.
    vel = torch.zeros(2, 16)
    vel[0, list(WHEEL_JOINT_INDICES)] = 31.0  # hits target
    vel[1, list(WHEEL_JOINT_INDICES)] = 31.0
    prespin_state = dataclasses.replace(
        zero_state(2),
        joint_velocities_rad_s=vel,
        wheel_contacts=torch.tensor([[False, False, True, True], [True, True, True, True]]),
        wheel_speed_cap_rad_s=torch.full((2, 4), 34.0),
        velocity_commands=torch.tensor([[5.0, 0.0, 0.0], [5.0, 0.0, 0.0]]),
    )
    torch.testing.assert_close(wheel_prespin(prespin_state, cfg), torch.tensor([0.5, 0.0]))

    # 2. stance_retract_vel: stance-only, rewards positive dq_thigh up to 14 rad/s.
    thigh_vel = torch.zeros(2, 16)
    thigh_vel[0, list(THIGH_JOINT_INDICES)] = 14.0
    thigh_vel[1, list(THIGH_JOINT_INDICES)] = -14.0
    retract_state = dataclasses.replace(
        zero_state(2),
        joint_velocities_rad_s=thigh_vel,
        wheel_contacts=torch.tensor([[True, True, False, False], [True, True, True, True]]),
        velocity_commands=torch.tensor([[5.0, 0.0, 0.0], [5.0, 0.0, 0.0]]),
    )
    torch.testing.assert_close(stance_retract_vel(retract_state, cfg), torch.tensor([0.5, 0.0]))

    # 3. highstride_air_time via S4StateBuilder tracking 0.20 s airborne then touchdown.
    builder = S4StateBuilder(READER_ENV_COUNT, 0.02, 0.8)
    reader = MjlabReader(_robot(), _sensors(), MARGIN_M)
    ones = torch.ones(READER_ENV_COUNT, 16)
    ctx = TickContext(
        velocity_commands=torch.tensor([[6.0, 0.0, 0.0], [2.0, 0.0, 0.0]]),
        pose_commands=torch.zeros(READER_ENV_COUNT, 3),
        is_command_ramping=torch.zeros(READER_ENV_COUNT, dtype=torch.bool),
        heading_target_rad=torch.zeros(READER_ENV_COUNT),
        actions=torch.zeros(READER_ENV_COUNT, 16),
        action_std=torch.zeros(READER_ENV_COUNT, 16),
        max_speed_m_s=torch.full((READER_ENV_COUNT,), 9.0),
        total_mass_kg=torch.full((READER_ENV_COUNT,), 15.0),
        speed_band_index=torch.zeros(READER_ENV_COUNT, dtype=torch.int64),
    )
    # Tick 0: grounded -> ticks 1..10: airborne (0.20 s) -> tick 11: touchdown!
    reading_ground = reader.read(ones, ones)
    reading_air = dataclasses.replace(reading_ground, wheel_normal_force_n=torch.zeros(2, 4))
    builder.build(reading_ground, ctx)
    for _ in range(10):
        air_state = builder.build(reading_air, ctx)
        torch.testing.assert_close(highstride_air_time(air_state, cfg), torch.zeros(2))
    td_state = builder.build(reading_ground, ctx)
    assert td_state.wheel_last_air_s is not None
    torch.testing.assert_close(td_state.wheel_last_air_s, torch.full((2, 4), 0.20), atol=1e-5, rtol=0)
    # Env 0 (vx=6.0 -> gate=1.0): 4 wheels * (0.20 - 0.14) = 0.24; env 1 (vx=2.0 -> gate=0): 0.0.
    torch.testing.assert_close(
        highstride_air_time(td_state, cfg), torch.tensor([0.24, 0.0]), atol=1e-5, rtol=0
    )

    # 4. Wiring via with_extra_reward_terms keeps default TERM_NAMES intact.
    base_terms = build_terms(_reward_config(), _cost_config())
    assert tuple(term.name for term in base_terms) == TERM_NAMES
    skating_terms = with_extra_reward_terms(base_terms, skating_reward_terms(cfg))
    names = tuple(term.name for term in skating_terms)
    assert WHEEL_PRESPIN_TERM_NAME not in TERM_NAMES
    assert WHEEL_PRESPIN_TERM_NAME in names
    assert STANCE_RETRACT_TERM_NAME in names
    assert HIGHSTRIDE_AIR_TIME_TERM_NAME in names
    assert evaluate_terms(skating_terms, td_state).shape == (2, len(TERM_NAMES) + 3)


def test_gait_prior_state_nearest_is_phase_invariant_and_velocity_aware(_out_dir: Path) -> None:
    freq_hz = 2.3
    reference = GaitReference(_extracted({6.0: freq_hz, 8.0: 2.7}))
    phase_prior = GaitReferencePrior(
        reference,
        GaitPriorConfig(kernel_width_rad=0.1, minimum_forward_command_m_s=5.0, fade=FADE),
    )
    nearest_prior = GaitReferencePrior(
        reference,
        GaitPriorConfig(
            kernel_width_rad=0.1,
            minimum_forward_command_m_s=5.0,
            fade=FADE,
            lookup_mode="state_nearest",
            velocity_kernel_width_rad_s=2.0,
            velocity_weight=0.5,
        ),
    )
    # Build a state shifted by 60 deg (pi/3) from wall-clock phase 0 at t=0 so both
    # q(pi/3) != q(0) and dq(pi/3) != 0:
    # Robot 0: on-cycle (+q, +dq); Robot 1: same q, frozen dq=0 (off-cycle velocity); Robot 2: low cmd.
    phase_rad = np.array([math.pi / 3.0])
    dt_s = 1e-4
    q_shift = _sine_angles_rad(phase_rad)[0]
    dq_shift = (_sine_angles_rad(phase_rad + 2 * math.pi * freq_hz * dt_s)[0] - q_shift) / dt_s
    state = zero_state(3)
    state.velocity_commands[:, 0] = torch.tensor([6.0, 6.0, 4.0])
    state.episode_time_s[:] = 0.0
    leg_ids = list(LEG_JOINT_INDICES)
    state.joint_positions_rad[:, leg_ids] = torch.tensor(q_shift, dtype=torch.float32)
    state.joint_velocities_rad_s[0, leg_ids] = torch.tensor(dq_shift, dtype=torch.float32)
    state.joint_velocities_rad_s[1, leg_ids] = 0.0
    state.joint_velocities_rad_s[2, leg_ids] = torch.tensor(dq_shift, dtype=torch.float32)

    wall_values = phase_prior(state)
    nearest_values = nearest_prior(state)
    # Wall-clock phase prior at phase=0 penalizes robot 0 (at phase pi/3); state_nearest rewards it!
    assert float(wall_values[0]) < 0.05
    assert float(nearest_values[0]) > 0.90
    # Zero velocity at mid-stride gets strictly lower reward than matching (+q, +dq).
    assert float(nearest_values[1]) < float(nearest_values[0]) - 0.1
    assert float(nearest_values[2]) == 0.0


def test_wheel_speed_caps_dual_mix_per_robot_split_and_limits(_out_dir: Path) -> None:
    robot_count = 64
    applied = torch.empty((robot_count, 4))
    cfg = WheelSpeedCapConfig(model="clip", range_rad_s=(32.0, 36.0), anneal_fraction=0.5)
    caps = WheelSpeedCaps(cfg, applied, seed=7, model="dual_mix", dual_mix_torque_line_share=0.5)
    caps.reset(torch.ones(robot_count, dtype=torch.bool))
    caps.schedule(0.5)  # progress = 1.0
    assert ((applied >= 32.0) & (applied <= 36.0)).all()
    torque_line_count = int(caps.is_torque_line.sum())
    assert 16 <= torque_line_count <= 48  # balanced 50/50 split

    # Verify per-robot torque limits match clip on clip rows and torque_line on torque_line rows.
    speeds = torch.full((robot_count, 4), 35.0)
    lower_nm, upper_nm = caps.wheel_torque_limits_nm(speeds)
    clip_low, clip_high = wheel_torque_limits_nm(speeds, cap_rad_s=applied, model="clip")
    line_low, line_high = wheel_torque_limits_nm(speeds, cap_rad_s=applied, model="torque_line")
    expected_low = torch.where(caps.is_torque_line[:, None], line_low, clip_low)
    expected_high = torch.where(caps.is_torque_line[:, None], line_high, clip_high)
    torch.testing.assert_close(lower_nm, expected_low, atol=1e-6, rtol=0)
    torch.testing.assert_close(upper_nm, expected_high, atol=1e-6, rtol=0)

    # Partial reset only redraws masked robots.
    before_mask = caps.is_torque_line.clone()
    reset_mask = torch.zeros(robot_count, dtype=torch.bool)
    reset_mask[:8] = True
    caps.reset(reset_mask)
    torch.testing.assert_close(caps.is_torque_line[8:], before_mask[8:])


def run(output_dir: Path | None = None) -> list[tuple[str, str, str]]:
    """Run all 33-35 rad/s skating term and dual-mix unit tests."""
    return run_checks(output_dir or Path("/tmp/deep-swarm-ppo"), globals())


if __name__ == "__main__":
    for name, status, note in run():
        print(f"[{status}] {name}" + (f"\n{note}" if note else ""))
