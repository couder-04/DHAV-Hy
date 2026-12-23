"""Check every S4 reward and cost term on a hand-made state against a hand-computed value."""

import dataclasses
import math
import traceback

import torch

from deep.s4.costs import CostConfig
from deep.s4.rewards import RewardConfig
from deep.s4.state import zero_state
from deep.s4.terms import TERM_NAMES, build_terms, evaluate_terms, reward_mask

REWARD_CONFIG = RewardConfig(
    heading_sigma_rad=0.4,
    pose_height_sigma_m=0.05,
    pose_pitch_sigma_rad=0.2,
    pose_roll_sigma_rad=0.2,
)
COST_CONFIG = CostConfig(self_clearance_floor_m=0.01, torque_shaping_weight=2.0, body_jerk_weight_s=0.01)
TERMS = build_terms(REWARD_CONFIG, COST_CONFIG)
CLEAR_FK_M = torch.tensor([[0.1, 0.3, 0.3]])


def _state(env_count=1, **overrides):
    """Zero state with clear FK clearances, a far self clearance and the given fields replaced."""
    base = zero_state(env_count)
    defaults = {
        "fk_clearances_m": CLEAR_FK_M.repeat(env_count, 1),
        "min_self_clearance_m": torch.full((env_count,), 0.1),
        "total_mass_kg": torch.full((env_count,), 20.0),
        "base_height_m": torch.full((env_count,), 0.44),
        "wheel_contacts": torch.ones(env_count, 4, dtype=torch.bool),
    }
    return dataclasses.replace(base, **{**defaults, **overrides})


def _term(name, state):
    values = evaluate_terms(TERMS, state)
    return values[:, TERM_NAMES.index(name)]


def _close(actual, expected):
    torch.testing.assert_close(actual, torch.tensor(expected, dtype=torch.float32), atol=1e-5, rtol=0)


def _velocity(vx=0.0, vy=0.0, wz=0.0):
    return torch.tensor([[vx, vy, 0.0]]), torch.tensor([[0.0, 0.0, wz]])


def test_registry_order_and_kinds():
    assert [term.name for term in TERMS] == list(TERM_NAMES)
    assert len(TERM_NAMES) == 13 + 14
    assert int(reward_mask(TERMS).sum()) == 13
    assert "C5a_action_jitter" in TERM_NAMES and "C5b_speed_scaled_jitter" in TERM_NAMES


def test_forward_tracking_per_band_and_progress():
    linear, _ = _velocity(vx=2.1)
    state = _state(
        base_linear_velocity_body_m_s=linear,
        velocity_commands=torch.tensor([[2.0, 0.0, 0.0]]),
        speed_band_index=torch.tensor([1]),
    )
    expected = math.exp(-0.25) + 0.5 * (1 - 0.1 / 2)
    _close(_term("R1_forward_1-3", state), [expected])
    _close(_term("R1_forward_0-1", state), [0.0])
    _close(_term("R2_progress", state), [1.0])
    _close(_term("R4_backward", state), [0.0])


def test_high_speed_bonus_is_capped_by_world():
    linear, _ = _velocity(vx=7.0)
    state = _state(
        base_linear_velocity_body_m_s=linear,
        velocity_commands=torch.tensor([[8.0, 0.0, 0.0]]),
        max_speed_m_s=torch.tensor([6.5]),
    )
    _close(_term("R3_high_speed", state), [1.0])


def test_backward_tracking():
    linear, _ = _velocity(vx=-0.8)
    state = _state(base_linear_velocity_body_m_s=linear, velocity_commands=torch.tensor([[-1.0, 0.0, 0.0]]))
    _close(_term("R4_backward", state), [math.exp(-1.0) + 0.5 * (1 - 0.2 / 2)])


def test_sideways_turning_and_heading():
    linear, angular = _velocity(vy=0.3, wz=0.0)
    state = _state(
        base_linear_velocity_body_m_s=linear,
        base_angular_velocity_body_rad_s=angular,
        velocity_commands=torch.tensor([[0.0, 0.5, 0.05]]),
        heading_error_rad=torch.tensor([0.2]),
    )
    sideways = 0.6 * math.exp(-0.64) + 0.4 * math.exp(-((0.2 / 0.7) ** 2)) + 1.2 * 0.3
    _close(_term("R5_sideways", state), [sideways])
    _close(_term("R6_turning", state), [0.0])
    _close(_term("R7_heading", state), [-(1 - math.exp(-0.25))])


def test_pose_tracking():
    state = _state(
        base_height_m=torch.tensor([0.36]),
        pose_commands=torch.tensor([[-0.1, 0.1, 0.0]]),
    )
    _close(_term("R8_pose", state), [math.exp(-0.16) + math.exp(-0.25) + 1.0])


def test_fall_and_leg_hit():
    tilted = torch.tensor([[0.0, -math.sin(1.1), -math.cos(1.1)], [0.0, 0.0, -1.0]])
    state = _state(2, gravity_body_frame=tilted, base_height_m=torch.tensor([0.44, 0.10]))
    _close(_term("C1_fall", state), [1.0, 1.0])
    floor_hit = torch.zeros(5, 12, dtype=torch.bool)
    floor_hit[0, 4] = True
    state = _state(
        5,
        leg_floor_contacts=floor_hit,
        self_contact_counts=torch.tensor([0, 1, 0, 0, 0]),
        fk_clearances_m=torch.tensor([[0.1, 0.3, 0.3]] * 2 + [[0.1, 0.3, 0.2]] + [[0.1, 0.3, 0.3]] * 2),
        min_self_clearance_m=torch.tensor([0.1, 0.1, 0.1, 0.005, 0.1]),
    )
    _close(_term("C2_leg_hit", state), [1.0, 1.0, 1.0, 1.0, 0.0])


def test_torque_cost():
    torques = torch.zeros(1, 16)
    torques[0, 0], torques[0, 1] = 30.0, -10.0
    upper, lower = torch.zeros(1, 16), torch.zeros(1, 16)
    upper[0, 0], lower[0, 1] = 40.0, -20.0
    overload = torch.zeros(1, 16)
    overload[0, 2] = 0.2
    state = _state(
        applied_torques_nm=torques,
        torque_upper_limits_nm=upper,
        torque_lower_limits_nm=lower,
        torque_overload_run_s=overload,
    )
    _close(_term("C3_torque", state), [1.0 + 2.0 * 0.15])


def test_joint_acceleration_and_jitter():
    accelerations = torch.full((1, 16), 2.0)
    accelerations[0, [3, 7, 11, 15]] = 100.0
    actions, previous, before = torch.zeros(1, 16), torch.zeros(1, 16), torch.zeros(1, 16)
    actions[0, 0], previous[0, 0] = 1.0, 0.5
    before[0, 1] = 1.0
    actions[0, 3] = 5.0  # a wheel: not part of C5
    state = _state(
        joint_accelerations_rad_s2=accelerations,
        actions=actions,
        previous_actions=previous,
        previous_previous_actions=before,
        velocity_commands=torch.tensor([[4.0, 0.0, 0.0]]),
    )
    _close(_term("C4_joint_acceleration", state), [2.0])
    _close(_term("C5a_action_jitter", state), [1.25])
    _close(_term("C5b_speed_scaled_jitter", state), [1.25 * 0.25])


def test_body_jerk_and_attitude():
    state = _state(
        base_linear_acceleration_body_m_s2=torch.tensor([[0.0, 0.0, -20.0]]),
        previous_base_linear_acceleration_body_m_s2=torch.tensor([[1.0, 0.0, -20.0]]),
    )
    _close(_term("C6_body_jerk", state), [20.0 - 1.5 * 9.81 + 0.01 * 50.0])
    rolled = torch.tensor([[0.0, -math.sin(0.2), -math.cos(0.2)]])
    _close(_term("C7_attitude", _state(gravity_body_frame=rolled)), [0.2 - math.radians(8)])
    pitched = torch.tensor([[math.sin(0.15), 0.0, -math.cos(0.15)]] * 2)
    ramping = torch.tensor([False, True])
    state = _state(2, gravity_body_frame=pitched, is_command_ramping=ramping)
    _close(_term("C7_attitude", state), [0.15 - math.radians(5), 0.0])


def test_height_and_hips():
    positions = torch.zeros(2, 16)
    positions[:, 0] = 0.2
    contacts = torch.ones(2, 4, dtype=torch.bool)
    contacts[1, 2] = False
    state = _state(
        2, base_height_m=torch.tensor([0.5, 0.5]), joint_positions_rad=positions, wheel_contacts=contacts
    )
    _close(_term("C8_height_hips", state), [0.015 + 0.05, 0.015])


def test_wheels_and_stance():
    slip = torch.zeros(1, 4)
    slip[0, 0] = 0.1
    first_contact = torch.zeros(1, 4, dtype=torch.bool)
    first_contact[0, 0] = True
    velocities = torch.zeros(1, 16)
    velocities[0, 3] = 46.0
    state = _state(wheel_contact_slip_m_s=slip, wheel_is_first_contact=first_contact, joint_velocities_rad_s=velocities)
    _close(_term("C9_wheels", state), [0.2 + 2.0 * 0.086])
    first_air = torch.tensor([[True, True, False, False]])
    stance = torch.tensor([[0.04, 0.1, 0.0, 0.0]])
    _close(_term("C10_stance", _state(wheel_is_first_air=first_air, wheel_last_stance_s=stance)), [1.0])


def test_efficiency_standstill_spread():
    torques, velocities = torch.zeros(1, 16), torch.zeros(1, 16)
    torques[0, 0], velocities[0, 0] = 10.0, 2.0
    state = _state(
        applied_torques_nm=torques,
        joint_velocities_rad_s=velocities,
        velocity_commands=torch.tensor([[0.5, 0.0, 0.0]]),
    )
    _close(_term("C11_cost_of_transport", state), [20.0 / (20.0 * 9.81)])
    drifting = torch.tensor([[0.03, 0.04, 0.0]] * 2)
    commands = torch.tensor([[0.0, 0.0, 0.0], [0.1, 0.0, 0.0]])
    state = _state(2, base_linear_velocity_body_m_s=drifting, velocity_commands=commands)
    _close(_term("C12_standstill", state), [0.05, 0.0])
    spread = torch.full((1, 16), 0.2)
    spread[0, 5] = 0.4
    _close(_term("C13_policy_spread", _state(action_std=spread)), [0.1])


def test_state_rejects_wrong_shape():
    try:
        _state(base_height_m=torch.zeros(2))
    except ValueError:
        return
    raise AssertionError("a mismatched batch must be rejected")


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
