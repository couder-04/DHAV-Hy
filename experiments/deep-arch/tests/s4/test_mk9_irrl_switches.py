"""CPU tests for MK9 combine/high-speed-relax switches and ipsilateral_floor_m."""

import sys
import traceback
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from deep.s4.actor import ActionLayout, ActorConfig, SquashedGaussianActor, exportable_actor
from deep.s4.rewards.extra import ExtraRewardConfig, load_extra_rewards
from deep.s4.rewards.extra_deepak_mk9 import (
    DEEPAK_MK9_TERM_NAME,
    RELAXED_HIGH_SPEED_TERMS,
    deepak_mk9_terms,
)
from deep.s4.robot_config import load_robot_config
from deep.s4.terms import evaluate_terms, extra_reward_terms
from tests.s4.test_deepak_mk9 import _recipe_fixture
from tests.s4.test_robot_train import _test_config
from tests.s4.test_step0_changes import _backend_stub, _env_config, _standing_reading


def test_extra_reward_defaults_and_validation() -> None:
    default = ExtraRewardConfig()
    assert not default.deepak_mk9
    assert not default.deepak_mk9_combine_weights
    assert not default.deepak_mk9_only_positive
    assert default.deepak_mk9_high_speed_relax_m_s is None
    assert load_extra_rewards(None) == default
    assert load_extra_rewards({}) == default

    for kwargs in (
        {"deepak_mk9_combine_weights": True},
        {"deepak_mk9_only_positive": True},
        {"deepak_mk9_high_speed_relax_m_s": 3.5},
        {"deepak_mk9": True, "deepak_mk9_high_speed_relax_m_s": -0.1},
        {"deepak_mk9": True, "deepak_mk9_high_speed_relax_m_s": float("nan")},
    ):
        try:
            ExtraRewardConfig(**kwargs)
        except ValueError:
            pass
        else:
            raise AssertionError(f"expected ValueError for {kwargs}")


def test_combine_weights_preserves_ppo_weights() -> None:
    with TemporaryDirectory() as directory:
        base = load_robot_config(_test_config(Path(directory)))
        mk9_only = replace(base, extra_rewards=ExtraRewardConfig(deepak_mk9=True))
        assert mk9_only.training_ppo.reward_weights[DEEPAK_MK9_TERM_NAME] == 1.0
        assert mk9_only.training_ppo.reward_weights["R3_high_speed"] == 0.0

        combined_weights = {
            **base.ppo.reward_weights,
            DEEPAK_MK9_TERM_NAME: 1.0,
            "R3_high_speed": 2.5,
        }
        try:
            replace(
                base,
                extra_rewards=ExtraRewardConfig(deepak_mk9=True, deepak_mk9_combine_weights=True),
            )
        except ValueError:
            pass
        else:
            raise AssertionError("expected ValueError when R_deepak_mk9 weight missing")

        combined = replace(
            base,
            ppo=replace(base.ppo, reward_weights=combined_weights),
            extra_rewards=ExtraRewardConfig(deepak_mk9=True, deepak_mk9_combine_weights=True),
        )
        assert combined.training_ppo.reward_weights[DEEPAK_MK9_TERM_NAME] == 1.0
        assert combined.training_ppo.reward_weights["R3_high_speed"] == 2.5


def test_high_speed_relax_scales_choking_terms_and_widens_hip_deadband() -> None:
    state, pose = _recipe_fixture()
    # Set hip abduction = 0.20 rad so default (0.08 deadband) penalizes, relaxed (0.25) gives 0.
    state.joint_positions_rad[:, [0, 4, 8, 12]] = 0.20
    # Row 0: cmd 3.5 m/s (<= onset -> no relax); Row 1: cmd 5.5 m/s (>= onset + 2 -> full relax).
    state.velocity_commands[:, :] = torch.tensor([[3.5, 0.0, 0.0], [5.5, 0.0, 0.0]])
    state.applied_torques_nm[1, [0, 3]] = torch.tensor([-9.0, 6.0])
    state.joint_velocities_rad_s[1, [0, 3]] = torch.tensor([2.0, -3.0])
    state.base_linear_velocity_body_m_s[1, :] = torch.tensor([4.0, 0.1, 0.4])
    state.wheel_contacts[1, :] = torch.tensor([True, False, True, False])
    state.deepak_mk9.saturation_run_ticks[1, [0, 3]] = torch.tensor([4, 10])

    unrelaxed = deepak_mk9_terms(state, pose)
    relaxed = deepak_mk9_terms(state, pose, high_speed_relax_m_s=3.5)

    for key in unrelaxed:
        assert torch.allclose(relaxed[key][0], unrelaxed[key][0], atol=1e-6), key
    for key in RELAXED_HIGH_SPEED_TERMS:
        assert torch.allclose(relaxed[key][1], 0.15 * unrelaxed[key][1], atol=1e-6), key
    for key in ("same_side_clearance", "knee_clearance", "left_right_clearance", "orientation"):
        assert torch.allclose(relaxed[key][1], unrelaxed[key][1], atol=1e-6), key
    assert float(unrelaxed["hip_abd"][1]) < -1.0
    assert float(relaxed["hip_abd"][1]) == 0.0

    # ExtraRewardConfig + terms wiring passes the relax threshold through.
    extra_cfg = ExtraRewardConfig(
        deepak_mk9=True,
        deepak_mk9_combine_weights=True,
        deepak_mk9_high_speed_relax_m_s=3.5,
    )
    specs = extra_reward_terms(extra_cfg, deepak_pose=pose)
    mk9_spec = next(spec for spec in specs if spec.name == DEEPAK_MK9_TERM_NAME)
    wired = mk9_spec.function(state)
    assert isinstance(wired, dict)
    assert float(wired["hip_abd"][1]) == 0.0


def test_ipsilateral_floor_m_termination_and_validation() -> None:
    reading = _standing_reading(3)
    reading.fk_clearances_m[:, 1] = torch.tensor([0.19, 0.20, 0.25])

    default_backend = _backend_stub(_env_config())
    assert default_backend._terminated(reading).tolist() == [False, False, False]

    strict_backend = _backend_stub(_env_config(ipsilateral_floor_m=0.20))
    assert strict_backend._terminated(reading).tolist() == [True, False, False]

    for bad in (-0.01, float("nan"), float("inf")):
        try:
            _env_config(ipsilateral_floor_m=bad)
        except ValueError:
            pass
        else:
            raise AssertionError(f"expected ValueError for ipsilateral_floor_m={bad}")


def test_only_positive_clamps_sum_and_preserves_signed_components() -> None:
    state, pose = _recipe_fixture()
    # Row 0 keeps the strongly negative MK9 sum; set Row 1 to a clean standing pose (> 0 sum).
    state.base_linear_velocity_body_m_s[1].zero_()
    state.base_angular_velocity_body_rad_s[1].zero_()
    state.base_height_m[1] = 0.4405
    state.joint_positions_rad[1, :12] = pose.default_positions_rad
    assert state.deepak_mk9 is not None
    state.deepak_mk9.geometry.knee_clearances_m[1] = 0.12
    state.deepak_mk9.geometry.same_side_clearances_m[1] = 0.30
    state.deepak_mk9.geometry.left_right_clearances_m[1] = 0.30
    state.deepak_mk9.geometry.rear_wheel_forward_from_hip_m[1] = 0.0

    unclamped_specs = extra_reward_terms(ExtraRewardConfig(deepak_mk9=True), deepak_pose=pose)
    clamped_specs = extra_reward_terms(
        ExtraRewardConfig(deepak_mk9=True, deepak_mk9_only_positive=True), deepak_pose=pose
    )

    unclamped_components: dict[str, tuple[tuple[str, ...], torch.Tensor]] = {}
    clamped_components: dict[str, tuple[tuple[str, ...], torch.Tensor]] = {}
    unclamped_values = evaluate_terms(unclamped_specs, state, components=unclamped_components)[:, 0]
    clamped_values = evaluate_terms(clamped_specs, state, components=clamped_components)[:, 0]

    assert float(unclamped_values[0]) < 0.0
    assert float(unclamped_values[1]) > 0.0
    assert float(clamped_values[0]) == 0.0
    assert torch.allclose(clamped_values[1], unclamped_values[1], atol=1e-6)

    names_u, tensor_u = unclamped_components[DEEPAK_MK9_TERM_NAME]
    names_c, tensor_c = clamped_components[DEEPAK_MK9_TERM_NAME]
    assert names_u == names_c
    assert torch.allclose(tensor_c, tensor_u, atol=1e-6)
    assert float(tensor_c[0].sum()) < 0.0


def test_actor_action_units_init_and_torchscript_export() -> None:
    default = ActorConfig(initial_action_std=0.5, action_std_floor=0.05)
    assert not default.mean_head_in_action_units
    assert default.mean_head_init_scale is None

    for bad in (0.0, -0.1, float("nan"), float("inf")):
        try:
            ActorConfig(
                initial_action_std=0.5,
                action_std_floor=0.05,
                mean_head_init_scale=bad,
            )
        except ValueError:
            pass
        else:
            raise AssertionError(f"expected ValueError for mean_head_init_scale={bad}")

    layout = ActionLayout(action_bounds=(10.35, 9.0), is_wheel=(False, True))
    config = ActorConfig(
        initial_action_std=0.35,
        action_std_floor=0.05,
        mean_head_in_action_units=True,
        mean_head_init_scale=0.01,
    )
    torch.manual_seed(0)
    actor = SquashedGaussianActor(16, layout, config)
    assert torch.equal(actor.mean_head.bias, torch.zeros_like(actor.mean_head.bias))

    observations = torch.randn(8, 16)
    eager = actor.act_deterministic(observations)
    assert float(eager.abs().max()) < 0.5

    exported = exportable_actor(actor).eval()
    assert torch.allclose(exported(observations), eager, atol=1e-6)
    scripted = torch.jit.script(exported)
    assert torch.allclose(scripted(observations), eager, atol=1e-6)


def run() -> list[tuple[str, str, str]]:
    results = []
    for name, check in sorted(globals().items()):
        if not name.startswith("test_"):
            continue
        try:
            check()
            results.append((name, "pass", ""))
        except Exception:
            results.append((name, "FAIL", traceback.format_exc()))
    return results


if __name__ == "__main__":
    outcomes = run()
    for name, status, note in outcomes:
        print(f"{status} {name} {note}")
    sys.exit(any(status == "FAIL" for _, status, _ in outcomes))
