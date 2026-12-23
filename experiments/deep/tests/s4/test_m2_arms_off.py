"""With every M2 arm off, B0 is unchanged: registry, head order, PPO losses and actor output.

The expected numbers were produced by the base commit 2505714 (before M2) with the same toy
run (env 8, ticks 8, episode 8, width 16, seed 5, two iterations).
"""

import traceback

import torch

from deep.s4.arms import ArmInputs, S4ArmConfig, build_arm_parts
from deep.s4.costs import CostConfig
from deep.s4.fading import FadeSchedule
from deep.s4.ppo import PpoLearner
from deep.s4.references.priors import STEPPING_PRIOR_TERM_NAME, SteppingPriorConfig
from deep.s4.rewards import RewardConfig
from deep.s4.terms import (
    REWARD_TERM_NAMES,
    TERM_NAMES,
    build_terms,
    term_names,
    with_extra_reward_terms,
)
from deep.s4.toy import TOY_TERM_NAMES, ToyRunSize, build_toy_runner

BASE_LOSSES = (
    {"policy_loss": -0.0257668655, "value_loss": 1.9704205692, "entropy": 0.8904883176,
     "kl": 0.0220144269},
    {"policy_loss": 0.008163015, "value_loss": 1.0359245971, "entropy": 0.0326441526,
     "kl": 0.0355765369},
)  # fmt: skip
BASE_TERM_MEANS = (
    (-0.0118768793, -0.8086719513, 0.2228367925),
    (0.1116116494, -0.5975741148, 0.0988185704),
)
BASE_ACTOR_MEANS = (-0.08115126937627792, 0.020741555839776993, 0.1455053687095642)


def _registry() -> tuple:
    reward_config = RewardConfig(
        heading_sigma_rad=0.3,
        pose_height_sigma_m=0.05,
        pose_pitch_sigma_rad=0.1,
        pose_roll_sigma_rad=0.1,
    )
    cost_config = CostConfig(
        self_clearance_floor_m=0.01, torque_shaping_weight=2.0, body_jerk_weight_s=0.01
    )
    return build_terms(reward_config, cost_config)


def test_registry_unchanged_with_arms_off_and_prior_after_rewards():
    terms = _registry()
    arms_off = build_arm_parts(S4ArmConfig(), ArmInputs(actor_latent_width=16))
    assert arms_off.extra_reward_terms == () and arms_off.extra_losses == ()
    assert arms_off.schedule_hooks == ()
    assert term_names(with_extra_reward_terms(terms, arms_off.extra_reward_terms)) == TERM_NAMES
    stepping = SteppingPriorConfig(
        kernel_width_rad=0.1,
        full_lateral_command_m_s=0.3,
        full_yaw_command_rad_s=0.5,
        forward_gate_full_m_s=0.4,
        forward_gate_zero_m_s=0.8,
        fade=FadeSchedule(
            start_weight=1.0, fade_start_fraction=0.2, fade_end_fraction=0.6, shape="linear"
        ),
    )
    arms_on = build_arm_parts(
        S4ArmConfig(stepping_prior=stepping), ArmInputs(actor_latent_width=16)
    )
    names = term_names(with_extra_reward_terms(terms, arms_on.extra_reward_terms))
    reward_count = len(REWARD_TERM_NAMES)
    assert names[:reward_count] == REWARD_TERM_NAMES
    assert names[reward_count] == STEPPING_PRIOR_TERM_NAME
    assert names[reward_count + 1 :] == TERM_NAMES[reward_count:]
    assert len(arms_on.schedule_hooks) == 1


def test_b0_losses_and_actor_output_match_the_base_commit():
    size = ToyRunSize(env_count=8, steps_per_update=8, episode_ticks=8, hidden_width=16)
    runner = build_toy_runner(size, seed=5)
    arms_off = build_arm_parts(S4ArmConfig(), ArmInputs(actor_latent_width=16))
    runner.learner = PpoLearner(
        runner.learner.parts,
        runner.learner.config,
        TOY_TERM_NAMES,
        extra_losses=arms_off.extra_losses,
    )
    runner.schedule_hooks = arms_off.schedule_hooks
    records = runner.train(2)
    for record, losses, term_means in zip(records, BASE_LOSSES, BASE_TERM_MEANS, strict=True):
        assert record.losses.keys() == losses.keys()
        for name, value in losses.items():
            assert abs(record.losses[name] - value) < 1e-8, (name, record.losses[name], value)
        for got, expected in zip(record.mean_term_values, term_means, strict=True):
            assert abs(got - expected) < 1e-8
    observations = torch.linspace(-1.0, 1.0, 6).reshape(3, 2)
    actor_means = runner.learner.parts.actor(observations).mean.flatten()
    torch.testing.assert_close(actor_means, torch.tensor(BASE_ACTOR_MEANS), atol=1e-7, rtol=0)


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
