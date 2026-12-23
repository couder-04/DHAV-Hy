"""Check the S4 training wiring: the dry loop on the toy, and B0's robot learner parts."""

import traceback
from dataclasses import replace
from unittest.mock import patch

import torch

from deep.s4.actor import ActorConfig, parameter_count
from deep.s4.critic import CriticConfig
from deep.s4.terms import COST_TERM_NAMES, TERM_NAMES
from deep.s4.toy import ToyRunSize, build_toy_runner
from deep.s4.train import run_dry
from deep.s4.wiring import RobotLearnerSpec, build_robot_learner_parts, robot_action_layout


def test_dry_loop_runs():
    summaries = run_dry(2, seed=0)
    assert [summary["iteration"] for summary in summaries] == [0, 1]
    assert all(
        torch.isfinite(torch.tensor(list(summary["losses"].values()))).all()
        for summary in summaries
    )


def test_robot_learner_parts():
    layout = robot_action_layout(4.0)
    assert layout.action_bounds[3] == 9.0 and layout.action_bounds[0] == 4.0
    assert sum(layout.is_wheel) == 4 and layout.is_wheel[15]
    spec = RobotLearnerSpec(
        actor_observation_size=210,
        critic_observation_size=400,
        leg_action_bound=4.0,
        actor=ActorConfig(initial_action_std=1.0, action_std_floor=0.01),
        critic=CriticConfig(popart_statistics_step=0.01, popart_std_floor=1e-3, hidden_sizes=(16,)),
        barrier_weights=dict.fromkeys(COST_TERM_NAMES, 1.0),
        cost_budgets=dict.fromkeys(COST_TERM_NAMES, 0.0),
    )
    parts = build_robot_learner_parts(spec)
    assert parts.critic.values(torch.zeros(2, 400)).shape == (2, len(TERM_NAMES))
    actions = parts.actor.act_deterministic(torch.zeros(2, 210))
    assert actions.shape == (2, 16)
    # D100 states about 274 k for 512-256-128 on ~210 inputs (mean head, plus 16 spreads).
    assert abs(parameter_count(parts.actor) - 274_000) < 5_000


def test_raw_rollout_log_excludes_time_out_bootstrap():
    size = ToyRunSize(env_count=4, steps_per_update=1, episode_ticks=1, hidden_width=4)
    runner = build_toy_runner(size, seed=0)
    runner.learner.config = replace(runner.learner.config, log_raw_term_values=True)
    rollout, _ = runner.collect()
    assert rollout.dones.all()
    expected = (rollout.term_values - runner.learner.discounts * rollout.values).mean((0, 1))
    torch.testing.assert_close(rollout.mean_raw_term_values, expected)
    assert not torch.allclose(rollout.mean_raw_term_values, rollout.term_values.mean((0, 1)))


def test_constraint_receives_estimated_rollout_cost():
    size = ToyRunSize(env_count=4, steps_per_update=1, episode_ticks=1, hidden_width=4)
    runner = build_toy_runner(size, seed=0)
    learner = runner.learner
    calls = []

    def estimate(rollout, returns):
        calls.append(rollout)
        return returns.new_tensor([2.0])

    learner.parts = replace(learner.parts, estimate_costs=estimate)
    learner.config = replace(learner.config, epoch_count=1, minibatch_count=1)
    rollout, last_values = runner.collect()
    learner.update(rollout, last_values, entropy_coefficient=0.0)
    assert len(calls) == 1 and calls[0] is rollout
    torch.testing.assert_close(learner.parts.constraint.violations(), torch.tensor([1.0]))


def test_critic_warmup_freezes_actor_at_resume_origin():
    runner = build_toy_runner(ToyRunSize(env_count=4, steps_per_update=2, hidden_width=4), seed=7)
    learner = runner.learner
    actor, critic = learner.parts.actor, learner.parts.critic
    rollout, last_values = runner.collect()
    learner.update(rollout, last_values, entropy_coefficient=0.01)
    actor_before = [param.detach().clone() for param in actor.parameters()]
    critic_before = [param.detach().clone() for param in critic.parameters()]
    learning_rate = learner.learning_rate
    learner.config = replace(learner.config, critic_warmup_updates=2)
    for update in (8, 9):
        (record,) = runner.train(1, start=update, total=12)
        assert record.losses["policy_loss"] == 0.0
        assert record.diagnostics["learning_rate"] == learning_rate
        for before, after in zip(actor_before, actor.parameters(), strict=True):
            assert torch.equal(before, after)
    assert any(
        not torch.equal(before, after)
        for before, after in zip(critic_before, critic.parameters(), strict=True)
    )
    runner.train(1, start=10, total=12)
    assert any(
        not torch.equal(before, after)
        for before, after in zip(actor_before, actor.parameters(), strict=True)
    )


def test_drop_nonfinite_robots_before_all_minibatches():
    size = ToyRunSize(env_count=4, steps_per_update=2, hidden_width=4)
    runner = build_toy_runner(size, seed=7)
    reference = build_toy_runner(size, seed=7)
    rollout, last_values = runner.collect()
    keep = torch.tensor([0, 2])
    expected = rollout.select_robots(keep)
    rollout.nonfinite_robot_mask = torch.tensor([False, True, False, True])
    rollout.actor_observations[:, rollout.nonfinite_robot_mask] = torch.nan
    rollout.term_values[:, rollout.nonfinite_robot_mask] = torch.nan
    learner = runner.learner
    learner.config = replace(learner.config, drop_nonfinite_samples=True)
    torch.manual_seed(8)
    actual_losses = learner.update(rollout, last_values, entropy_coefficient=0.01)
    torch.manual_seed(8)
    expected_losses = reference.learner.update(
        expected, last_values[keep], entropy_coefficient=0.01
    )
    assert actual_losses == expected_losses
    for actual, target in zip(learner.parameters, reference.learner.parameters, strict=True):
        assert torch.equal(actual, target)
    rollout.nonfinite_robot_mask.fill_(True)
    before = [param.detach().clone() for param in learner.parameters]
    assert not any(learner.update(rollout, last_values, entropy_coefficient=0.01).values())
    assert all(value is None for value in learner.last_kl_percentiles.values())
    assert all(
        torch.equal(param, old) for param, old in zip(learner.parameters, before, strict=True)
    )


def test_ppo_diagnostics_across_rollouts():
    size = ToyRunSize(env_count=4, steps_per_update=2, episode_ticks=3, hidden_width=4)
    runner = build_toy_runner(size, seed=7)
    environment = runner.environment
    original_step = environment.step
    masks = iter(((1,), (1, 2), (), ()))
    nonfinite_mask = torch.zeros(size.env_count, dtype=torch.bool)

    def step(actions, action_std):
        result = original_step(actions, action_std)
        mask = next(masks)
        nonfinite_mask.copy_(torch.tensor([index in mask for index in range(size.env_count)]))
        return result

    with (
        patch.object(environment, "last_nonfinite_mask", nonfinite_mask, create=True),
        patch.object(environment, "step", side_effect=step),
    ):
        first, second = runner.train(2)
    assert first.diagnostics["mean_episode_length_ticks"] is None
    assert first.diagnostics["nonfinite_robot_count"] == 2
    assert second.diagnostics["mean_episode_length_ticks"] == 3
    assert second.diagnostics["nonfinite_robot_count"] == 0
    assert second.diagnostics["mean_action_std"] == sum(second.action_std) / len(second.action_std)
    assert second.diagnostics["learning_rate"] == runner.learner.learning_rate
    assert second.diagnostics["constraint_multipliers"] == {"effort": torch.tensor(0.05).item()}


def test_kl_percentiles_measure_pre_step_samples():
    size = ToyRunSize(env_count=4, steps_per_update=2, hidden_width=4)
    learner_runner = build_toy_runner(size, seed=7)
    learner = learner_runner.learner
    learner.config = replace(learner.config, epoch_count=1, minibatch_count=1)
    rollout, last_values = learner_runner.collect()
    log_ratios = torch.linspace(-1, 1, 8).reshape(2, 4)
    rollout.log_probs -= log_ratios
    losses = learner.update(rollout, last_values, entropy_coefficient=0.0)
    expected = log_ratios.exp() - 1 - log_ratios
    torch.testing.assert_close(torch.tensor(losses["kl"]), expected.mean())
    quantiles = torch.quantile(expected, torch.tensor([0.5, 0.9, 0.99, 1.0]))
    torch.testing.assert_close(torch.tensor(list(learner.last_kl_percentiles.values())), quantiles)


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
