"""CPU coverage of PPO actor startup, rate controls, and checkpoint compatibility."""

import math
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import torch

from deep.s4.ppo import ActorWarmup, PpoLearner, PpoRunner
from deep.s4.robot_checkpoint import resume_robot_checkpoint, save_robot_checkpoint
from deep.s4.robot_train import _finite_or_none
from deep.s4.toy import TOY_TERM_NAMES, ToyRunSize, build_toy_runner
from tests.s3 import run_checks


def _runner(**settings) -> PpoRunner:
    size = ToyRunSize(env_count=8, steps_per_update=8, episode_ticks=8, hidden_width=8)
    runner = build_toy_runner(size, seed=23)
    learner = runner.learner
    runner.learner = PpoLearner(learner.parts, replace(learner.config, **settings), TOY_TERM_NAMES)
    return runner


def test_explicit_defaults_keep_the_shared_optimizer(_out_dir):
    implicit = _runner(desired_kl=0.01)
    expected = implicit.train(4)
    explicit = _runner(
        desired_kl=0.01,
        actor_learning_rate=None,
        critic_learning_rate=None,
        actor_warmup=None,
        kl_adaptation="minibatch",
        kl_early_stop=None,
    )
    actual = explicit.train(4)
    for before, after in zip(expected, actual, strict=True):
        assert before.losses == after.losses
        assert before.mean_term_values == after.mean_term_values
        assert before.diagnostics == after.diagnostics
    assert len(explicit.learner.optimizer.param_groups) == 1
    torch.testing.assert_close(
        implicit.learner.parts.actor.state_dict(),
        explicit.learner.parts.actor.state_dict(),
        rtol=0,
        atol=0,
    )


def test_critic_only_hold_and_ramp_continue_across_train_calls(_out_dir):
    runner = _runner(
        actor_learning_rate=8e-4,
        critic_learning_rate=2e-3,
        actor_warmup=ActorWarmup(hold_updates=2, ramp_updates=3, start_learning_rate=2e-4),
        desired_kl=0.01,
    )
    learner = runner.learner
    actor_before = {name: value.clone() for name, value in learner.parts.actor.state_dict().items()}
    with patch.object(learner, "_adapt_learning_rate", wraps=learner._adapt_learning_rate) as adapt:
        held = runner.train(2, start=7, total=20)
        torch.testing.assert_close(learner.parts.actor.state_dict(), actor_before, rtol=0, atol=0)
        assert all(
            parameter not in learner.optimizer.state
            for parameter in learner.parts.actor.parameters()
        )
        critic_steps = learner.optimizer.state[next(learner.parts.critic.parameters())]["step"]
        assert critic_steps.item() == 40
        ramped = runner.train(3, start=9, total=20)
        adapt.assert_not_called()
        (after,) = runner.train(1, start=12, total=20)
        assert adapt.call_count == 20
    records = [*held, *ramped, after]
    assert [record.diagnostics["actor_learning_rate"] for record in records] == [
        0.0,
        0.0,
        2e-4,
        5e-4,
        8e-4,
        8e-4,
    ]
    assert all(record.diagnostics["critic_learning_rate"] == 2e-3 for record in records)


def test_update_adaptation_is_once_per_update_and_only_changes_actor(_out_dir):
    runner = _runner(
        actor_learning_rate=3e-3, critic_learning_rate=7e-4, desired_kl=1e-8, kl_adaptation="update"
    )
    learner = runner.learner
    with patch.object(learner, "_adapt_learning_rate", wraps=learner._adapt_learning_rate) as adapt:
        first, second = runner.train(2)
    assert adapt.call_count == 2
    assert [call.args[0] for call in adapt.call_args_list] == [
        first.losses["kl"],
        second.losses["kl"],
    ]
    assert first.diagnostics["learning_rate"] == second.diagnostics["actor_learning_rate"] == 2e-3
    assert learner.optimizer.param_groups[1]["lr"] == 7e-4


def test_kl_adaptation_off_keeps_actor_rate(_out_dir):
    runner = _runner(actor_learning_rate=3e-3, desired_kl=1e-8, kl_adaptation="off")
    (record,) = runner.train(1)
    assert record.losses["kl"] > 2e-8
    assert runner.learner.optimizer.param_groups[0]["lr"] == 3e-3


def test_running_kl_early_stop_skips_the_threshold_crossing_step(_out_dir):
    limit = 1e-6
    runner = _runner(actor_learning_rate=1e-2, kl_early_stop=limit)
    (record,) = runner.train(1)
    step_count = record.diagnostics["minibatch_steps"]
    assert isinstance(step_count, int) and 0 < step_count < 20
    actor = runner.learner.parts.actor
    assert runner.learner.optimizer.state[actor.log_action_std]["step"].item() == step_count
    assert record.losses["kl"] > limit


def test_empty_optimizer_resume_runs_a_low_kl_actor_update(out_dir: Path):
    source = _runner(learning_rate=1e-3)
    source.learner.parts.actor.reset_action_std(1.0)
    path = out_dir / "dagger_student.pt"
    save_robot_checkpoint(path, source.learner, 17)
    checkpoint = torch.load(path, weights_only=True)
    assert checkpoint["optimizer"]["state"] == {}
    for optimizer_key_present in (True, False):
        if not optimizer_key_present:
            del checkpoint["optimizer"]
            torch.save(checkpoint, path)
        runner = _runner(
            learning_rate=1e-3,
            actor_warmup=ActorWarmup(ramp_updates=3, start_learning_rate=1e-5),
            desired_kl=0.01,
        )
        start, _ = resume_robot_checkpoint(path, runner.learner)
        actor = runner.learner.parts.actor
        weight_before = actor.mean_head.weight.detach().clone()
        (record,) = runner.train(1, start=start, total=40)
        assert start == 17 and record.diagnostics["actor_learning_rate"] == 1e-5
        assert record.diagnostics["minibatch_steps"] == 20
        assert not torch.equal(actor.mean_head.weight, weight_before)
        mean_kl = record.losses["kl"]
        assert 0.0 < mean_kl < 0.05
        print(f"Empty-Adam resume (optimizer key {optimizer_key_present}): KL {mean_kl:.9g}")


def test_adam_moments_survive_checkpoint_group_changes(out_dir: Path):
    first = _runner()
    first.train(1)
    original = first.learner
    path = out_dir / "ppo.pt"
    save_robot_checkpoint(path, original, 1)
    for config in ({"actor_learning_rate": 1e-4, "critic_learning_rate": 7e-4}, {}):
        learner = _runner(**config).learner
        resume_robot_checkpoint(path, learner)
        for before, after in zip(original.parameters, learner.parameters, strict=True):
            torch.testing.assert_close(
                learner.optimizer.state[after], original.optimizer.state[before]
            )
        save_robot_checkpoint(path, learner, 1)


def test_nonfinite_gradient_minibatches_are_skipped_not_applied(_out_dir):
    runner = _runner(learning_rate=1e-3)
    learner = runner.learner
    actor = learner.parts.actor
    weight_before = actor.mean_head.weight.detach().clone()
    real_losses = PpoLearner._losses

    def poisoned(self, minibatch, **options):
        losses = real_losses(self, minibatch, **options)
        return losses | {"value_loss": losses["value_loss"] * float("nan")}

    with patch.object(PpoLearner, "_losses", poisoned):
        (record,) = runner.train(1)
    assert record.diagnostics["minibatch_steps"] == 0  # nothing applied
    assert record.diagnostics["skipped_nonfinite_steps"] > 0
    assert torch.equal(actor.mean_head.weight, weight_before)
    assert all(torch.isfinite(value).all() for value in learner.parts.critic.state_dict().values())
    assert all(math.isfinite(value) for value in record.losses.values())  # loggable as JSON
    assert _finite_or_none({"kl": [1.0, math.inf], "nested": {"x": -math.inf}}) == {
        "kl": [1.0, None],
        "nested": {"x": None},
    }
    (record,) = runner.train(1)  # healthy minibatches still train
    assert record.diagnostics["skipped_nonfinite_steps"] == 0
    assert not torch.equal(actor.mean_head.weight, weight_before)


def test_extreme_log_ratio_keeps_the_policy_loss_finite(_out_dir):
    runner = _runner(learning_rate=1e-3)
    real_losses = PpoLearner._losses

    def far_from_old(self, minibatch, **options):  # old log-probs 500 nats away from the new ones
        return real_losses(
            self, minibatch | {"old_log_probs": minibatch["old_log_probs"] - 500}, **options
        )

    with patch.object(PpoLearner, "_losses", far_from_old):
        (record,) = runner.train(1)
    assert record.diagnostics["skipped_nonfinite_steps"] == 0
    assert math.isfinite(record.losses["policy_loss"])


def run(out_dir: Path) -> list[tuple[str, str, str]]:
    return run_checks(out_dir, globals())
