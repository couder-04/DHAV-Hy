"""M2.3 checks: Aux-PPO heads learn and train the trunk; anchor distances on hand cases."""

import math
import traceback
from dataclasses import replace

import torch

from deep.s4.actor import ActionLayout, ActorConfig, SquashedGaussianActor, TanhGaussian
from deep.s4.auxiliary import (
    AnchorConfig,
    AnchorLoss,
    AuxiliaryConfig,
    AuxiliaryLoss,
    AuxiliaryTarget,
    anchor_distance,
    privileged_field_columns,
    world_value_columns,
)
from deep.s4.fading import FadeSchedule
from deep.s4.observations.privileged import privileged_state_size
from deep.s4.ppo import PpoLearner
from deep.s4.toy import TOY_TERM_NAMES, ToyRunSize, build_toy_runner
from deep.s4.toy.setup import toy_ppo_config

SPEED_TARGET = AuxiliaryTarget(
    name="speed", critic_columns=(0,), loss_kind="mse", scale=1.0, weight=1.0
)
FADE = FadeSchedule(
    start_weight=1.0, fade_start_fraction=0.0, fade_end_fraction=0.5, shape="linear"
)


def _actor() -> SquashedGaussianActor:
    return SquashedGaussianActor(
        2,
        ActionLayout(action_bounds=(1.0,), is_wheel=(False,)),
        ActorConfig(initial_action_std=0.5, action_std_floor=0.02, hidden_sizes=(16, 16)),
    )


def test_target_columns_follow_the_critic_layout():
    assert privileged_field_columns(210, "base_linear_velocity_body_m_s") == (210, 211, 212)
    assert privileged_field_columns(210, "base_angular_velocity_body_rad_s") == (213, 214, 215)
    assert world_value_columns(210, ("mu", "c_r")) == (
        210 + privileged_state_size(),
        210 + privileged_state_size() + 4,
    )


def test_aux_loss_falls_and_reaches_the_trunk():
    torch.manual_seed(0)
    actor = _actor()
    flag_target = AuxiliaryTarget(
        name="moving", critic_columns=(2,), loss_kind="bce", scale=1.0, weight=0.5
    )
    loss = AuxiliaryLoss(AuxiliaryConfig(targets=(SPEED_TARGET, flag_target), loss_weight=1.0), 16)
    optimizer = torch.optim.Adam([*actor.parameters(), *loss.parameters()], lr=3e-3)
    observations = torch.rand(256, 2) * 2.0 - 1.0
    critic = torch.cat((observations, (observations[:, :1] > 0).float()), dim=1)
    batch = {"actor_observations": observations, "critic_observations": critic}
    history = []
    for _ in range(150):
        total = loss(batch, actor(observations), actor)["auxiliary"]
        optimizer.zero_grad()
        total.backward()
        if not history:
            trunk_gradient = actor.trunk[0].weight.grad
            assert trunk_gradient is not None and float(trunk_gradient.abs().sum()) > 0
            assert actor.mean_head.weight.grad is None  # the aux path skips the mean head
        optimizer.step()
        history.append(float(total.detach()))
    assert history[-1] < 0.2 * history[0], (history[0], history[-1])


def test_aux_loss_joins_the_ppo_update():
    size = ToyRunSize(env_count=16, steps_per_update=8, episode_ticks=8, hidden_width=16)
    runner = build_toy_runner(size, seed=1)
    aux = AuxiliaryLoss(AuxiliaryConfig(targets=(SPEED_TARGET,), loss_weight=0.5), 16)
    runner.learner = PpoLearner(
        runner.learner.parts, toy_ppo_config(size), TOY_TERM_NAMES, extra_losses=(aux,)
    )
    head_ids = {id(parameter) for parameter in aux.parameters()}
    assert head_ids <= {id(parameter) for parameter in runner.learner.parameters}
    records = runner.train(2)
    assert "extra/auxiliary" in records[-1].losses and "speed" in aux.last_target_losses


def test_learner_places_aux_heads_on_actor_device_before_optimizer():
    size = ToyRunSize(env_count=2, steps_per_update=2, episode_ticks=2, hidden_width=16)
    runner = build_toy_runner(size, seed=0)
    parts = runner.learner.parts
    aux = AuxiliaryLoss(AuxiliaryConfig(targets=(SPEED_TARGET,), loss_weight=1.0), 16)
    learner = PpoLearner(
        replace(parts, actor=parts.actor.to("meta")),
        toy_ppo_config(size),
        TOY_TERM_NAMES,
        extra_losses=(aux,),
    )
    optim_ids = {
        id(parameter) for group in learner.optimizer.param_groups for parameter in group["params"]
    }
    assert all(parameter.is_meta and id(parameter) in optim_ids for parameter in aux.parameters())


def test_anchor_distances_on_hand_cases():
    bounds = torch.ones(2)
    policy = TanhGaussian(torch.tensor([[0.5, -1.0]]), torch.tensor([[1.0, 2.0]]), bounds)
    anchor = TanhGaussian(torch.zeros(1, 2), torch.ones(1, 2), bounds)
    l2 = anchor_distance(policy, anchor, "mean_l2")
    assert abs(float(l2) - (0.25 + 1.0) / 2) < 1e-6
    # KL(anchor || policy), per action: log(s / s_a) + (s_a^2 + (m_a - m)^2) / (2 s^2) - 1/2.
    expected_kl = (0.0 + (1 + 0.25) / 2 - 0.5) + (math.log(2.0) + (1 + 1) / 8 - 0.5)
    assert abs(float(anchor_distance(policy, anchor, "kl")) - expected_kl) < 1e-6
    same = anchor_distance(anchor, anchor, "kl")
    assert abs(float(same)) < 1e-7


class _FixedPolicy(torch.nn.Module):
    """An anchor that always returns mean 0, spread 1."""

    def __init__(self) -> None:
        super().__init__()
        self.bias = torch.nn.Parameter(torch.zeros(1))

    def forward(self, observations: torch.Tensor) -> TanhGaussian:
        mean = torch.zeros(observations.shape[0], 1) + self.bias
        return TanhGaussian(mean, torch.ones_like(mean), torch.ones(1))


def test_anchor_loss_weight_gate_and_zero():
    config = AnchorConfig(
        distance="mean_l2", fade=FADE, advantage_gate=0.25, anchor_input="actor_observations"
    )
    loss = AnchorLoss(_FixedPolicy(), config)
    assert list(loss.parameters()) == [] and not loss.anchor_policy.bias.requires_grad
    policy = TanhGaussian(torch.tensor([[1.0], [2.0]]), torch.ones(2, 1), torch.ones(1))
    batch = {"actor_observations": torch.zeros(2, 2), "advantages": torch.tensor([1.0, -1.0])}
    # Only the second sample is anchored (advantage below the gate): mean of (0, 4) = 2.
    assert abs(float(loss(batch, policy, None)["anchor"]) - 2.0) < 1e-6
    loss.weight.set_training_fraction(0.25)
    assert abs(float(loss(batch, policy, None)["anchor"]) - 1.0) < 1e-6
    loss.weight.set_training_fraction(0.5)
    assert float(loss(batch, policy, None)["anchor"]) == 0.0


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
