"""Check the S4 learning parts: PopArt, groups, tanh Gaussian, GAE per head, mirror, toy PPO."""

import math
import traceback

import torch

from deep.s4.actor import (
    G21_STD_LIMIT,
    ActionLayout,
    ActorConfig,
    SpreadCapSchedule,
    SquashedGaussianActor,
    TanhGaussian,
    parameter_count,
)
from deep.s4.constraints import BarrierConstraint
from deep.s4.critic import CriticConfig, PerTermCritic, PopArtHeads, group_values
from deep.s4.ppo import MirrorTable, MirrorTables, mirror_minibatch, mix_advantages, per_term_gae
from deep.s4.toy import ToyRunSize, build_toy_runner


def test_popart_keeps_outputs_on_statistics_update():
    torch.manual_seed(0)
    heads = PopArtHeads(8, 3, statistics_step=0.5, std_floor=1e-4)
    features = torch.randn(16, 8)
    before = heads.unnormalise(heads(features))
    heads.update_statistics(torch.randn(64, 3) * torch.tensor([10.0, 0.1, 3.0]) + 5.0)
    after = heads.unnormalise(heads(features))
    torch.testing.assert_close(after, before, atol=1e-4, rtol=1e-5)
    assert not torch.allclose(heads.return_std, torch.ones(3))


def test_group_values_are_weighted_sums():
    values = torch.tensor([[1.0, 2.0, 3.0, 4.0, 5.0]])
    groups = group_values(values, torch.tensor([1.0, 0.5]), torch.tensor([2.0, 0.0, 1.0]))
    torch.testing.assert_close(groups, torch.tensor([[2.0, 11.0]]))


def test_tanh_gaussian_log_prob_matches_change_of_variables():
    mean, std, bound = torch.tensor([[0.3]]), torch.tensor([[0.5]]), torch.tensor([2.0])
    distribution = TanhGaussian(mean, std, bound)
    for z_value in (-3.0, -0.4, 0.0, 1.2, 8.0):
        pre_squash = torch.tensor([[z_value]])
        gaussian = math.exp(-0.5 * ((z_value - 0.3) / 0.5) ** 2) / (0.5 * math.sqrt(2 * math.pi))
        jacobian = 2.0 * (1.0 - math.tanh(z_value) ** 2)
        expected = math.log(gaussian) - math.log(jacobian)
        assert abs(float(distribution.log_prob(pre_squash)) - expected) < 1e-3, z_value
    actions, _ = TanhGaussian(torch.zeros(1000, 1), torch.full((1000, 1), 5.0), bound).sample()
    assert float(actions.abs().max()) <= 2.0


def test_actor_spread_respects_group_caps():
    layout = ActionLayout(action_bounds=(0.5, 9.0), is_wheel=(False, True))
    actor = SquashedGaussianActor(
        4, layout, ActorConfig(initial_action_std=1.0, action_std_floor=0.01)
    )
    actor.set_spread_caps(0.3, 0.5)
    torch.testing.assert_close(actor.action_std(), torch.tensor([0.3, 0.5]))
    distribution = actor(torch.zeros(2, 4))
    torch.testing.assert_close(distribution.pre_squash_std[0], torch.tensor([0.6, 0.5 / 9.0]))
    robot_actor = SquashedGaussianActor(
        210,
        ActionLayout((1.0,) * 16, (False,) * 16),
        ActorConfig(initial_action_std=1.0, action_std_floor=0.01),
    )
    assert parameter_count(robot_actor) < 1_000_000  # D98


def test_spread_schedule_ends_below_g21():
    schedule = SpreadCapSchedule(
        leg_start_cap=1.0, wheel_start_cap=0.5, end_cap=0.25, end_fraction=0.5, shape="linear"
    )
    assert schedule.caps_at(0.0) == (1.0, 0.5)
    assert schedule.caps_at(0.25) == (0.625, 0.375)
    assert schedule.caps_at(1.0) == (0.25, 0.25)
    try:
        SpreadCapSchedule(
            leg_start_cap=1.0,
            wheel_start_cap=1.0,
            end_cap=G21_STD_LIMIT,
            end_fraction=1.0,
            shape="linear",
        )
    except ValueError:
        return
    raise AssertionError("an end cap at 0.3 must be rejected (G21)")


def test_gae_per_head_on_hand_trajectory():
    term_values = torch.tensor([[1.0, 0.0], [0.0, 1.0], [2.0, 0.0]]).unsqueeze(1)
    values = torch.tensor([[0.5, 0.0], [0.2, 0.0], [0.1, 0.0]]).unsqueeze(1)
    dones = torch.tensor([[False], [True], [False]])
    advantages, returns = per_term_gae(
        term_values,
        values,
        torch.tensor([[1.0, 2.0]]),
        dones,
        torch.tensor([0.9, 0.5]),
        gae_lambda=0.8,
    )
    expected = torch.tensor([[0.536, 0.4], [-0.2, 1.0], [2.8, 1.0]]).unsqueeze(1)
    torch.testing.assert_close(advantages, expected)
    torch.testing.assert_close(returns, expected + values)
    mixed = mix_advantages(expected, torch.tensor([2.0]), torch.tensor([0.5]))
    torch.testing.assert_close(mixed, 2.0 * expected[..., 0] - 0.5 * expected[..., 1])


def test_mirror_minibatch_appends_mirrored_copy():
    tables = MirrorTables(
        MirrorTable((1, 0), (1.0, -1.0)),
        MirrorTable((0,), (1.0,)),
        MirrorTable((1, 0), (-1.0, 1.0)),
    )
    batch = {
        "actor_observations": torch.tensor([[1.0, 2.0]]),
        "critic_observations": torch.tensor([[7.0]]),
        "pre_squash": torch.tensor([[0.3, -0.4]]),
        "advantages": torch.tensor([1.5]),
    }
    mirrored = mirror_minibatch(batch, tables)
    torch.testing.assert_close(mirrored["actor_observations"][1], torch.tensor([2.0, -1.0]))
    torch.testing.assert_close(mirrored["pre_squash"][1], torch.tensor([0.4, 0.3]))
    torch.testing.assert_close(mirrored["advantages"], torch.tensor([1.5, 1.5]))


def test_barrier_needs_every_weight():
    try:
        BarrierConstraint(
            ("C1_fall", "C2_leg_hit"), {"C1_fall": 1.0}, {"C1_fall": 0.0, "C2_leg_hit": 0.0}
        )
    except ValueError:
        return
    raise AssertionError("a cost without a barrier weight must be rejected")


def test_critic_head_count():
    critic = PerTermCritic(
        5, 27, CriticConfig(popart_statistics_step=0.01, popart_std_floor=1e-3, hidden_sizes=(8,))
    )
    assert critic.values(torch.zeros(3, 5)).shape == (3, 27)


def test_toy_ppo_improves_and_spread_ends_below_cap():
    runner = build_toy_runner(ToyRunSize(), seed=3)
    records = runner.train(40)
    first = sum(record.mean_term_values[0] for record in records[:3]) / 3
    last = sum(record.mean_term_values[0] for record in records[-3:]) / 3
    assert last > first + 0.15, (first, last)
    end_cap = runner.learner.config.spread_caps.end_cap
    assert max(records[-1].action_std) <= end_cap + 1e-6 < G21_STD_LIMIT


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
