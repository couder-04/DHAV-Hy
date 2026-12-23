"""CPU unit tests for B0 PPO, PopArt, mirror, safety, clearance, and blow-up fixes."""

import dataclasses
import math
from pathlib import Path

import torch

from deep.s4.costs import CostConfig, leg_hit, policy_spread
from deep.s4.costs.safety import soft_fk_clearance_cost
from deep.s4.critic.popart import PopArtHeads
from deep.s4.env.mjlab_reader import MjlabReader
from deep.s4.env.robot_environment import RobotEnvironment, RobotEnvironmentConfig
from deep.s4.ppo import ActorWarmup, MirrorTable, MirrorTables, PpoLearner, PpoRunner
from deep.s4.ppo.diagnostics import speed_diagnostics
from deep.s4.ppo.mirror import mirror_minibatch
from deep.s4.rewards import RewardConfig, forward_tracking
from deep.s4.state import zero_state
from deep.s4.terms import (
    ALIVE_BONUS_TERM_NAME,
    TERM_NAMES,
    alive_bonus_term,
    build_terms,
    evaluate_terms,
    with_extra_reward_terms,
)
from deep.s4.toy import TOY_TERM_NAMES, ToyRunSize, build_toy_runner
from tests.s3 import run_checks
from tests.s4.test_mjlab_reader import ENV_COUNT as READER_ENV_COUNT
from tests.s4.test_mjlab_reader import MARGIN_M, _robot, _sensors
from tests.s4.test_robot_environment import ENV_COUNT, FakeBackend, _environment


def _runner(**settings) -> PpoRunner:
    size = ToyRunSize(env_count=8, steps_per_update=8, episode_ticks=8, hidden_width=8)
    runner = build_toy_runner(size, seed=11)
    learner = runner.learner
    runner.learner = PpoLearner(
        learner.parts,
        dataclasses.replace(learner.config, **settings),
        TOY_TERM_NAMES,
        mirror_tables=learner.mirror_tables,
    )
    return runner


def _base_cost_config(**overrides) -> CostConfig:
    return CostConfig(
        self_clearance_floor_m=0.03,
        torque_shaping_weight=2.0,
        body_jerk_weight_s=0.01,
        **overrides,
    )


def _base_reward_config(**overrides) -> RewardConfig:
    return RewardConfig(
        heading_sigma_rad=0.4,
        pose_height_sigma_m=0.05,
        pose_pitch_sigma_rad=0.2,
        pose_roll_sigma_rad=0.2,
        **overrides,
    )


def test_policy_spread_bypass_alive_bonus_and_direct_std_penalty(_out_dir: Path) -> None:
    state = zero_state(2)
    state = dataclasses.replace(state, action_std=torch.full((2, 16), 0.8))
    assert float(policy_spread(state, _base_cost_config()).min()) > 0.0
    bypassed = policy_spread(state, _base_cost_config(enable_policy_spread_cost=False))
    torch.testing.assert_close(bypassed, torch.zeros(2))

    base_terms = build_terms(_base_reward_config(), _base_cost_config())
    assert tuple(term.name for term in base_terms) == TERM_NAMES
    with_alive = with_extra_reward_terms(base_terms, (alive_bonus_term(2.5),))
    assert ALIVE_BONUS_TERM_NAME not in TERM_NAMES
    alive_col = [term.name for term in with_alive].index(ALIVE_BONUS_TERM_NAME)
    torch.testing.assert_close(evaluate_terms(with_alive, state)[:, alive_col], torch.full((2,), 2.5))

    runner = _runner(action_std_penalty_weight=10.0, action_std_penalty_target=0.2)
    actor = runner.learner.parts.actor
    actor.reset_action_std(0.8)
    std_before = actor.action_std().detach().clone()
    (record,) = runner.train(1)
    assert "action_std_penalty" in record.losses and record.losses["action_std_penalty"] > 0.0
    assert bool((actor.action_std() < std_before).all())


def test_cat_physical_only_separates_soft_fk_from_hard_hits(_out_dir: Path) -> None:
    floor_hit = torch.zeros(5, 12, dtype=torch.bool)
    floor_hit[0, 2] = True
    state = dataclasses.replace(
        zero_state(5),
        leg_floor_contacts=floor_hit,
        self_contact_counts=torch.tensor([0, 1, 0, 0, 0]),
        fk_clearances_m=torch.tensor(
            [
                [0.15, 0.30, 0.30],
                [0.15, 0.30, 0.30],
                [0.07, 0.23, 0.22],  # soft FK breach, above hard floors (0.04, 0.20, 0.20)
                [0.03, 0.30, 0.30],  # hard FK breach
                [0.15, 0.30, 0.30],  # near miss only
            ]
        ),
        min_self_clearance_m=torch.tensor([0.1, 0.1, 0.1, 0.1, 0.01]),
    )
    default_hits = leg_hit(state, _base_cost_config())
    torch.testing.assert_close(default_hits, torch.tensor([1.0, 1.0, 1.0, 1.0, 1.0]))

    physical_only = leg_hit(state, _base_cost_config(cat_physical_only=True))
    torch.testing.assert_close(physical_only, torch.tensor([1.0, 1.0, 0.0, 0.0, 0.0]))

    with_hard_fk = leg_hit(
        state,
        _base_cost_config(cat_physical_only=True, hard_fk_clearance_floors_m=(0.04, 0.20, 0.20)),
    )
    torch.testing.assert_close(with_hard_fk, torch.tensor([1.0, 1.0, 0.0, 1.0, 0.0]))

    soft_cost = soft_fk_clearance_cost(state, _base_cost_config(cat_physical_only=True))
    torch.testing.assert_close(
        soft_cost,
        torch.tensor([0.0, 0.0, 0.01 + 0.02 + 0.02, 0.05, 0.0]),
        atol=1e-6,
        rtol=0,
    )


def test_terrain_relative_calf_clearance_and_body_xz_projection(_out_dir: Path) -> None:
    robot = _robot()
    # Place RR calf at world z = 0.05 above a downhill/uphill slope at z = -0.20 -> clearance 0.25.
    calf_ground_m = torch.tensor([[0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, -0.20]])
    # Splay FL wheel laterally in +y by +0.30 m while compressing FL-RL x distance to 0.20 m.
    fl_idx = robot.body_names.index("FL_wheel")
    rl_idx = robot.body_names.index("RL_wheel")
    robot.data.body_link_pos_w[:, fl_idx] = torch.tensor([0.10, 0.50, 0.086])
    robot.data.body_link_pos_w[:, rl_idx] = torch.tensor([-0.10, 0.20, 0.086])
    # Rotate env 1 by 90 deg yaw around z so body X aligns with world Y.
    yaw_90 = math.pi / 2.0
    robot.data.root_link_quat_w[1] = torch.tensor([math.cos(yaw_90 / 2), 0.0, 0.0, math.sin(yaw_90 / 2)])
    # In env 1, rotate all 4 wheels with 90 deg yaw (body X = world Y, body Y = -world X):
    # FL-RL has dx_body=0.18, dy_body=-0.40; FR-RR has dx_body=0.60, dy_body=0.0.
    fr_idx = robot.body_names.index("FR_wheel")
    rr_idx = robot.body_names.index("RR_wheel")
    robot.data.body_link_pos_w[1, fl_idx] = torch.tensor([0.40, 0.09, 0.086])
    robot.data.body_link_pos_w[1, rl_idx] = torch.tensor([0.00, -0.09, 0.086])
    robot.data.body_link_pos_w[1, fr_idx] = torch.tensor([0.20, 0.30, 0.086])
    robot.data.body_link_pos_w[1, rr_idx] = torch.tensor([0.20, -0.30, 0.086])

    default_reader = MjlabReader(robot, _sensors(), MARGIN_M)
    fixed_reader = MjlabReader(
        robot,
        _sensors(),
        MARGIN_M,
        terrain_relative_calf_clearance=True,
        body_xz_ipsilateral_clearance=True,
    )
    ones = torch.ones(READER_ENV_COUNT, 16)
    default_reading = default_reader.read(ones, ones, calf_terrain_height_m=calf_ground_m)
    fixed_reading = fixed_reader.read(ones, ones, calf_terrain_height_m=calf_ground_m)

    # Default keeps raw world z = 0.05 and 3D hypotenuse sqrt(0.2^2 + 0.3^2) = 0.3606.
    torch.testing.assert_close(default_reading.fk_clearances_m[:, 0], torch.tensor([0.20, 0.05]))
    assert float(default_reading.fk_clearances_m[0, 1]) > 0.35

    # Fixed subtracts terrain under RR calf (0.05 - (-0.20) = 0.25 -> min calf is 0.20)
    # and projects FL-RL into body-XZ (0.20 m for env 0, 0.18 m for yawed env 1).
    torch.testing.assert_close(fixed_reading.fk_clearances_m[:, 0], torch.tensor([0.20, 0.20]))
    torch.testing.assert_close(
        fixed_reading.fk_clearances_m[:, 1], torch.tensor([0.20, 0.18]), atol=1e-5, rtol=0
    )


def test_positive_forward_command_gate_and_speed_diagnostics(_out_dir: Path) -> None:
    state = zero_state(2)
    state = dataclasses.replace(
        state,
        velocity_commands=torch.tensor([[0.0, 0.0, 0.0], [2.0, 0.0, 0.0]]),
        base_linear_velocity_body_m_s=torch.tensor([[0.0, 0.0, 0.0], [2.0, 0.0, 0.0]]),
    )
    torch.testing.assert_close(
        forward_tracking(state, _base_reward_config()), torch.tensor([1.5, 1.5])
    )
    torch.testing.assert_close(
        forward_tracking(state, _base_reward_config(require_positive_forward_command=True)),
        torch.tensor([0.0, 1.5]),
    )

    diag = speed_diagnostics(
        [torch.tensor([0.0, 2.0, 4.0, 10.0])],
        [torch.tensor([9.0, 2.0, 6.0, 10.0])],
        [torch.tensor([5, 1, 3, 5])],
    )
    assert abs(float(diag["achieved_vx_mean_m_s"]) - 4.0) < 1e-6
    assert abs(float(diag["achieved_vx_p95_m_s"]) - 9.1) < 1e-5
    # p99 of [0, 2, 4, 10] at rank 2.97 = 4 + 0.97 * 6 = 9.82; the maximum is the top robot-tick.
    assert abs(float(diag["achieved_vx_p99_m_s"]) - 9.82) < 1e-5
    assert float(diag["achieved_vx_max_m_s"]) == 10.0
    assert abs(float(diag["raw_stick_speed_mae_m_s"]) - 2.75) < 1e-6
    per_band = diag["raw_stick_speed_tracking_mae_m_s"]
    assert isinstance(per_band, dict) and abs(per_band["9+"] - 4.5) < 1e-6
    assert per_band["1-3"] == 0.0 and per_band["0-1"] is None


def test_popart_first_batch_init_and_unclipped_value_loss(_out_dir: Path) -> None:
    torch.manual_seed(0)
    heads = PopArtHeads(6, 2, statistics_step=0.001, std_floor=1e-3, init_from_first_batch=True)
    features = torch.randn(16, 6)
    before = heads.unnormalise(heads(features))
    batch_one = torch.randn(64, 2) * torch.tensor([50.0, 2.0]) + torch.tensor([500.0, -10.0])
    heads.update_statistics(batch_one)
    after = heads.unnormalise(heads(features))
    torch.testing.assert_close(after, before, atol=1e-3, rtol=1e-4)
    torch.testing.assert_close(heads.return_mean, batch_one.mean(dim=0), atol=1e-4, rtol=1e-5)
    # Second batch uses step = max(0.001, 0.5) = 0.5 -> exact 2-batch mean.
    batch_two = torch.randn(64, 2) * torch.tensor([10.0, 1.0]) + torch.tensor([100.0, 4.0])
    heads.update_statistics(batch_two)
    expected_mean = 0.5 * (batch_one.mean(dim=0) + batch_two.mean(dim=0))
    torch.testing.assert_close(heads.return_mean, expected_mean, atol=1e-4, rtol=1e-5)

    # Resumed non-default heads should NOT snap on the first call with init_from_first_batch=True.
    resumed = PopArtHeads(6, 2, statistics_step=0.01, std_floor=1e-3)
    resumed.load_state_dict(heads.state_dict())
    old_mean = resumed.return_mean.clone()
    resumed.update_statistics(torch.zeros(16, 2), init_from_first_batch=True)
    torch.testing.assert_close(resumed.return_mean, 0.99 * old_mean, atol=1e-4, rtol=1e-5)

    # Unclipped value loss keeps nonzero gradient even when predicted exceeds old + value_clip.
    clipped_learner = _runner(use_value_clip=True, value_clip=0.2).learner
    unclipped_learner = _runner(use_value_clip=False, value_clip=0.2).learner
    unclipped_learner.parts.critic.load_state_dict(clipped_learner.parts.critic.state_dict())
    obs = torch.randn(8, 3)
    with torch.no_grad():
        predicted = clipped_learner.parts.critic(obs)
    minibatch = {
        "critic_observations": obs,
        "old_values": clipped_learner.parts.critic.heads.unnormalise(predicted - 0.5),
        "returns": clipped_learner.parts.critic.heads.unnormalise(predicted + 5.0),
    }
    clipped_loss = clipped_learner._value_loss(minibatch)
    clipped_loss.backward()
    clipped_grad = clipped_learner.parts.critic.heads.linear.bias.grad.abs().sum().item()
    unclipped_loss = unclipped_learner._value_loss(minibatch)
    unclipped_loss.backward()
    unclipped_grad = unclipped_learner.parts.critic.heads.linear.bias.grad.abs().sum().item()
    assert clipped_grad == 0.0 and unclipped_grad > 0.0


def test_kl_early_stop_actor_only_and_analytic_kl(_out_dir: Path) -> None:
    limit = 1e-6
    runner = _runner(
        actor_learning_rate=1e-2,
        critic_learning_rate=1e-3,
        kl_early_stop=limit,
        kl_early_stop_actor_only=True,
    )
    (record,) = runner.train(1)
    actor = runner.learner.parts.actor
    critic_param = next(runner.learner.parts.critic.parameters())
    actor_steps = record.diagnostics["actor_minibatch_steps"]
    total_steps = record.diagnostics["minibatch_steps"]
    assert isinstance(actor_steps, int) and 0 < actor_steps < total_steps == 20
    assert runner.learner.optimizer.state[actor.log_action_std]["step"].item() == actor_steps
    assert runner.learner.optimizer.state[critic_param]["step"].item() == total_steps

    # Analytic KL is 0 at step 0, finite and immune to extreme pre_squash tail outliers.
    analytic_runner = _runner(kl_estimator="analytic")
    rollout, last_values = analytic_runner.collect()
    batch = analytic_runner.learner._prepare_batch(rollout, last_values, critic_only=False)
    batch["pre_squash"] = torch.full_like(batch["pre_squash"], 12.0)
    losses = analytic_runner.learner._losses(batch)
    assert float(losses["kl"]) == 0.0
    (analytic_record,) = analytic_runner.train(1)
    assert math.isfinite(analytic_record.losses["kl"]) and analytic_record.losses["kl"] >= 0.0


def test_recompute_mirrored_old_log_probs_gives_unit_step_zero_ratio(_out_dir: Path) -> None:
    tables = MirrorTables(
        MirrorTable((0, 1), (1.0, -1.0)),
        MirrorTable((0, 1, 2), (1.0, -1.0, 1.0)),
        MirrorTable((0,), (-1.0,)),
    )
    runner = _runner(recompute_mirrored_old_log_probs=True)
    learner = runner.learner
    learner.mirror_tables = tables
    with torch.no_grad():
        learner.parts.actor.mean_head.bias.fill_(0.7)
    rollout, last_values = runner.collect()

    fixed_batch = learner._prepare_batch(rollout, last_values, critic_only=False)
    fixed_mirrored = mirror_minibatch(fixed_batch, tables)
    with torch.no_grad():
        dist = learner.parts.actor(fixed_mirrored["actor_observations"])
        fixed_ratio = (dist.log_prob(fixed_mirrored["pre_squash"]) - fixed_mirrored["old_log_probs"]).exp()
    torch.testing.assert_close(fixed_ratio, torch.ones_like(fixed_ratio), atol=1e-5, rtol=0)

    learner.config = dataclasses.replace(learner.config, recompute_mirrored_old_log_probs=False)
    legacy_batch = learner._prepare_batch(rollout, last_values, critic_only=False)
    legacy_mirrored = mirror_minibatch(legacy_batch, tables)
    with torch.no_grad():
        legacy_dist = learner.parts.actor(legacy_mirrored["actor_observations"])
        legacy_ratio = (
            legacy_dist.log_prob(legacy_mirrored["pre_squash"]) - legacy_mirrored["old_log_probs"]
        ).exp()
    assert float((legacy_ratio.chunk(2)[1] - 1.0).abs().max()) > 0.1


def test_finite_term_blowup_guard_and_warmup_spread_caps(_out_dir: Path) -> None:
    class FiniteBlowUpBackend(FakeBackend):
        def step(self, actions):
            stepped = super().step(actions)
            if self.step_count == 2:
                # Huge finite joint velocity creates huge finite joint acceleration (C4 > 1e4).
                stepped.reading.joint_velocities_rad_s[2] = 1e5
            return stepped

    env, _backend, _belief = _environment(FiniteBlowUpBackend())
    guarded_env = RobotEnvironment(
        env.parts,
        RobotEnvironmentConfig(
            region_top_m_s=11.0, heading_gain_per_s=0.5, max_abs_term_value=1e4
        ),
    )
    guarded_env.reset()
    std = torch.full((ENV_COUNT, 16), 0.2)
    guarded_env.step(torch.zeros(ENV_COUNT, 16), std)
    step_two = guarded_env.step(torch.zeros(ENV_COUNT, 16), std)
    assert bool(guarded_env.last_nonfinite_mask[2]) and not bool(guarded_env.last_nonfinite_mask[:2].any())
    assert step_two.dones.tolist() == [False, False, True]
    assert not bool(step_two.time_outs[2])
    assert float(step_two.term_values[2].abs().sum()) == 0.0
    assert guarded_env.last_achieved_vx_m_s is not None and torch.isnan(guarded_env.last_achieved_vx_m_s[2])

    # Warmup spread caps flag applies caps during critic_only hold when enabled.
    warmup = ActorWarmup(hold_updates=2, ramp_updates=0, start_learning_rate=0.0)
    capped_runner = _runner(actor_warmup=warmup, apply_spread_caps_during_warmup=True)
    capped_runner.learner.parts.actor.reset_action_std(1.0)
    (first_record,) = capped_runner.train(1, start=0, total=2)
    assert max(first_record.action_std) <= capped_runner.learner.config.spread_caps.caps_at(0.0)[0] + 1e-6

    uncapped_runner = _runner(actor_warmup=warmup, apply_spread_caps_during_warmup=False)
    uncapped_runner.learner.parts.actor.reset_action_std(1.0)
    before_caps = uncapped_runner.learner.parts.actor.action_std_caps.clone()
    uncapped_runner.train(1, start=0, total=2)
    torch.testing.assert_close(uncapped_runner.learner.parts.actor.action_std_caps, before_caps)


def run(output_dir: Path | None = None) -> list[tuple[str, str, str]]:
    """Run all B0 fix unit tests."""
    return run_checks(output_dir or Path("/tmp/deep-swarm-ppo"), globals())


if __name__ == "__main__":
    for name, status, note in run():
        print(f"[{status}] {name}" + (f"\n{note}" if note else ""))
