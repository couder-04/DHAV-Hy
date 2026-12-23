"""Unit tests for Code Pack 2A DAgger distillation fixes and wheel velocity-ratio shim."""

import sys
import traceback
from pathlib import Path

import torch
from torch import Tensor, nn

from deep.s1.frame_layout import FRAME_SIZE, WHEEL_JOINTS
from deep.s4.actor import ActionLayout, ActorConfig, SquashedGaussianActor, TanhGaussian
from deep.s4.distill import (
    AggregatedDataset,
    BetaSchedule,
    DaggerConfig,
    DaggerParts,
    DaggerTrainer,
    EpisodeFilterBuffer,
    rescale_wheel_velocity_targets,
)
from deep.s4.mirror_table import action_entries, build_table, frame_entries
from deep.s4.ppo.environment import EnvironmentStep
from deep.s4.toy import PointMassEnvironment


class _SaturatedTwoJointTeacher(nn.Module):
    """Two-action teacher: joint 0 is a mild leg (bound 10), joint 1 is a saturated wheel (9)."""

    def __init__(self) -> None:
        super().__init__()
        self.register_buffer("bounds", torch.tensor([10.0, 9.0]))

    def forward(self, observations: Tensor) -> TanhGaussian:
        batch = observations.shape[0]
        leg_mean = 0.05 * observations[:, :1]
        # Saturated wheel pre-squash mean -> tanh(12.0) = 1.0 -> exact bound 9.0 (45 rad/s).
        wheel_mean = torch.full((batch, 1), 12.0, device=observations.device)
        mean = torch.cat((leg_mean, wheel_mean), dim=1)
        return TanhGaussian(mean, torch.full_like(mean, 0.1), self.bounds)


class _ActionTargetExternalTeacher(nn.Module):
    """External teacher exposing both dagger_means (with atanh) and dagger_actions (no atanh)."""

    def __init__(self, bounds: Tensor) -> None:
        super().__init__()
        self.register_buffer("bounds", bounds)

    def _raw_actions(self, observations: Tensor) -> Tensor:
        leg = 0.5 * observations[:, :1]
        wheel = torch.full_like(leg, 12.0)  # exceeds wheel bound 9.0 (e.g. 60 rad/s / 5)
        return torch.cat((leg, wheel), dim=1)

    def dagger_means(self, observations: Tensor) -> Tensor:
        corrected = self._raw_actions(observations) / self.bounds
        return corrected.clamp(-1.0 + 1e-6, 1.0 - 1e-6).atanh()

    def dagger_actions(self, observations: Tensor) -> Tensor:
        return self._raw_actions(observations).clamp(-self.bounds, self.bounds)


class _ScriptedSafetyEnvironment:
    """Deterministic toy environment with controlled falls, self-contacts, and NaN events."""

    def __init__(self, env_count: int = 4, episode_ticks: int = 6) -> None:
        self.env_count = env_count
        self.episode_ticks = episode_ticks
        self.actor_observation_size = 2
        self.critic_observation_size = 2
        self.term_names = ("R1", "C1_fall")
        self.reward_term_count = 1
        self.tick = 0
        self.executed_actions: list[Tensor] = []
        self.last_self_contact_mask = torch.zeros(env_count, dtype=torch.bool)
        self.last_nonfinite_mask = torch.zeros(env_count, dtype=torch.bool)

    def _observations(self) -> Tensor:
        env_ids = torch.arange(self.env_count, dtype=torch.float32).unsqueeze(1)
        tick_col = torch.full((self.env_count, 1), float(self.tick))
        return torch.cat((env_ids, tick_col), dim=1)

    def reset(self) -> tuple[Tensor, Tensor]:
        self.tick = 0
        self.executed_actions.clear()
        self.last_self_contact_mask.zero_()
        self.last_nonfinite_mask.zero_()
        obs = self._observations()
        return obs, obs.clone()

    def step(self, actions: Tensor, action_std: Tensor) -> EnvironmentStep:
        del action_std
        self.executed_actions.append(actions.detach().clone())
        self.tick += 1
        dones = torch.zeros(self.env_count, dtype=torch.bool)
        time_outs = torch.zeros(self.env_count, dtype=torch.bool)
        terms = torch.zeros(self.env_count, 2)
        self.last_self_contact_mask = torch.zeros(self.env_count, dtype=torch.bool)
        self.last_nonfinite_mask = torch.zeros(self.env_count, dtype=torch.bool)

        # Env 1 falls on tick 3 (non-timeout termination).
        if self.tick == 3:
            dones[1] = True
            terms[1, 1] = 1.0
        # Env 2 has a non-terminal self-contact on tick 2.
        if self.tick == 2:
            self.last_self_contact_mask[2] = True
        # Env 3 experiences a non-finite state on tick 4.
        if self.tick == 4:
            self.last_nonfinite_mask[3] = True
        # Timeout every episode_ticks ticks for any env that did not terminate.
        if self.tick % self.episode_ticks == 0:
            is_timeout = ~dones
            dones = dones | is_timeout
            time_outs = is_timeout

        obs = self._observations()
        return EnvironmentStep(obs, obs.clone(), terms, dones, time_outs)


class _ConstantActionTeacher(nn.Module):
    """Teacher that always commands +1.0 (pre-squash mean +3.0 -> tanh(3) ~ +0.995)."""

    def __init__(self, action_dim: int = 1, value: float = 1.0) -> None:
        super().__init__()
        self.action_dim = action_dim
        self.value = value

    def dagger_actions(self, observations: Tensor) -> Tensor:
        return torch.full((observations.shape[0], self.action_dim), self.value)

    def dagger_means(self, observations: Tensor) -> Tensor:
        return torch.full((observations.shape[0], self.action_dim), self.value)


def _two_joint_student() -> SquashedGaussianActor:
    return SquashedGaussianActor(
        2,
        ActionLayout(action_bounds=(10.0, 9.0), is_wheel=(False, True)),
        ActorConfig(initial_action_std=0.3, action_std_floor=0.02, hidden_sizes=(32, 32)),
    )


def test_action_mse_and_huber_kill_atanh_saturation_explosion():
    torch.manual_seed(0)
    bounds = torch.tensor([10.0, 9.0])
    external = _ActionTargetExternalTeacher(bounds)
    probe = torch.tensor([[0.2, 0.0], [-0.4, 0.0]])

    # Confirm the legacy pre-squash atanh explosion at wheel saturation.
    legacy_means = external.dagger_means(probe)
    assert float(legacy_means[0, 1]) > 7.0  # atanh(1 - 1e-6) = 7.254
    bounded_actions = external.dagger_actions(probe)
    assert torch.allclose(bounded_actions[:, 1], torch.full((2,), 9.0))

    # Action-space MSE and Huber store bounded actions directly (no atanh) and converge cleanly.
    for loss_space in ("action_mse", "action_huber"):
        torch.manual_seed(1)
        student = _two_joint_student()
        config = DaggerConfig(
            round_count=1,
            ticks_per_round=16,
            epochs_per_round=25,
            minibatch_size=64,
            learning_rate=5e-3,
            beta=BetaSchedule(start_beta=1.0, decay_per_round=0.0, floor_beta=1.0),
            loss_space=loss_space,
            huber_delta=0.5,
        )
        trainer = DaggerTrainer(
            PointMassEnvironment(16, 16, seed=0),
            DaggerParts(_SaturatedTwoJointTeacher(), (0, 1), student),
            config,
            seed=0,
        )
        records = trainer.train()
        _, labels = trainer.dataset.tensors()
        assert torch.all(labels.abs() <= bounds + 1e-6)
        assert float(labels[:, 1].max()) <= 9.0 + 1e-6
        assert records[0].fit_loss < 0.2, (loss_space, records[0])

    # Compare wheel-vs-leg gradient balance: Huber bounds outlier wheel gradient.
    student_pre = _two_joint_student()
    student_hub = _two_joint_student()
    student_hub.load_state_dict(student_pre.state_dict())
    zero_obs = torch.zeros(8, 2)

    pre_target = external.dagger_means(zero_obs)
    pre_loss = (student_pre(zero_obs).mean - pre_target).square().mean()
    pre_loss.backward()
    pre_grad_wheel = float(student_pre.mean_head.bias.grad[1].abs())

    hub_target = external.dagger_actions(zero_obs)
    hub_pred = student_hub(zero_obs).deterministic_actions()
    hub_loss = torch.nn.functional.huber_loss(hub_pred, hub_target, delta=0.5)
    hub_loss.backward()
    hub_grad_wheel = float(student_hub.mean_head.bias.grad[1].abs())
    assert hub_grad_wheel < pre_grad_wheel


def test_joint_weights_and_sample_weights_scale_loss_and_fifo():
    # Dataset FIFO keeps weights aligned with observations and labels.
    dataset = AggregatedDataset(max_sample_count=3)
    dataset.add_round(torch.zeros(2, 2), torch.ones(2, 1), torch.tensor([1.0, 2.0]))
    dataset.add_round(torch.ones(2, 2), torch.full((2, 1), 2.0), torch.tensor([3.0, 4.0]))
    obs, labels, weights = dataset.weighted_tensors()
    assert obs.shape == (3, 2) and labels.shape == (3, 1)
    assert weights.tolist() == [2.0, 3.0, 4.0]

    # Joint weights (e.g. 1.5x hip) and per-sample weights in DaggerTrainer._minibatch_loss.
    student = _two_joint_student()
    with torch.no_grad():
        student.mean_head.weight.zero_()
        student.mean_head.bias.zero_()
    config = DaggerConfig(
        round_count=1,
        ticks_per_round=4,
        epochs_per_round=1,
        minibatch_size=4,
        learning_rate=1e-3,
        beta=BetaSchedule(start_beta=1.0, decay_per_round=0.0, floor_beta=1.0),
        loss_space="action_mse",
        joint_weights=(1.5, 1.0),
    )
    trainer = DaggerTrainer(
        PointMassEnvironment(2, 4, seed=0),
        DaggerParts(_SaturatedTwoJointTeacher(), (0, 1), student),
        config,
        seed=0,
    )
    batch_obs = torch.zeros(2, 2)
    batch_targets = torch.tensor([[1.0, 1.0], [2.0, 2.0]])
    batch_weights = torch.tensor([1.0, 3.0])
    # Student predicts [0, 0] -> sq errors are [1, 1] and [4, 4].
    # Joint-weighted per-sample means: (1.5*1 + 1.0*1)/2 = 1.25 and (1.5*4 + 1.0*4)/2 = 5.0.
    # Sample-weighted mean: (1*1.25 + 3*5.0) / 4 = 16.25 / 4 = 4.0625.
    loss = trainer._minibatch_loss(batch_obs, batch_targets, batch_weights, has_weights=True)
    assert abs(float(loss) - 4.0625) < 1e-6


def test_wheel_velocity_ratio_shim_exact_torque_parity_and_clip():
    kd_teacher = 0.9
    kd_official = 0.5
    wheel_mask = torch.tensor([slot in WHEEL_JOINTS for slot in range(16)], dtype=torch.bool)
    teacher_kd = torch.where(wheel_mask, kd_teacher, 1.0)

    # Unclipped case: exact torque parity at constant velocity to < 1e-6.
    joint_speed = torch.linspace(-10.0, 20.0, 16).unsqueeze(0).repeat(3, 1)
    teacher_targets = joint_speed + torch.linspace(-5.0, 6.0, 16).unsqueeze(0).repeat(3, 1)
    official_targets = rescale_wheel_velocity_targets(
        teacher_targets,
        joint_speed,
        teacher_wheel_kd_nm_s_rad=teacher_kd,
        official_wheel_kd_nm_s_rad=kd_official,
        wheel_mask=wheel_mask,
        wheel_clip_rad_s=45.0,
    )
    # Leg targets are untouched.
    torch.testing.assert_close(
        official_targets[:, ~wheel_mask], teacher_targets[:, ~wheel_mask], rtol=0.0, atol=0.0
    )
    # Wheel torques match exactly at constant velocity: kd_off*(w*_off - dq) == kd_t*(w*_t - dq).
    tau_teacher = kd_teacher * (teacher_targets[:, wheel_mask] - joint_speed[:, wheel_mask])
    tau_official = kd_official * (official_targets[:, wheel_mask] - joint_speed[:, wheel_mask])
    max_error = float((tau_official - tau_teacher).abs().max())
    assert max_error < 1e-6, f"torque parity error {max_error}"

    # Clipped case: rescaled wheel target exceeding clip is clamped to +-wheel_clip_rad_s.
    high_targets = torch.full((1, 16), 40.0)
    slow_speed = torch.zeros((1, 16))
    # 0 + (0.9 / 0.5) * 40 = 72.0 -> clipped to 34.0.
    clipped = rescale_wheel_velocity_targets(
        high_targets,
        slow_speed,
        teacher_wheel_kd_nm_s_rad=kd_teacher,
        official_wheel_kd_nm_s_rad=kd_official,
        wheel_mask=wheel_mask,
        wheel_clip_rad_s=34.0,
    )
    assert torch.allclose(clipped[:, wheel_mask], torch.full((1, 4), 34.0))
    assert torch.allclose(clipped[:, ~wheel_mask], high_targets[:, ~wheel_mask])


def test_episode_filter_buffer_and_dagger_drop_unsafe_episodes():
    # Direct EpisodeFilterBuffer check across clean, fall, non-terminal SC, and flush cases.
    buf = EpisodeFilterBuffer(robot_count=3)
    for tick in range(4):
        obs = torch.full((3, 2), float(tick))
        labels = torch.ones(3, 1)
        weights = torch.ones(3)
        is_unsafe = torch.tensor([False, tick == 2, tick == 1])
        is_done = torch.tensor([tick == 3, tick == 2, tick == 3])
        buf.record_tick(obs, labels, weights, is_unsafe=is_unsafe, is_done=is_done)
    committed_obs, _, _ = buf.flush()
    # Robot 0: 4 clean ticks. Robot 1: ep1 (ticks 0..2) dropped on fall, ep2 (tick 3) clean -> 1.
    # Robot 2: SC at tick 1 taints ticks 0..3 -> 0. Total = 5.
    assert committed_obs.shape[0] == 5
    assert buf.dropped_episode_count == 2
    assert buf.dropped_unsafe_sample_count == 7  # 3 from robot 1 ep1 + 4 from robot 2 ep1

    # End-to-end DaggerTrainer with filter_unsafe_episodes=True.
    env = _ScriptedSafetyEnvironment(env_count=4, episode_ticks=6)
    student = SquashedGaussianActor(
        2,
        ActionLayout(action_bounds=(1.0,), is_wheel=(False,)),
        ActorConfig(initial_action_std=0.2, action_std_floor=0.02, hidden_sizes=(16, 16)),
    )
    config = DaggerConfig(
        round_count=1,
        ticks_per_round=6,
        epochs_per_round=1,
        minibatch_size=16,
        learning_rate=1e-3,
        beta=BetaSchedule(start_beta=1.0, decay_per_round=0.0, floor_beta=1.0),
        loss_space="action_mse",
        filter_unsafe_episodes=True,
    )
    trainer = DaggerTrainer(
        env, DaggerParts(_ConstantActionTeacher(1, 0.5), (), student), config, seed=0
    )
    (record,) = trainer.train()
    obs, _ = trainer.dataset.tensors()
    # Env 0: all 6 ticks clean. Env 1: ticks 0..2 dropped on fall at tick 3, ticks 3..5 clean (3).
    # Env 2: SC on tick 2 -> all 6 ticks dropped. Env 3: NaN on tick 4 -> all 6 ticks dropped.
    assert record.added_sample_count == 9
    assert record.dropped_episode_count == 3
    assert record.dropped_unsafe_sample_count == 15
    # Verify NO samples from env 2 or env 3 (and no pre-fall ticks 0..2 from env 1) survived.
    env_ids = obs[:, 0].tolist()
    assert 2.0 not in env_ids and 3.0 not in env_ids
    env1_ticks = [float(row[1]) for row in obs if float(row[0]) == 1.0]
    assert env1_ticks == [3.0, 4.0, 5.0]


def test_burst_and_episode_mixing_modes_and_start_beta_one():
    # start_beta=1.0 executes 100% teacher in round 0, decays cleanly in round 1.
    schedule = BetaSchedule(start_beta=1.0, decay_per_round=0.65, floor_beta=0.35)
    assert schedule.beta_at(0) == 1.0 and abs(schedule.beta_at(1) - 0.35) < 1e-12

    def _run_mode(mixing_mode: str, beta: float, burst_ticks: int = 4) -> Tensor:
        env = _ScriptedSafetyEnvironment(env_count=12, episode_ticks=8)
        # Disable fall on env 1 by using clean episode lengths via PointMassEnvironment.
        pm_env = PointMassEnvironment(16, 8, seed=3)
        recorded: list[Tensor] = []
        orig_step = pm_env.step

        def _recording_step(actions: Tensor, action_std: Tensor) -> EnvironmentStep:
            recorded.append(actions.detach().clone())
            return orig_step(actions, action_std)

        pm_env.step = _recording_step  # type: ignore[method-assign]
        student = SquashedGaussianActor(
            2,
            ActionLayout(action_bounds=(1.0,), is_wheel=(False,)),
            ActorConfig(initial_action_std=0.2, action_std_floor=0.02, hidden_sizes=(16, 16)),
        )
        with torch.no_grad():
            student.mean_head.weight.zero_()
            student.mean_head.bias.fill_(-5.0)  # deterministic action ~ -1.0
        config = DaggerConfig(
            round_count=1,
            ticks_per_round=16,
            epochs_per_round=1,
            minibatch_size=64,
            learning_rate=1e-3,
            beta=BetaSchedule(start_beta=beta, decay_per_round=0.0, floor_beta=beta),
            loss_space="action_mse",
            mixing_mode=mixing_mode,  # type: ignore[arg-type]
            burst_ticks=burst_ticks,
        )
        trainer = DaggerTrainer(
            pm_env, DaggerParts(_ConstantActionTeacher(1, 1.0), (), student), config, seed=7
        )
        trainer.collect_round(beta)
        del env
        return torch.stack(recorded, dim=0).squeeze(-1)  # (ticks=16, envs=16)

    # Pure teacher (beta=1.0): every action is +1.0.
    pure = _run_mode("episode", 1.0)
    assert torch.all(pure > 0.99)

    # Episode mixing (episode_ticks=8): constant within [0..7] and within [8..15] per robot.
    ep_actions = _run_mode("episode", 0.5)
    is_teacher = ep_actions > 0.0
    for ep_start in (0, 8):
        segment = is_teacher[ep_start : ep_start + 8]
        assert torch.equal(segment, segment[:1].expand_as(segment))

    # Burst mixing (burst_ticks=4, episode_ticks=8): constant within each 4-tick burst.
    burst_actions = _run_mode("burst", 0.5, burst_ticks=4)
    burst_teacher = burst_actions > 0.0
    for burst_start in (0, 4, 8, 12):
        segment = burst_teacher[burst_start : burst_start + 4]
        assert torch.equal(segment, segment[:1].expand_as(segment))


def test_mirror_augmentation_and_symmetry_loss():
    torch.manual_seed(42)
    obs_mirror = build_table(frame_entries())
    act_mirror = build_table(action_entries())

    class _Dummy60Env:
        actor_observation_size = FRAME_SIZE
        critic_observation_size = FRAME_SIZE
        term_names = ("R1",)
        reward_term_count = 1

        def reset(self) -> tuple[Tensor, Tensor]:
            obs = torch.zeros(4, FRAME_SIZE)
            return obs, obs.clone()

        def step(self, actions: Tensor, action_std: Tensor) -> EnvironmentStep:
            del actions, action_std
            obs = torch.zeros(4, FRAME_SIZE)
            return EnvironmentStep(
                obs,
                obs.clone(),
                torch.zeros(4, 1),
                torch.zeros(4, dtype=torch.bool),
                torch.zeros(4, dtype=torch.bool),
            )

    student = SquashedGaussianActor(
        FRAME_SIZE,
        ActionLayout(
            action_bounds=(1.0,) * 16, is_wheel=tuple(i in WHEEL_JOINTS for i in range(16))
        ),
        ActorConfig(initial_action_std=0.2, action_std_floor=0.02, hidden_sizes=(64, 64)),
    )
    config = DaggerConfig(
        round_count=1,
        ticks_per_round=2,
        epochs_per_round=40,
        minibatch_size=32,
        learning_rate=5e-3,
        beta=BetaSchedule(start_beta=1.0, decay_per_round=0.0, floor_beta=1.0),
        loss_space="action_mse",
        use_mirror_augmentation=True,
        symmetry_loss_weight=0.2,
    )
    trainer = DaggerTrainer(
        _Dummy60Env(),
        DaggerParts(_ConstantActionTeacher(16, 0.0), (), student),
        config,
        seed=0,
    )
    # Build asymmetric (positive-vy only) dataset with a known equivariant target map.
    rng = torch.Generator().manual_seed(11)
    train_obs = 0.2 * torch.randn(64, FRAME_SIZE, generator=rng)
    train_obs[:, 1] = train_obs[:, 1].abs() + 0.3  # strictly positive vy
    # Equivariant target: FL_hip = +0.5 * vy, FR_hip = +0.5 * vy (note hip flips sign and swaps!).
    train_targets = torch.zeros(64, 16)
    train_targets[:, 0] = 0.5 * train_obs[:, 1]  # FL_hip
    train_targets[:, 4] = 0.5 * train_obs[:, 1]  # FR_hip
    trainer.dataset.add_round(train_obs, train_targets)

    # Measure symmetry defect before vs after fit.
    with torch.no_grad():
        pred_before = student(train_obs).deterministic_actions()
        pred_m_before = act_mirror.apply(
            student(obs_mirror.apply(train_obs)).deterministic_actions()
        )
        sym_err_before = float((pred_before - pred_m_before).square().mean())

    trainer.fit()

    with torch.no_grad():
        pred_after = student(train_obs).deterministic_actions()
        mirrored_obs = obs_mirror.apply(train_obs)
        pred_on_mirrored = student(mirrored_obs).deterministic_actions()
        expected_mirrored = act_mirror.apply(train_targets)
        sym_err_after = float((pred_after - act_mirror.apply(pred_on_mirrored)).square().mean())
        mirror_fit_err = float((pred_on_mirrored - expected_mirrored).square().mean())
    assert sym_err_after < 0.05 * sym_err_before and sym_err_after < 1e-3, (
        sym_err_before,
        sym_err_after,
    )
    assert mirror_fit_err < 5e-3, mirror_fit_err


def run(out: Path | None = None) -> list[tuple[str, str, str]]:
    """Run all test_ functions in this module and return (name, status, note) tuples."""
    del out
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
    out_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else None
    outcomes = run(out_dir)
    for test_name, status, note in outcomes:
        print(f"[{status}] {test_name}" + (f"\n{note}" if note else ""))
    if any(status != "pass" for _, status, _ in outcomes):
        raise SystemExit(1)
