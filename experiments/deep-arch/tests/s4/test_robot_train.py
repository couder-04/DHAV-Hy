"""Robot CLI, collector parity and constraint methods with CPU stand-ins."""

import json
import sys
import traceback
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import torch

from deep.data.collection.sensor_wrapper import Delays
from deep.s0.parameters import WORLD_PARAMETERS_BY_NAME
from deep.s0.sampler import World
from deep.s1.physics_channels import PhysicsCalibration, frame_channels
from deep.s2.belief_vector import TWO_PART_HEAD_NAMES
from deep.s3.limiter.limiter import S3Limiter
from deep.s4 import robot_train
from deep.s4.constraints.methods import (
    CatConstraint,
    IpoConstraint,
    P3oConstraint,
    PidConfig,
    PidLagrangian,
)
from deep.s4.distill.config import BetaSchedule, DaggerConfig, DaggerGateConfig
from deep.s4.distill.gate_checkpoint import _checkpoint_rank
from deep.s4.distill.gate_metrics import GateTick, RolloutMetrics, failed_metrics
from deep.s4.distill.regime import REGIME_NAMES, RegimeRouterConfig
from deep.s4.env.sensor_batch import SensorBatch, belief_channels
from deep.s4.observations.privileged import privileged_state_size
from deep.s4.robot_config import DistillationConfig, load_robot_config
from deep.s4.terms import TERM_NAMES
from deep.s4.train import main
from deep.s4.worlds.planner import WORLD_COLUMNS, WORLD_INDEX, world_column
from deep.s4.worlds.sampler import S4WorldSampler
from tests.s3.limiter_fixtures import make_config
from tests.s4.test_robot_environment import ENV_COUNT, FakeBackend


def test_constraint_arithmetic():
    budgets = torch.tensor([1.0, 2.0])
    pid = PidLagrangian(budgets, PidConfig(kp=1, ki=0.5, kd=0.25, smoothing=0, max_multiplier=2))
    pid.update(torch.tensor([2.0, 1.0]))
    torch.testing.assert_close(pid.cost_weights(), torch.tensor([2.0, 0.0]))
    pid.update(torch.tensor([0.0, 3.0]))
    torch.testing.assert_close(pid.cost_weights(), torch.tensor([0.0, 2.0]))

    ratio = torch.tensor([1.25, 0.75], requires_grad=True)
    advantages = torch.tensor([[2.0, 0.0], [0.0, 2.0]])
    ipo = IpoConstraint(budgets, barrier_scale=0.5, minimum_slack=0.2)
    p3o = P3oConstraint(budgets, penalty_scale=2)
    for method in (ipo, p3o):
        method.update(torch.tensor([0.65, 2.5]))
    torch.testing.assert_close(
        ipo.extra_policy_loss(ratio, advantages),
        -torch.tensor(0.2).log() + (0.2 - 0.1 + 0.2 + 0.25) / 0.4,
    )
    loss = p3o.extra_policy_loss(ratio, advantages)
    torch.testing.assert_close(loss, torch.tensor(0.5))
    loss.backward()
    torch.testing.assert_close(ratio.grad, torch.tensor([0.0, 2.0]))

    cat = CatConstraint(
        budgets, scales=torch.tensor([2.0, 1.0]), max_probabilities=torch.tensor([0.4, 0.8])
    )
    torch.testing.assert_close(
        cat.termination_probabilities(torch.tensor([[2.0, 2.1], [0.0, 4.0], [0.0, 1.0]])),
        torch.tensor([0.2, 0.8, 0.0]),
    )


def test_deterministic_sensor_timing_matches_collector():
    world = {name: parameter.nominal_value for name, parameter in WORLD_PARAMETERS_BY_NAME.items()}
    world.update(
        obs_delay_ms=40.0,
        cmd_delay_ms=30.0,
        jitter_ms=0.0,
        drop_p=0.0,
        errors_on=0.0,
        smoothing=0.0,
        wheel_gain=0.7,
    )
    worlds = torch.tensor([[world.get(name, 1.0) for name in WORLD_COLUMNS]])
    sensor = SensorBatch(1, 0.02, "cpu", 1, always_delay=True)
    sensor.reset(torch.ones(1, dtype=torch.bool), worlds)
    collector = Delays(world, np.random.default_rng(1), 0.02)
    for tick in range(8):
        frame = torch.full((1, 60), float(tick))
        sent = torch.full((1, 16), float(tick))
        delivered = collector.frame(frame[0].numpy()).copy()
        delivered[:3] = tick
        delivered[41:57] = tick
        np.testing.assert_allclose(sensor.frame(frame, sent)[0].numpy(), delivered)
        np.testing.assert_allclose(
            sensor.action(sent)[0].numpy(), collector.action(sent[0].numpy())
        )
    frame = torch.linspace(-0.8, 0.8, 180).reshape(3, 60)
    for commands in (False, True):
        expected = frame_channels(frame.numpy(), include_commands=commands, include_physics=True)
        actual = belief_channels(
            frame, include_commands=commands, include_physics=True, calibration=PhysicsCalibration()
        )
        np.testing.assert_allclose(actual.numpy(), expected, rtol=1e-5, atol=1e-6)


class FixedBackend(FakeBackend):
    """Stand-in for the fixed-shape scene, including world and command interfaces."""

    robot_mass_kg = 15.0

    def __init__(self, *args):
        super().__init__()
        self.reading = self.observe().reading

    def set_episode_lengths(self, lengths_s):
        assert lengths_s.shape == (ENV_COUNT,)

    def apply_worlds(self, env_mask, world_values):
        assert world_values.shape == (ENV_COUNT, len(WORLD_COLUMNS))
        assert env_mask.shape == (ENV_COUNT,)

    def set_commands(self, command, pose):
        assert command.shape == pose.shape == (ENV_COUNT, 3)


def _test_config(directory: Path) -> Path:
    template = Path(robot_train.__file__).with_name("configs") / "b0.example.json"
    config = json.loads(template.read_text())
    config.update(
        seed=2,
        device="cpu",
        updates=2,
        checkpoint_every=1,
        output_dir="out",
        world_pool_size=16,
        mirror=True,
        wheel_terrain_height=False,
    )
    config["robot"].update(
        robot_xml_path="unused.xml", default_joint_positions_rad=[0] * 16, leg_action_bound=4.0
    )
    config["backend"].update(
        joint_reset_noise_rad=0,
        always_delay=False,
        belief_include_commands=True,
        belief_include_physics=False,
    )
    config["environment"]["region_top_m_s"] = 10.0
    config["world"].update(grip_split_share=0.2, grip_split_ratio_range=[0.5, 2.0])
    config["commands"].update(
        top_speed_m_s=10.0,
        band_weights=[1 / 6] * 6,
        kind_shares={"forward": 1.0, "reverse": 0.0, "standstill": 0.0},
        sideways_share=0.0,
        turn_share=0.0,
        pose_share=0.0,
        pose_margin_fraction=0.0,
        resample_interval_s=[1.0, 2.0],
        ramp_share=0.0,
        ramp_rate_m_s2=1.0,
        is_capped_by_world=True,
    )
    config["stages"].update(limiter_path="unused.pt", spike_values=[0] * len(TWO_PART_HEAD_NAMES))
    config["rewards"] = dict.fromkeys(config["rewards"], 1.0)
    config["costs"] = dict.fromkeys(config["costs"], 0.1)
    config["actor"].update(initial_action_std=1.0, action_std_floor=0.01, hidden_sizes=[8])
    config["critic"].update(popart_statistics_step=0.01, popart_std_floor=0.001, hidden_sizes=[8])
    constraint = config["constraint"]
    constraint["budgets"] = dict.fromkeys(constraint["budgets"], 1.0)
    constraint["parameters"]["weights"] = dict.fromkeys(constraint["budgets"], 1.0)
    ppo = config["ppo"]
    ppo.update(
        env_count=ENV_COUNT,
        steps_per_update=2,
        epoch_count=1,
        minibatch_count=1,
        head_discounts={},
        value_loss_weight=0.5,
        value_clip=0.2,
        max_grad_norm=1.0,
    )
    ppo["reward_weights"] = dict.fromkeys(ppo["reward_weights"], 1.0)
    ppo["entropy"].update(end_fraction=1.0, shape="linear")
    ppo["spread_caps"].update(
        leg_start_cap=1.0,
        wheel_start_cap=1.0,
        end_cap=0.2,
        end_fraction=1.0,
        shape="linear",
    )
    path = directory / "robot.json"
    path.write_text(json.dumps(config))
    return path


def test_robot_train_cli_checkpoint_resume():
    with TemporaryDirectory() as scratch:
        root = Path(scratch)
        path = _test_config(root)
        limiter = S3Limiter(make_config(), ENV_COUNT)
        argv = ["deep.s4.train", "--config", str(path), "--zero-belief", "--steps", "1"]
        with (
            patch.object(robot_train, "MjlabBackend", FixedBackend),
            patch.object(robot_train, "load_limiter", return_value=limiter),
            patch.object(sys, "argv", argv),
        ):
            assert main() == 0
            legacy = torch.load(root / "out/latest.pt", weights_only=True)
            assert "anchor" not in legacy
            values = json.loads(path.read_text())
            values["arms"] = {"anchor": {"distance": "mean_l2"}}
            path.write_text(json.dumps(values))
            argv.extend(("--resume", str(root / "out/latest.pt")))
            assert main() == 0
        rows = [json.loads(line) for line in (root / "out/metrics.jsonl").read_text().splitlines()]
        assert [row["update"] for row in rows] == [1, 2]
        assert "anchor_weight" not in rows[0] and "extra/anchor" not in rows[0]["losses"]
        assert rows[1]["anchor_weight"] == 1
        assert rows[1]["losses"]["extra/anchor"] == 0
        anchored = torch.load(root / "out/update-000002.pt", weights_only=True)["anchor"]
        assert anchored["start_update"] == 1
        for name, value in legacy["actor"].items():
            if name not in {"action_std_caps", "log_action_std"}:
                torch.testing.assert_close(anchored["actor"][name], value, rtol=0, atol=0)
        assert all(len(row["term_means"]) == 27 for row in rows)
        assert all(row["updates_per_s"] > 0 and row["robot_steps_per_s"] > 0 for row in rows)
        assert all(len(row["speed_tracking_mae_m_s"]) == 6 for row in rows)


def test_robot_train_resets_action_std_on_resume_at_floor():
    with TemporaryDirectory() as scratch:
        root = Path(scratch)
        path = _test_config(root)
        limiter = S3Limiter(make_config(), ENV_COUNT)
        argv = ["deep.s4.train", "--config", str(path), "--zero-belief", "--steps", "1"]
        with (
            patch.object(robot_train, "MjlabBackend", FixedBackend),
            patch.object(robot_train, "load_limiter", return_value=limiter),
            patch.object(sys, "argv", argv),
        ):
            assert main() == 0
            values = json.loads(path.read_text())
            values["ppo"].update(reset_action_std=0.001, critic_warmup_updates=1)
            path.write_text(json.dumps(values))
            argv.extend(("--resume", str(root / "out/latest.pt")))
            assert main() == 0
        rows = [json.loads(line) for line in (root / "out/metrics.jsonl").read_text().splitlines()]
        assert abs(rows[1]["mean_action_std"] - values["actor"]["action_std_floor"]) < 1e-8
        assert rows[0]["mean_action_std"] > 0.1
        assert rows[1]["losses"]["policy_loss"] == 0.0
        assert rows[1]["constraint_multipliers"] == values["constraint"]["parameters"]["weights"]
        saved = torch.load(root / "out/latest.pt", weights_only=True)
        std = saved["actor"]["log_action_std"].exp()
        torch.testing.assert_close(std, torch.full_like(std, values["actor"]["action_std_floor"]))


def test_diagnosis_config_accepts_explicit_nulls():
    with TemporaryDirectory() as scratch:
        path = _test_config(Path(scratch))
        values = json.loads(path.read_text())
        values["robot"].update(contact_sensor_max_matches=None, is_self_contact_terminal=False)
        values["ppo"]["reset_action_std"] = None
        path.write_text(json.dumps(values))
        config = load_robot_config(path)
        assert config.robot.contact_sensor_max_matches is None
        assert not config.robot.is_self_contact_terminal and config.ppo.reset_action_std is None


class FastBackend(FixedBackend):
    """Report a measured forward speed above both test speed limits."""

    def step(self, actions):
        report = super().step(actions)
        report.reading.base_linear_velocity_world_m_s[:, 0] = 11.0
        return report


def test_world_top_speed_reaches_commands_reward_and_critic():
    nominal = {
        name: parameter.nominal_value for name, parameter in WORLD_PARAMETERS_BY_NAME.items()
    }
    nominal.update(seed=1, voltage=1.0, kt=1.0, grip_split_ratio=1.0)
    worlds = [
        World.from_parameters(nominal),
        World.from_parameters(nominal | {"voltage": 0.7, "kt": 1.1}),
    ]
    with TemporaryDirectory() as scratch:
        path = _test_config(Path(scratch))
        assert load_robot_config(path).world.world_top_speed_m_s is None
        values = json.loads(path.read_text())
        values["environment"]["region_top_m_s"] = 11.0
        values["commands"].update(top_speed_m_s=11.0, band_weights=[0, 0, 0, 0, 0, 1])
        values["rewards"]["high_speed_onset_m_s"] = 5.5

        for override_m_s, nominal_limit_m_s in ((None, 8.0), (10.0, 10.0)):
            values["world"].update(world_top_speed_m_s=override_m_s, terrain_geometry=False)
            path.write_text(json.dumps(values))
            config = load_robot_config(path)
            with (
                patch.object(S4WorldSampler, "draw_with_rejections", return_value=(worlds, [])),
                patch.object(robot_train, "MjlabBackend", FastBackend),
                patch.object(
                    robot_train, "load_limiter", return_value=S3Limiter(make_config(), ENV_COUNT)
                ),
            ):
                constraint = robot_train.build_constraint(config.constraint, config.device)
                environment = robot_train._environment(config, constraint, zero_belief=True)
            actor, critic = environment.reset()
            plan = environment.plan
            assert plan is not None and environment.commands is not None
            is_nominal = world_column(plan.world_values, "voltage") == 1
            assert bool(is_nominal.any()) and bool((~is_nominal).any())
            expected_m_s = torch.where(is_nominal, nominal_limit_m_s, nominal_limit_m_s * 0.7 / 1.1)
            torch.testing.assert_close(plan.max_speed_m_s, expected_m_s, rtol=0, atol=0)

            world_start = actor.shape[1] + privileged_state_size()
            # Max speed is followed by total mass and episode time in the privileged state.
            torch.testing.assert_close(critic[:, world_start - 3], expected_m_s)
            torch.testing.assert_close(critic[:, world_start + WORLD_INDEX["v_max"]], expected_m_s)

            forward_m_s = environment.commands.velocity_commands[:, 0].clone()
            assert bool((forward_m_s <= expected_m_s).all())
            assert bool((forward_m_s > 8.0).any()) == (override_m_s is not None)
            # Pass through the stick command for this check of the S4 reward.
            environment.governed_command.copy_(environment.commands.velocity_commands)
            actions = torch.zeros(ENV_COUNT, 16)
            step = environment.step(actions, torch.full_like(actions, 0.2))
            bonus = step.term_values[:, TERM_NAMES.index("R3_high_speed")]
            torch.testing.assert_close(bonus, (forward_m_s - 5.5).clamp_min(0.0).square())
            assert bool((bonus > (8.0 - 5.5) ** 2).any()) == (override_m_s is not None)


def test_actor_start_config_reaches_robot_training_metrics():
    with TemporaryDirectory() as scratch:
        root = Path(scratch)
        path = _test_config(root)
        values = json.loads(path.read_text())
        values["ppo"].update(
            actor_learning_rate=None,
            critic_learning_rate=7e-4,
            actor_warmup={"hold_updates": 1, "ramp_updates": 1, "start_learning_rate": 1e-5},
            kl_adaptation="update",
            kl_early_stop=0.05,
        )
        path.write_text(json.dumps(values))
        limiter = S3Limiter(make_config(), ENV_COUNT)
        argv = ["deep.s4.train", "--config", str(path), "--zero-belief", "--steps", "2"]
        with (
            patch.object(robot_train, "MjlabBackend", FixedBackend),
            patch.object(robot_train, "load_limiter", return_value=limiter),
            patch.object(sys, "argv", argv),
        ):
            assert main() == 0
        rows = [json.loads(line) for line in (root / "out/metrics.jsonl").read_text().splitlines()]
        assert [row["actor_learning_rate"] for row in rows] == [0.0, 1e-5]
        assert all(
            row["critic_learning_rate"] == 7e-4 and row["minibatch_steps"] > 0 for row in rows
        )


def test_nonterminal_contact_is_logged_and_costed():
    class ContactBackend(FixedBackend):
        def step(self, actions):
            step = super().step(actions)
            step.reading.self_contact_counts[0] = 1
            return step

    with TemporaryDirectory() as scratch:
        root = Path(scratch)
        path = _test_config(root)
        values = json.loads(path.read_text())
        values["robot"]["is_self_contact_terminal"] = False
        values["costs"]["self_clearance_floor_m"] = 0.01
        path.write_text(json.dumps(values))
        limiter = S3Limiter(make_config(), ENV_COUNT)
        argv = ["deep.s4.train", "--config", str(path), "--zero-belief", "--steps", "1"]
        with (
            patch.object(robot_train, "MjlabBackend", ContactBackend),
            patch.object(robot_train, "load_limiter", return_value=limiter),
            patch.object(sys, "argv", argv),
        ):
            assert main() == 0
        row = json.loads((root / "out/metrics.jsonl").read_text())
        assert row["self_contact_rate"] == 1 / ENV_COUNT
        assert row["cost_rates"]["C2_leg_hit"] == 1 / ENV_COUNT
        assert row["mean_episode_length_ticks"] is None


def test_robot_train_resets_action_std_after_dagger():
    with TemporaryDirectory() as scratch:
        root = Path(scratch)
        path = _test_config(root)
        values = json.loads(path.read_text())
        values.update(updates=7, arms={"anchor": True})
        values["robot"]["contact_sensor_max_matches"] = 192
        values["ppo"].update(reset_action_std=0.35, critic_warmup_updates=1, epoch_count=2)
        values["distillation"] = {
            "teacher_columns": "critic",
            "teacher_updates": 1,
            "team_teachers": [],
            "teacher_selection": None,
            "dagger": {
                "round_count": 1,
                "ticks_per_round": 2,
                "epochs_per_round": 1,
                "minibatch_size": ENV_COUNT,
                "learning_rate": 0.001,
                "beta": {"start_beta": 1.0, "decay_per_round": 0.0, "floor_beta": 1.0},
            },
        }
        path.write_text(json.dumps(values))
        assert load_robot_config(path).robot.contact_sensor_max_matches == 192
        limiter = S3Limiter(make_config(), ENV_COUNT)
        argv = ["deep.s4.train", "--config", str(path), "--zero-belief", "--steps", "2"]
        with (
            patch.object(robot_train, "MjlabBackend", FixedBackend),
            patch.object(robot_train, "load_limiter", return_value=limiter),
            patch.object(sys, "argv", argv),
            patch.object(
                robot_train, "attach_robot_anchor", wraps=robot_train.attach_robot_anchor
            ) as attach_anchor,
        ):
            assert main() == 0
            actor = attach_anchor.call_args.args[1].extra_losses[0].anchor_policy
            assert not actor.training
            assert all(
                not parameter.requires_grad and parameter.grad is None
                for parameter in actor.parameters()
            )
            argv.extend(("--resume", str(root / "out/latest.pt")))
            assert main() == 0
        rows = [json.loads(line) for line in (root / "out/metrics.jsonl").read_text().splitlines()]
        assert [row["phase"] for row in rows] == ["teacher_ppo", "dagger"] + ["ppo"] * 4
        assert abs(rows[2]["mean_action_std"] - 0.35) < 1e-7
        np.testing.assert_allclose([row["anchor_weight"] for row in rows[2:]], [1, 2 / 3, 1 / 3, 0])
        assert rows[2]["losses"]["extra/anchor"] == 0
        assert rows[3]["losses"]["extra/anchor"] > 0
        assert rows[5]["losses"]["extra/anchor"] == 0
        first = torch.load(root / "out/update-000001.pt", weights_only=True)
        final = torch.load(root / "out/latest.pt", weights_only=True)
        assert final["anchor"]["start_update"] == 0
        # Update 1 only trains the critic, so the saved PPO actor is still the DAgger student.
        torch.testing.assert_close(first["actor"], first["anchor"]["actor"], rtol=0, atol=0)
        torch.testing.assert_close(
            first["anchor"]["actor"], final["anchor"]["actor"], rtol=0, atol=0
        )
        assert not torch.equal(
            final["actor"]["mean_head.weight"], first["actor"]["mean_head.weight"]
        )


def test_robot_train_gated_dagger_checkpoints_before_student_ppo():
    with TemporaryDirectory() as scratch:
        root = Path(scratch)
        path = _test_config(root)
        values = json.loads(path.read_text())
        values["distillation"] = {
            "teacher_columns": "critic",
            "teacher_updates": 1,
            "team_teachers": [],
            "teacher_selection": None,
            "dagger": {
                "round_count": 4,
                "ticks_per_round": 2,
                "epochs_per_round": 1,
                "minibatch_size": ENV_COUNT,
                "learning_rate": 0.001,
                "beta": {"start_beta": 0.5, "decay_per_round": 0.0, "floor_beta": 0.5},
            },
            "gate": {
                "min_round_count": 2,
                "evaluation_ticks": 4,
                "imitation_plateau_rounds": 1,
                "imitation_relative_tolerance": 0.99,
            },
        }
        path.write_text(json.dumps(values))
        limiter = S3Limiter(make_config(), ENV_COUNT)
        argv = ["deep.s4.train", "--config", str(path), "--zero-belief", "--steps", "2"]
        with (
            patch.object(robot_train, "MjlabBackend", FixedBackend),
            patch.object(robot_train, "load_limiter", return_value=limiter),
            patch.object(sys, "argv", argv),
        ):
            assert main() == 0
        out = root / "out"
        rows = [json.loads(line) for line in (out / "metrics.jsonl").read_text().splitlines()]
        assert [row["phase"] for row in rows] == [
            "teacher_ppo",
            "dagger_gate_config",
            "dagger",
            "dagger_gate",
            "dagger",
            "dagger_gate",
            "dagger_gate_end",
        ]
        first, second = rows[3], rows[5]
        assert not first["passed"] and second["passed"]
        assert first["slices"]["overall"]["teacher"] == second["slices"]["overall"]["teacher"]
        assert set(first["slices"]) == set(second["slices"])
        assert first["imitation_ticks"] == 4 * ENV_COUNT
        assert rows[-1]["state"] == "passed" and rows[-1]["battery_pending"]
        assert sorted(p.name for p in (out / "dagger_rounds").glob("*.pt")) == [
            "round-001.pt",
            "round-002.pt",
        ]
        assert (out / "latest.pt").read_bytes() == (
            out / rows[-1]["selected_checkpoint"]
        ).read_bytes()
        assert torch.load(out / "latest.pt", weights_only=True)["next_update"] == 0


def test_dagger_gate_scores_first_episode_and_zero_reference_events():
    rows = torch.tensor([True, True])
    metrics = RolloutMetrics(torch.zeros(2))
    metrics.add_tick(
        GateTick(
            falls=torch.tensor([True, False]),
            self_contacts=~rows,
            leg_hits=~rows,
            tracking_error_m_s=torch.tensor([0.0, 2.0]),
            invalid=~rows,
            done=torch.tensor([True, False]),
            imitation_error=torch.tensor([0.0, float("nan")]),
        )
    )
    metrics.add_tick(
        GateTick(
            falls=rows,
            self_contacts=~rows,
            leg_hits=~rows,
            tracking_error_m_s=torch.tensor([1000.0, 1.0]),
            invalid=~rows,
            done=rows,
            imitation_error=torch.tensor([1000.0, 1.0]),
        )
    )
    assert int(metrics.imitation_ticks.sum()) == 2
    student = metrics.slice(rows)
    assert student.ticks == 3 and student.falls == 2
    assert student.tracking_mae_m_s == 1.0 and student.episode_length_ticks == 1.5
    teacher = replace(student, falls=0)
    assert failed_metrics(student, teacher, DaggerGateConfig()) == ["falls"]
    # Absolute caps (user 4 Dec): a student that falls fails even when the teacher falls more.
    worse_teacher = replace(student, falls=5)
    strict = DaggerGateConfig(max_student_falls=0, max_student_self_contacts=0)
    assert failed_metrics(student, worse_teacher, strict) == ["falls_absolute"]
    clean = replace(student, falls=0, self_contacts=0)
    assert failed_metrics(clean, worse_teacher, strict) == []
    assert failed_metrics(student, worse_teacher, DaggerGateConfig()) == []  # caps off by default


def test_regime_teacher_selection_needs_a_complete_mapping():
    dagger = DaggerConfig(
        round_count=1,
        ticks_per_round=2,
        epochs_per_round=1,
        minibatch_size=4,
        learning_rate=0.001,
        beta=BetaSchedule(start_beta=1.0, decay_per_round=0.0, floor_beta=1.0),
    )
    teachers = tuple({"name": name} for name in ("deepak", "lateral", "stair", "mid", "sprint"))
    mapping = dict(zip(REGIME_NAMES, ("deepak", "lateral", "stair", "mid", "sprint"), strict=True))

    def build(**changes):
        settings = dict(
            dagger=dagger,
            teacher_columns=None,
            teacher_updates=None,
            team_teachers=teachers,
            teacher_selection="regime",
            regime_router=RegimeRouterConfig(),
            regime_to_teacher=mapping,
        )
        return DistillationConfig(**(settings | changes))

    assert build().regime_to_teacher["sprint"] == "sprint"
    for bad in (
        {
            "regime_to_teacher": {k: v for k, v in mapping.items() if k != "stair"}
        },  # regime left out
        {"regime_to_teacher": mapping | {"sprint": "nobody"}},  # teacher not listed
        {"regime_router": None},
    ):
        try:
            build(**bad)
        except ValueError:
            continue
        raise AssertionError(f"accepted {bad}")


def test_gate_rank_prefers_fewer_hard_failures_over_zero_invalid_episodes():
    def report(falls, self_contacts, invalid, ticks, failed_slices):
        student = {
            "falls": falls,
            "self_contacts": self_contacts,
            "leg_hits": 0,
            "invalid_episodes": invalid,
            "ticks": ticks,
            "tracking_mae_m_s": 1.0,
            "mean_episode_length_ticks": ticks / 4096,
        }
        teacher = dict(student, invalid_episodes=0)
        slices = {"overall": {"student": student, "teacher": teacher, "failed_metrics": ["x"]}}
        slices |= {f"s{i}": {"failed_metrics": ["x"]} for i in range(failed_slices - 1)}
        return {"slices": slices}

    # Multi-teacher round 1 vs round 11 (4 Dec 2026): early self-collisions, no invalid episodes.
    round_1 = report(248, 3452, 0, 102_400, 7)
    round_11 = report(818, 544, 18, 872_448, 4)
    assert _checkpoint_rank(round_11) < _checkpoint_rank(round_1)
    same_slices_safer = report(100, 100, 30, 872_448, 4)
    assert _checkpoint_rank(same_slices_safer) < _checkpoint_rank(round_11)


def test_s3_off_trains_without_limiter_artifact():
    with TemporaryDirectory() as scratch:
        root = Path(scratch)
        path = _test_config(root)
        values = json.loads(path.read_text())
        values["environment"]["is_s3_off"] = True
        values["stages"]["limiter_path"] = None
        path.write_text(json.dumps(values))
        argv = ["deep.s4.train", "--config", str(path), "--zero-belief", "--steps", "1"]
        with (
            patch.object(robot_train, "MjlabBackend", FixedBackend),
            patch.object(
                robot_train,
                "load_limiter",
                side_effect=AssertionError("is_s3_off must not load a limiter"),
            ),
            patch.object(sys, "argv", argv),
        ):
            assert main() == 0
        row = json.loads((root / "out/metrics.jsonl").read_text().splitlines()[0])
        assert row["update"] == 1
        assert "term_advantage_share" in row and "term_advantage_cosine" in row
        assert "base_height_p05_m" in row and "base_height_p50_m" in row
        assert "contact_tick_share" in row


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
