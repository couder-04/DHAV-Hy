"""Compare B0 training observations and targets with a CPU evaluator replay."""

from dataclasses import fields, replace
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from deep.data.collection.sensor_wrapper import Delays, PolicyHistoryLayout
from deep.s2.belief_vector import S2_BELIEF_SIZE
from deep.s2.targets import JOINT_NAMES
from deep.s3.harness.grid import Cell
from deep.s3.harness.world_setup import WorldOptions, parameters
from deep.s3.limiter.belief_layout import LimiterBeliefView
from deep.s3.limiter.limiter import S3Limiter
from deep.s4.actor import SquashedGaussianActor
from deep.s4.commands.sampler import CommandDraw
from deep.s4.env.config import (
    HIP_ACTION_SCALE_RAD,
    THIGH_CALF_ACTION_SCALE_RAD,
    WHEEL_ACTION_SCALE_RAD_S,
)
from deep.s4.env.mjlab_backend import MjlabBackend
from deep.s4.env.robot_environment import (
    BackendStep,
    EpisodePlan,
    RobotEnvironment,
    RobotEnvironmentParts,
)
from deep.s4.env.sensor_batch import SensorBatch
from deep.s4.env.state_builder import S4StateBuilder, SimulatorReading
from deep.s4.export.checkpoint import StreamingExportBelief
from deep.s4.export.deploy import (
    DeclaredCommands,
    DeployHistory,
    build_deploy,
    read_yaml,
    write_yaml,
)
from deep.s4.export.export import ExportConfig, build_policy
from deep.s4.observations.belief import BeliefStage, load_belief_network
from deep.s4.observations.layout import ActorObservationLayout
from deep.s4.robot_config import load_robot_config
from deep.s4.terms import build_terms
from deep.s4.wiring import robot_action_layout
from deep.s4.worlds.planner import WORLD_COLUMNS
from tests.s3 import run_checks
from tests.s3.limiter_fixtures import make_config
from tests.s4.test_checkpoint_test import StreamingStub
from tests.s4.test_export import _template
from tests.s4.test_robot_environment import ENV_COUNT, FakeBackend

ROOT = Path(__file__).resolve().parents[2]
HISTORY_TICKS = 6
WHEELS = [3, 7, 11, 15]
STICK = (1.0, 0.0, 0.0)
ATOL = 1e-5


class ReplayCommands:
    def draw(self, max_speed, region_top):
        return CommandDraw(
            torch.tensor([STICK]),
            torch.zeros(1, 3),
            torch.ones(1, dtype=torch.long),
            torch.zeros(1, dtype=torch.bool),
        )

    def draw_interval_s(self, count):
        return torch.full((count,), 10.0)


class ReplayBackend(MjlabBackend):
    """Replace physics reads and writes while retaining the training observation method."""

    def __init__(self, config, readings):
        self.env_count = 1
        self.options = config.backend
        self._stance = torch.tensor([config.robot.default_joint_positions_rad])
        self.command = torch.zeros(1, 3)
        self.pose = torch.zeros_like(self.command)
        self.last_actions = torch.zeros(1, 16)
        self.sensors = SensorBatch(
            1, config.robot.policy_period_s, "cpu", 0, always_delay=self.options.always_delay
        )
        self._reading, *remaining = readings
        self._readings = iter(remaining)
        self._observation = None

    def set_episode_lengths(self, lengths_s):
        pass

    def apply_worlds(self, env_mask, world_values):
        self.worlds = world_values

    def reset(self, env_mask):
        self.last_actions.masked_fill_(env_mask[:, None], 0)
        self.sensors.reset(env_mask, self.worlds)
        self._observation = None

    def _terminated(self, reading):
        return torch.zeros(1, dtype=torch.bool)

    def step(self, actions):
        self.last_actions.copy_(actions)
        self._reading = next(self._readings)
        self.processed_action = self.sensors.action(actions)
        self._observation = None
        empty = torch.empty(1, 0)
        return BackendStep(self.reading, empty, empty, self._terminated(self.reading))


def _readings(stance, *, is_held):
    standing = FakeBackend()._report(torch.zeros(ENV_COUNT, dtype=torch.bool)).reading
    standing = SimulatorReading(
        **{
            # Optional reading fields (None by default) stay None.
            field.name: (None if (value := getattr(standing, field.name)) is None else value[:1])
            for field in fields(standing)
        }
    )
    for tick in range(9):
        phase = 0 if is_held else tick
        half_roll = torch.tensor(0.01 * phase)
        yield replace(
            standing,
            base_quaternion_wxyz=torch.stack(
                (
                    half_roll.cos(),
                    half_roll.sin(),
                    torch.zeros_like(half_roll),
                    torch.zeros_like(half_roll),
                )
            )[None],
            base_angular_velocity_world_rad_s=torch.tensor([[0.06, 0.11, -0.04]]) * phase,
            joint_positions_rad=torch.tensor([stance]) + 0.003 * phase * torch.arange(16),
            joint_velocities_rad_s=0.1 * phase * torch.arange(16)[None],
        )


def _training(config, belief_path, readings, timing):
    backend = ReplayBackend(config, readings)
    world = torch.tensor([[timing.get(name, 1.0) for name in WORLD_COLUMNS]])
    is_s3_off = config.environment.is_s3_off
    parts = RobotEnvironmentParts(
        backend=backend,
        planner=lambda count: EpisodePlan(
            world, torch.tensor([10.0]), torch.tensor([11.0]), torch.tensor([15.0])
        ),
        command_sampler=ReplayCommands(),
        belief_stage=BeliefStage(load_belief_network(belief_path), S2_BELIEF_SIZE),
        belief_view=(
            None if is_s3_off else LimiterBeliefView(torch.tensor(config.stages.spike_values))
        ),
        limiter=None if is_s3_off else S3Limiter(make_config(), 1),
        terms=build_terms(config.rewards, config.costs),
        builder=S4StateBuilder(1, config.robot.policy_period_s, 0.8),
        layout=ActorObservationLayout(),
        policy_period_s=config.robot.policy_period_s,
        fixed_batch=True,
    )
    return RobotEnvironment(parts, config.environment), backend


def _export_config(output, *, actor_observation_clip=None, is_s3_off=False):
    # Snapshot the staged B0 template's observation and action contract.
    template = _template() | {
        "default_joint_pos": [
            0.1,
            0.65,
            -1.33,
            0.0,
            -0.1,
            0.65,
            -1.33,
            0.0,
            0.1,
            0.87,
            -1.33,
            0.0,
            -0.1,
            0.87,
            -1.33,
            0.0,
        ],
        "action_joint_order": list(JOINT_NAMES),
        "raw_action_clip": 100.0,
        "observations": [
            {"name": name, "scale": scale, "clip": [-100.0, 100.0]}
            for name, scale in zip(
                (
                    "velocity_commands",
                    "base_ang_vel",
                    "projected_gravity",
                    "joint_pos_rel",
                    "joint_vel_rel",
                    "last_action",
                    "pose_commands",
                ),
                (1.0, 0.25, 1.0, 1.0, 0.05, 1.0, 1.0),
                strict=True,
            )
        ],
    }
    template["actions"] = {}
    for index in range(0, 16, 4):
        *legs, wheel = JOINT_NAMES[index : index + 4]
        template["actions"][f"Pos_{index}"] = dict(
            kind="position", joint_names=legs, scale=[0.125, 0.25, 0.25], use_default_offset=True
        )
        template["actions"][f"Vel_{index}"] = dict(
            kind="velocity",
            joint_names=[wheel],
            scale=[5.0],
            clip={wheel: [-45.0, 45.0]},
            use_default_offset=True,
        )
    history = DeployHistory(
        history_ticks=HISTORY_TICKS, history_layout="term_major_oldest_first", is_backfilled=True
    )
    commands = DeclaredCommands(
        lin_vel_x=(-2.0, 11.0), lin_vel_y=(-1.5, 1.5), ang_vel_z=(-2.0, 2.0), vx_max_m_s=11.0
    )
    template_path = output / "template_deploy.yaml"
    write_yaml(template, template_path)
    write_yaml(build_deploy(read_yaml(template_path), history, commands), output / "deploy.yaml")
    return ExportConfig(
        history=history,
        commands=commands,
        template_deploy_path=template_path,
        is_reset_on_first_call=True,
        is_reset_on_backfilled_history=True,
        actor_observation_clip=actor_observation_clip,
        is_s3_off=is_s3_off,
    )


def _evaluator_frame(reading, last_action, deploy):
    # These synthetic readings have only roll. Apply the evaluator's world-to-body rotation.
    scalar, roll, _, _ = reading.base_quaternion_wxyz[0].numpy()
    cosine, sine = 1.0 - 2.0 * roll**2, 2.0 * scalar * roll
    rotation = np.array([[1, 0, 0], [0, cosine, -sine], [0, sine, cosine]])
    joint_pos = reading.joint_positions_rad[0].numpy() - deploy["default_joint_pos"]
    joint_pos[WHEELS] = 0
    terms = (
        STICK,
        rotation.T @ reading.base_angular_velocity_world_rad_s[0].numpy(),
        -rotation[2],
        joint_pos,
        reading.joint_velocities_rad_s[0].numpy(),
        last_action,
        np.zeros(3),
    )
    return np.concatenate(
        [
            np.clip(term, *spec["clip"]) * spec["scale"]
            for spec, term in zip(deploy["observations"], terms, strict=True)
        ]
    ).astype(np.float32)


def _evaluator_targets(action, deploy):
    order = deploy["action_joint_order"]
    targets = np.empty_like(action)
    for block in deploy["actions"].values():
        for name, scale in zip(block["joint_names"], block["scale"], strict=True):
            joint = JOINT_NAMES.index(name)
            offset = deploy["default_joint_pos"][joint] if block["kind"] == "position" else 0.0
            target = offset + scale * float(action[order.index(name)])
            targets[joint] = np.clip(target, *block.get("clip", {}).get(name, (-np.inf, np.inf)))
    return targets


def _training_targets(action, config):
    # Mirror mjlab_config.action_cfgs using the training constants without importing mjlab.
    scales = action.new_tensor(
        [
            HIP_ACTION_SCALE_RAD,
            THIGH_CALF_ACTION_SCALE_RAD,
            THIGH_CALF_ACTION_SCALE_RAD,
            WHEEL_ACTION_SCALE_RAD_S,
        ]
        * 4
    )
    offset = action.new_tensor(config.default_joint_positions_rad)
    offset[WHEELS] = 0
    targets = action * scales + offset
    if config.clip_wheel_targets:
        limit = config.wheel_target_clip_rad_s
        targets[:, WHEELS] = targets[:, WHEELS].clamp(-limit, limit)
    return targets[0]


def _assert_parity(differences):
    gaps = torch.stack(differences)
    summary = ", ".join(
        f"{name}={gap:.7g} (tick {tick})"
        for name, gap, tick in zip(
            ("S1", "S2", "S3", "targets"), gaps.amax(0), gaps.argmax(0), strict=True
        )
    )
    assert bool((gaps <= ATOL).all()), f"max absolute gaps at atol={ATOL}: {summary}"


def _timing(*, has_nominal_delay):
    cell = Cell(
        test="T1",
        axis="synthetic",
        speed_m_s=STICK[0],
        leg_delay_ms=20 if has_nominal_delay else 0,
        wheel_delay_ms=10 if has_nominal_delay else 0,
        observation_delay_ms=10 if has_nominal_delay else 0,
    )
    timing = parameters(cell, 0, WorldOptions(is_fractional_observation_delay=False))
    return timing | {"errors_on": 0, "drop_p": 0, "smoothing": 0, "wheel_gain": 1, "jitter_ms": 0}


def _load_replay_config(actor_observation_clip: float | None, *, is_s3_off: bool = False):
    config = load_robot_config(ROOT / "deep/s4/configs/b0.json")
    if actor_observation_clip is None and not is_s3_off:
        return config
    return replace(
        config,
        environment=replace(
            config.environment,
            actor_observation_clip=actor_observation_clip,
            is_s3_off=is_s3_off,
        ),
    )


def _assert_obs_clip(train_obs, exported_input, actor_observation_clip: float | None):
    if actor_observation_clip is not None:
        limit = actor_observation_clip + 1e-6
        assert max(float(train_obs.abs().max()), float(exported_input.abs().max())) <= limit


def _replay_actor(obs_size: int, config):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(7)
        return SquashedGaussianActor(
            obs_size,
            robot_action_layout(config.robot.leg_action_bound),
            config.actor,
        ).eval()


@torch.no_grad()
def _replay(
    output,
    *,
    has_nominal_delay=False,
    is_held=False,
    actor_observation_clip=None,
    is_s3_off=False,
):
    config = _load_replay_config(actor_observation_clip, is_s3_off=is_s3_off)
    belief_path = output / "belief.pt"
    torch.jit.script(StreamingStub()).save(str(belief_path))
    timing = _timing(has_nominal_delay=has_nominal_delay)
    readings = list(_readings(config.robot.default_joint_positions_rad, is_held=is_held))
    training, backend = _training(config, belief_path, readings, timing)
    actor = _replay_actor(training.actor_observation_size, config)
    export = _export_config(
        output, actor_observation_clip=actor_observation_clip, is_s3_off=is_s3_off
    )
    belief = StreamingExportBelief(belief_path, config.backend, config.stages.spike_values)
    limiter = None if is_s3_off else S3Limiter(make_config(), 1)
    pipeline = build_policy((belief, limiter, actor), export)
    actor_inputs = []
    pipeline.actor.register_forward_pre_hook(lambda module, args: actor_inputs.append(args[0]))
    deploy = read_yaml(output / "deploy.yaml")
    layout = PolicyHistoryLayout(
        history_ticks=deploy["history_size"],
        frame_width=60,
        has_pose_command=True,
        is_term_major=True,
    )
    delays = Delays(timing, np.random.default_rng(0), deploy["policy_dt"])
    train_obs, _ = training.reset()
    last_action = np.zeros(16, dtype=np.float32)
    history = np.empty((layout.history_ticks, layout.frame_width), dtype=np.float32)
    differences = []
    for tick, reading in enumerate(readings):
        frame = _evaluator_frame(reading, last_action, deploy)
        if has_nominal_delay:
            delivered = delays.frame(frame).copy()
            delivered[:3], delivered[41:57] = frame[:3], frame[41:57]
            frame = delivered
        if tick == 0:
            history[:] = frame
        else:
            history = np.roll(history, -1, axis=0)
            history[-1] = frame
        exported = pipeline(torch.from_numpy(layout.rebuild(history))[None])[0].numpy()
        train_action = actor.act_deterministic(train_obs)
        # Hold external action feedback fixed in the constant-live-history case.
        feedback = torch.zeros_like(train_action) if is_held else train_action
        if tick + 1 < len(readings):
            next_obs = training.step(feedback, actor.action_std()[None]).actor_observations
            processed = backend.processed_action
        else:
            processed = backend.sensors.action(feedback)
        train_targets = _training_targets(train_action if is_held else processed, config.robot)
        clip = deploy["raw_action_clip"]
        sent = np.clip(exported, -clip, clip)
        last_action = np.zeros_like(sent) if is_held else sent
        applied = np.clip(delays.action(sent) if has_nominal_delay else sent, -clip, clip)
        targets = torch.from_numpy(_evaluator_targets(applied, deploy))
        errors = (actor_inputs[-1] - train_obs).abs()[0]
        _assert_obs_clip(train_obs, actor_inputs[-1], actor_observation_clip)
        differences.append(
            torch.stack(
                (
                    errors[:60].max(),
                    errors[60:173].max(),
                    errors[173:].max(),
                    (train_targets - targets).abs().max(),
                )
            )
        )
        if tick + 1 < len(readings):
            train_obs = next_obs
    _assert_parity(differences)


def test_clean_b0_observations_and_targets_match(output):
    _replay(output)


def test_nominal_delay_b0_observations_and_targets_match(output):
    _replay(output, has_nominal_delay=True)


def test_live_repeated_frames_keep_streaming_state(output):
    _replay(output, is_held=True)


def test_actor_observation_clip_matches_between_training_and_export(output):
    _replay(output, actor_observation_clip=0.75)


def test_s3_off_observations_and_targets_match(output):
    _replay(output, is_s3_off=True)


def run(output_dir):
    return run_checks(output_dir, globals())


if __name__ == "__main__":
    with TemporaryDirectory(prefix="s4_export_training_parity_") as scratch:
        results = run(Path(scratch))
    for name, status, detail in results:
        print(f"{status} {name}\n{detail}".rstrip())
    raise SystemExit(any(status != "pass" for _, status, _ in results))
