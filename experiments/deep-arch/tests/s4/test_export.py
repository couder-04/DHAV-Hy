"""S4 export: tiny S2 stub + S3 limiter + stand-in actor -> TorchScript + deploy.yaml."""

from pathlib import Path

import numpy as np
import torch
import yaml
from torch import Tensor, nn

from deep.s2.belief_vector import (
    PROBABILITY_HEAD_NAMES,
    S2_BELIEF_SIZE,
    TWO_PART_HEAD_NAMES,
    belief_column,
)
from deep.s3.limiter.belief_layout import GAUSS_HEAD_COUNT
from deep.s3.limiter.limiter import S3Limiter
from deep.s4.actor import ActorConfig, SquashedGaussianActor, parameter_count
from deep.s4.export.checks import observation_sequence, run_sequence
from deep.s4.export.deploy import (
    DeclaredCommands,
    DeployContractError,
    DeployHistory,
    build_deploy,
    check_deploy,
)
from deep.s4.export.export import ExportCheckError, ExportConfig, build_policy, export_policy
from deep.s4.export.pipeline import FRAME_TERM_WIDTHS, PipelinePolicy, history_frames
from deep.s4.export.protocol import (
    ACTION_COUNT,
    ACTOR_INPUT_SIZE,
    TrainingOnlyModuleError,
    mark_training_only,
)
from deep.s4.wiring import robot_action_layout
from tests.s3 import run_checks
from tests.s3.limiter_fixtures import make_config

HISTORY_TICKS = 4


class StubS2(nn.Module):
    """113-number belief that drifts with a running mean of the frame: stateful like the real S2.

    Grip and motor are two-part heads: off-spike mu 0.8 and 1.0, spike probability 0.3.
    """

    def __init__(self) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.full((S2_BELIEF_SIZE,), 0.01))
        self.register_buffer("memory", torch.zeros(1, S2_BELIEF_SIZE))
        self.register_buffer("spike_values", torch.ones(len(TWO_PART_HEAD_NAMES)))
        self.register_buffer("offset", torch.zeros(S2_BELIEF_SIZE))
        for name, part, value in (
            ("grip", "mu", 0.8),
            ("motor", "mu", 1.0),
            ("grip", "p", 0.3),
            ("motor", "p", 0.3),
        ):
            self.offset[belief_column(name, part)] = value
        self.sigma_columns = [
            belief_column(name, "sigma") for name in ("vx", "grip", "motor", "slope")
        ]
        # TorchScript cannot read module-level ints inside forward: keep them as attributes.
        self.belief_size = S2_BELIEF_SIZE
        # A real S2 gives sigmoid probabilities: keep the stub's p columns inside [0, 1].
        self.probability_columns = [
            belief_column(name, "p") for name in (*TWO_PART_HEAD_NAMES, *PROBABILITY_HEAD_NAMES)
        ]
        self.gauss_head_count = GAUSS_HEAD_COUNT

    @torch.jit.export
    def reset(self) -> None:
        self.memory.zero_()

    def forward(self, frames: Tensor) -> tuple[Tensor, Tensor]:
        newest = frames[:, -1].repeat(1, 2)[:, : self.belief_size]
        self.memory.copy_(0.9 * self.memory + 0.1 * newest)
        belief = self.memory * self.weight + self.offset
        belief[:, self.probability_columns] = belief[:, self.probability_columns].clamp(0.0, 1.0)
        belief[:, self.sigma_columns] = 0.05
        return belief, torch.zeros(frames.shape[0], self.gauss_head_count)


def _actor() -> nn.Module:
    torch.manual_seed(0)
    return nn.Sequential(nn.Linear(ACTOR_INPUT_SIZE, 32), nn.ELU(), nn.Linear(32, ACTION_COUNT))


def _parts() -> tuple[nn.Module, nn.Module, nn.Module]:
    return StubS2(), S3Limiter(make_config(), 1), _actor()


def _template() -> dict:
    """A deploy mapping with a team submission's keys (synthetic values; kd shimmed)."""
    leg = [0.0, 0.65, -1.44, 0.0] * 4
    return {
        "schema_version": 2,
        "actions": {
            "Pos_FL": {"kind": "position", "joint_names": ["FL_hip_joint"]},
            "Vel_FL": {"kind": "velocity", "clip": {"FL_wheel_joint": [-40.0, 40.0]}},
        },
        "default_joint_pos": leg,
        "stiffness": [40.0, 40.0, 40.0, 0.0] * 4,
        "damping": [1.15, 0.2, 0.05, 0.9] * 4,
        "policy_dt": 0.02,
        "history_size": 10,
        "history_length": 9,
        "history_layout": "term_major_oldest_first",
        "history_backfill_first_frame": True,
        "num_one_step_obs": 60,
        "twist_command": {"lin_vel_x": [-0.5, 3.5]},
        "commands": {"vx_max": 3.5},
    }


def _config(output: Path, **changes: object) -> ExportConfig:
    template_path = output / "template_deploy.yaml"
    template_path.write_text(yaml.safe_dump(_template()))
    values = {
        "history": DeployHistory(
            history_ticks=HISTORY_TICKS,
            history_layout="term_major_oldest_first",
            is_backfilled=True,
        ),
        "commands": DeclaredCommands(
            lin_vel_x=(-1.0, 9.0), lin_vel_y=(-0.5, 0.5), ang_vel_z=(-1.0, 1.0), vx_max_m_s=9.0
        ),
        "template_deploy_path": template_path,
        "latency_limit_ms": 1000.0,
        "latency_statistic": "p99_ms",
        "is_reset_on_backfilled_history": True,
        "latency_call_count": 50,
        "equality_tick_count": 30,
    }
    return ExportConfig(**(values | changes))


def _term_major(step_major_newest_first: np.ndarray) -> np.ndarray:
    """Re-lay (ticks, 60) newest-first frames as the evaluator's term-major oldest-first vector."""
    oldest_first = step_major_newest_first[::-1]
    blocks, start = [], 0
    for width in FRAME_TERM_WIDTHS:
        blocks.append(oldest_first[:, start : start + width].reshape(-1))
        start += width
    return np.concatenate(blocks).astype(np.float32)


def test_history_layouts_unpack_to_frames(_output: Path) -> None:
    frames = np.arange(HISTORY_TICKS * 60, dtype=np.float32).reshape(HISTORY_TICKS, 60)
    newest_first = frames[::-1].copy()
    step_major = torch.from_numpy(newest_first.reshape(1, -1))
    term_major = torch.from_numpy(_term_major(newest_first)[None])
    expected = torch.from_numpy(frames)[None]
    torch.testing.assert_close(
        history_frames(step_major, HISTORY_TICKS, False, list(FRAME_TERM_WIDTHS)), expected
    )
    torch.testing.assert_close(
        history_frames(term_major, HISTORY_TICKS, True, list(FRAME_TERM_WIDTHS)), expected
    )


def test_export_round_trip_and_report(output: Path) -> None:
    report = export_policy(_parts(), _config(output), output / "export")
    assert report["parameters"]["actor"] == ACTOR_INPUT_SIZE * 32 + 32 + 32 * 16 + 16
    assert report["max_abs_gap_loaded_vs_eager"] <= 1e-5 and report["latency_pass"]
    assert set(report["latency"]) == {"median_ms", "p99_ms", "call_count"}
    deploy = yaml.safe_load((output / "export" / "deploy.yaml").read_text())
    assert set(deploy) == set(_template())
    assert deploy["damping"] == [1.0, 1.0, 1.0, 0.5] * 4  # D86: official, the shim is gone
    assert deploy["actions"]["Vel_FL"]["clip"]["FL_wheel_joint"] == [-45.0, 45.0]
    assert deploy["history_size"] == HISTORY_TICKS and deploy["commands"]["vx_max"] == 9.0


def test_evaluator_style_call(output: Path) -> None:
    """Call the file the way the organisers' evaluator does: primed history, (1, H*60) in."""
    export_policy(_parts(), _config(output), output / "export")
    policy = torch.jit.load(str(output / "export" / "final.pt"), map_location="cpu")
    rng = np.random.default_rng(0)
    first = rng.normal(size=60).astype(np.float32)
    history = np.tile(first, (HISTORY_TICKS, 1))  # evaluator backfills the first frame
    outputs = []
    for _ in range(6):
        net_in = torch.from_numpy(_term_major(history)).unsqueeze(0)
        with torch.no_grad():
            actions = policy(net_in)
        assert actions.shape == (1, ACTION_COUNT) and torch.isfinite(actions).all()
        outputs.append(actions)
        frame = rng.normal(size=60).astype(np.float32)
        history = np.concatenate([frame[None], history[:-1]])
    # A new backfilled history resets the state: the first output repeats.
    again = policy(torch.from_numpy(_term_major(np.tile(first, (HISTORY_TICKS, 1))))[None])
    torch.testing.assert_close(again, outputs[0])


def _real_actor() -> SquashedGaussianActor:
    torch.manual_seed(1)
    config = ActorConfig(initial_action_std=0.5, action_std_floor=0.01, hidden_sizes=(32, 16))
    actor = SquashedGaussianActor(ACTOR_INPUT_SIZE, robot_action_layout(4.0), config)
    with torch.no_grad():
        actor.mean_head.weight.mul_(20.0)  # push some actions into the tanh tails
    return actor.eval()


def test_real_actor_export(output: Path) -> None:
    """Tiny real actor + S3 limiter + S2 stub: reload equals eager over 100 ticks."""
    actor = _real_actor()
    config = _config(output, equality_tick_count=100)
    report = export_policy((StubS2(), S3Limiter(make_config(), 1), actor), config, output / "real")
    exported_count = report["parameters"]["actor"]
    print(f"actor parameters: exported {exported_count:,}, trained {parameter_count(actor):,}")
    assert ACTOR_INPUT_SIZE == 210
    assert exported_count == parameter_count(actor) - 16  # the spread is not exported
    assert report["max_abs_gap_loaded_vs_eager"] <= 1e-5
    loaded = torch.jit.load(str(output / "real" / "final.pt"), map_location="cpu")
    observations = observation_sequence(100, HISTORY_TICKS * 60, seed=5)
    actions = run_sequence(loaded, observations)
    assert actions.shape == (100, ACTION_COUNT) and torch.isfinite(actions).all()
    bounds = robot_action_layout(4.0).action_bounds
    assert (actions.abs() <= torch.tensor(bounds)).all()
    # The file's actions are the actor's act_deterministic on the same actor inputs.
    policy = build_policy((StubS2(), S3Limiter(make_config(), 1), actor), config)
    policy.reset()
    with torch.no_grad():
        frames = history_frames(observations[0], HISTORY_TICKS, True, list(FRAME_TERM_WIDTHS))
        expected = actor.act_deterministic(policy.actor_input(frames))
    torch.testing.assert_close(actions[:1], expected)


def test_refusals(output: Path) -> None:
    s2, limiter, actor = _parts()
    mark_training_only(actor[0])
    try:
        export_policy((s2, limiter, actor), _config(output), output / "marked")
    except TrainingOnlyModuleError as error:
        assert "actor.0" in str(error)
    else:
        raise AssertionError("a training-only module must be refused")
    try:
        export_policy(_parts(), _config(output, actor_parameter_limit=100), output / "big")
    except ExportCheckError as error:
        assert "D98" in str(error)
    else:
        raise AssertionError("an actor over the limit must be refused")
    try:
        export_policy(_parts(), _config(output, latency_limit_ms=0.0), output / "slow")
    except ExportCheckError as error:
        assert "latency" in str(error)
    else:
        raise AssertionError("latency over the limit must fail")
    shimmed = _template() | {"commands": {"vx_max": 3.5}}
    try:
        check_deploy(shimmed, _template())
    except DeployContractError as error:
        assert "D86" in str(error)
    else:
        raise AssertionError("non-official gains must be refused")


def test_export_saves_clean_state_without_changing_input_modules(output: Path) -> None:
    s2_network, limiter, actor = _parts()
    s2_network.memory = s2_network.weight.unsqueeze(0) * 3
    before = s2_network.memory.detach().clone()
    folder = output / "clean_state"
    export_policy(
        (s2_network, limiter, actor),
        _config(output, reset_export_state=True, latency_call_count=2, equality_tick_count=2),
        folder,
    )
    loaded = torch.jit.load(str(folder / "final.pt"))
    torch.testing.assert_close(loaded.s2_network.memory, torch.zeros_like(before))
    torch.testing.assert_close(s2_network.memory, before)
    assert all(tensor.device.type == "cpu" for tensor in loaded.buffers())


def test_strict_deploy_repairs_wheel_settings_and_preserves_commands(output: Path) -> None:
    template = _template()
    template["stiffness"][3] = 7.0
    template["actions"]["Vel_FL"] = {"kind": "velocity", "joint_names": ["FL_wheel_joint"]}
    template["commands"]["other_setting"] = True
    config = _config(output)
    deploy = build_deploy(
        template, config.history, config.commands, enforce_wheel_deploy_contract=True
    )
    assert deploy["commands"] == {"vx_max": 9.0, "other_setting": True}
    assert deploy["stiffness"][3] == 0.0
    assert deploy["actions"]["Vel_FL"]["clip"] == {"FL_wheel_joint": [-45.0, 45.0]}
    del deploy["actions"]["Vel_FL"]["clip"]
    try:
        check_deploy(deploy, template, enforce_wheel_deploy_contract=True)
    except DeployContractError as error:
        assert "velocity clip" in str(error)
    else:
        raise AssertionError("missing wheel clip accepted")


def test_s3_off_export_zeroes_contract_inputs_and_scripts(output: Path) -> None:
    """The S3-off arm: exported actor inputs have a zero S3 block and the file still reloads."""
    actor = _real_actor()
    config = _config(output, equality_tick_count=20, is_s3_off=True)
    report = export_policy((StubS2(), S3Limiter(make_config(), 1), actor), config, output / "s3off")
    assert report["max_abs_gap_loaded_vs_eager"] <= 1e-5
    policy = build_policy((StubS2(), S3Limiter(make_config(), 1), actor), config)
    policy.reset()
    observations = observation_sequence(3, HISTORY_TICKS * 60, seed=7)
    frames = history_frames(observations[0], HISTORY_TICKS, True, list(FRAME_TERM_WIDTHS))
    with torch.no_grad():
        inputs = policy.actor_input(frames)
    assert bool((inputs[:, -37:] == 0).all())
    governed = build_policy((StubS2(), S3Limiter(make_config(), 1), actor), _config(output))
    governed.reset()
    with torch.no_grad():
        assert not bool((governed.actor_input(frames)[:, -37:] == 0).all())


def test_s3_off_export_omits_limiter_and_matches_legacy_s3_off(output: Path) -> None:
    """An S3-off export has no limiter module and gives identical actions to legacy S3-off."""
    actor = _real_actor()
    config = _config(output, equality_tick_count=20, is_s3_off=True)
    report = export_policy((StubS2(), None, actor), config, output / "s3off_no_limiter")
    assert report["parameters"]["s3"] == 0
    assert report["max_abs_gap_loaded_vs_eager"] <= 1e-5
    loaded = torch.jit.load(str(output / "s3off_no_limiter" / "final.pt"), map_location="cpu")
    module_names = [name for name, _ in loaded.named_modules()]
    assert not any("limiter" in name for name in module_names), module_names
    eager = build_policy((StubS2(), None, actor), config)
    assert not hasattr(eager, "limiter")

    legacy = PipelinePolicy(
        (StubS2(), S3Limiter(make_config(), 1), eager.actor),
        config.history.history_ticks,
        config.history.history_layout,
        is_reset_on_backfilled_history=config.is_reset_on_backfilled_history,
        is_reset_on_first_call=config.is_reset_on_first_call,
        actor_observation_clip=config.actor_observation_clip,
        is_s3_off=True,
    ).eval()
    observations = observation_sequence(20, HISTORY_TICKS * 60, seed=11)
    torch.testing.assert_close(
        run_sequence(loaded, observations), run_sequence(legacy, observations), atol=1e-6, rtol=0
    )
    torch.testing.assert_close(
        run_sequence(eager, observations), run_sequence(legacy, observations), atol=0.0, rtol=0.0
    )


def run(output_dir: Path) -> list[tuple[str, str, str]]:
    """Run the export checks."""
    return run_checks(output_dir, globals())
