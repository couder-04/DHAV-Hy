"""Synthetic checks for CPU checkpoint export, monitoring, and battery workers."""

import csv
import json
import os
from dataclasses import asdict, replace
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch
import yaml
from torch import Tensor, nn

from deep.s4 import checkpoint_test
from deep.s4.battery.runner import PolicyLabel, policy_result, run_parallel_scenarios, run_scenarios
from deep.s4.battery.scenarios import battery_scenarios
from deep.s4.export.checkpoint import StreamingExportBelief
from deep.s4.export.checks import observation_sequence, run_sequence
from deep.s4.export.export import build_policy
from deep.s4.observations.layout import ActorObservationLayout
from deep.s4.robot_train import _learner, _save, build_constraint, robot_learner_spec
from tests.s3 import run_checks
from tests.s4 import test_export as export_fixtures
from tests.s4.battery_fixtures import CONFIG_VALUES, SyntheticPolicy, make_config
from tests.s4.test_robot_train import _test_config


class StreamingStub(nn.Module):
    def __init__(self):
        super().__init__()
        self.belief = export_fixtures.StubS2()

    @torch.jit.export
    def reset_envs(self, mask: Tensor) -> None:
        if bool(mask[0]):
            self.belief.reset()

    def forward(self, channels: Tensor) -> Tensor:
        belief, _ = self.belief(channels.unsqueeze(1))
        return belief


def _setup(root, *, template_pose=None):
    training = _test_config(root)
    export = export_fixtures._config(root)
    template = yaml.safe_load(export.template_deploy_path.read_text())
    training_pose = json.loads(training.read_text())["robot"]["default_joint_positions_rad"]
    template["default_joint_pos"] = training_pose if template_pose is None else template_pose
    export.template_deploy_path.write_text(yaml.safe_dump(template))
    (root / "measured.json").write_text(
        json.dumps({"governor_rate_deadband_m_s2": 0, "torque_headroom_margin": 0})
    )
    (root / "battery-config.json").write_text(json.dumps(CONFIG_VALUES))
    setup = root / "setup.json"
    setup.write_text(
        json.dumps(
            {
                "training_config": training.name,
                "belief_path": "belief.pt",
                "limiter_values": "design.json",
                "conformal_k": "conformal-k.json",
                "measured_values": "measured.json",
                "template_deploy_path": export.template_deploy_path.name,
                "history": asdict(export.history),
                "commands": asdict(export.commands),
                "battery_config": "battery-config.json",
                "scripts_dir": "scripts",
                "actuator_model": "test",
                "episode_timeout_s": 10,
                "gains": "official",
                "arm": "synthetic",
                "training_seed": 2,
            }
        )
    )
    parsed = checkpoint_test._load_setup(setup)
    return replace(parsed, export=replace(parsed.export, latency_call_count=50))


def test_rebuild_and_export(output):
    torch.manual_seed(2)
    setup = _setup(output)
    torch.jit.script(StreamingStub()).save(str(setup.belief_path))
    config = setup.training
    spec = robot_learner_spec(config, ActorObservationLayout().size)
    learner = _learner(config, spec, build_constraint(config.constraint, "cpu"))
    checkpoint = output / "update-0003.pt"
    _save(checkpoint, learner, 3)
    policy_dir = output / "policy"
    _, limiter, _ = export_fixtures._parts()
    with patch.object(checkpoint_test, "build_limiter", return_value=limiter) as build_limiter:
        assert checkpoint_test._export_checkpoint(checkpoint, setup, policy_dir) == 3
    build_limiter.assert_called_once_with(
        setup.limiter_values, setup.conformal_k, setup.measured_values, robots=1
    )
    exported = torch.jit.load(str(policy_dir / "final.pt"), map_location="cpu")
    belief = StreamingExportBelief(setup.belief_path, config.backend, config.stages.spike_values)
    eager = build_policy((belief, limiter, learner.parts.actor), setup.export)
    observations = observation_sequence(5, setup.export.history.history_ticks * 60, seed=7)
    torch.testing.assert_close(
        run_sequence(exported, observations), run_sequence(eager, observations)
    )


def test_s3_off_checkpoint_export_skips_limiter(output):
    torch.manual_seed(2)
    setup = _setup(output)
    training = replace(
        setup.training, environment=replace(setup.training.environment, is_s3_off=True)
    )
    setup = replace(
        setup,
        training=training,
        limiter_values=None,
        conformal_k=None,
        measured_values=None,
    )
    torch.jit.script(StreamingStub()).save(str(setup.belief_path))
    spec = robot_learner_spec(training, ActorObservationLayout().size)
    learner = _learner(training, spec, build_constraint(training.constraint, "cpu"))
    checkpoint = output / "update-0004.pt"
    _save(checkpoint, learner, 4)
    policy_dir = output / "policy_s3_off"
    with patch.object(
        checkpoint_test,
        "build_limiter",
        side_effect=AssertionError("is_s3_off must not build a limiter"),
    ):
        assert checkpoint_test._export_checkpoint(checkpoint, setup, policy_dir) == 4
    exported = torch.jit.load(str(policy_dir / "final.pt"), map_location="cpu")
    assert not any("limiter" in name for name, _ in exported.named_modules())


def test_template_with_another_pose_is_refused(output):
    # The c787840 pose under a b0-pose policy flipped it at 1 m/s (3 Dec 2026).
    try:
        _setup(output, template_pose=[0.0, 0.65, -1.44, 0.0] * 4)
    except ValueError as error:
        assert "default_joint_pos" in str(error)
    else:
        raise AssertionError("a template pose other than the training pose must be refused")


def _synthetic_episode(config):
    policy = SyntheticPolicy(gain=0.9, top_m_s=4.0)

    def episode(scenario, seed):
        assert torch.get_num_threads() == 1
        return policy(scenario, seed, config)

    return episode


def test_watch_skips_completed_and_drains_on_train_end(output):
    setup = _setup(output)
    run_dir = output / "train" / "checkpoints"
    run_dir.mkdir(parents=True)
    out = output / "results"
    checkpoints = [
        run_dir / name
        for name in (
            "student_after_dagger.pt",
            "update-0002.pt",
            "update-0001.pt",
            "update-0003.pt",
        )
    ]
    for index, path in enumerate(checkpoints[:-1]):
        path.touch()
        os.utime(path, (index + 1, index + 1))
    completed = out / checkpoints[1].stem / "battery.json"
    completed.parent.mkdir(parents=True)
    completed.write_text("{}")
    (run_dir / "update-0004.pt.tmp").touch()
    status = run_dir.parent / "status.txt"
    records = run_scenarios(
        battery_scenarios(setup.battery, 9.0), _synthetic_episode(setup.battery), setup.battery
    )
    visited = []

    def export(checkpoint, _setup, policy_dir):
        visited.append(checkpoint)
        policy_dir.mkdir()
        return checkpoints.index(checkpoint)

    def evaluate(_policy_dir, _options, label, config, *, workers):
        assert workers == 2
        return policy_result(label, records, [], config)

    def finish_training(_seconds):
        assert not status.exists(), "watch should have stopped after TRAIN_END"
        checkpoints[-1].touch()
        status.write_text("TRAIN_END\n")

    with (
        patch.object(checkpoint_test, "_export_checkpoint", side_effect=export),
        patch.object(checkpoint_test, "evaluate_policy", side_effect=evaluate),
        patch.object(checkpoint_test.time, "sleep", side_effect=finish_training),
    ):
        checkpoint_test.watch(
            run_dir, setup, out, poll_s=60, workers=2, extra_checkpoints=(checkpoints[0],)
        )
        checkpoint_test.watch(
            run_dir, setup, out, poll_s=60, workers=2, extra_checkpoints=(checkpoints[0],)
        )
    expected = [checkpoints[index] for index in (0, 2, 3)]
    assert visited == expected
    with (out / "summary.csv").open(newline="") as source:
        summary = list(csv.DictReader(source))
    assert [row["checkpoint"] for row in summary] == [path.name for path in expected]
    assert [row["update"] for row in summary] == ["0", "2", "3"]
    result = checkpoint_test.read_policy_result(out / expected[-1].stem / "battery.json")
    assert float(summary[-1]["mean_speed_m_s"]) == result["d77"]["mean_speed_m_s"]
    assert int(summary[-1]["organiser_runs"]) == result["organiser_2026_11_30"]["runs"]


def test_parallel_scenario_split_matches_serial(_output):
    config = make_config()
    scenarios = battery_scenarios(config, 5.0)
    make_episode = partial(_synthetic_episode, config)
    serial = run_parallel_scenarios(scenarios, make_episode, config, workers=1)
    parallel = run_parallel_scenarios(scenarios, make_episode, config, workers=2)
    assert serial == parallel
    label = PolicyLabel(policy="synthetic", arm="test", training_seed="2")
    assert policy_result(label, serial, [], config) == policy_result(label, parallel, [], config)


def run(output_dir):
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        return run_checks(output_dir, globals())
    finally:
        torch.set_num_threads(threads)


if __name__ == "__main__":
    with TemporaryDirectory(prefix="s4-checkpoint-test-") as directory:
        results = run(Path(directory))
    for name, status, details in results:
        print(f"{status} {name}")
        if details:
            print(details)
    raise SystemExit(any(status != "pass" for _, status, _ in results))
