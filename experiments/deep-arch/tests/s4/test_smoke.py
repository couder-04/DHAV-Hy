"""S4 smoke CLI: timing loop with a stand-in simulator, CLI settings, no mjlab import (CPU).

Set S4_ROBOT_XML (and run in the S4 venv, /var/tmp/pulsar_s4/venv) to also build the real
mjlab scene for 2 robots on the CPU and time 2 ticks.
"""

import importlib.util
import os
import sys
import traceback

import torch

from deep.s4.env.state_builder import S4StateBuilder
from deep.s4.smoke.cli import env_config_from_arguments, main, parse_arguments
from deep.s4.smoke.loop import SmokePipeline, SmokeRun, profile_pipeline, time_pipeline
from deep.s4.smoke.mjlab_pipeline import timing_terms
from deep.s4.terms import term_names
from tests.s4.test_robot_environment import ENV_COUNT, FakeBackend

STANCE = "0,0.65,-1.44,0,0,0.65,-1.44,0,0,0.87,-1.37528,0,0,0.87,-1.37528,0"
HAS_MJLAB = importlib.util.find_spec("mjlab") is not None


class CountingSimulator:
    """Stand-in simulator: counts steps and returns the fake backend's standing reading."""

    def __init__(self) -> None:
        self.backend = FakeBackend()
        self.step_count = 0

    def step(self, actions: torch.Tensor) -> None:
        assert actions.shape == (ENV_COUNT, 16)
        self.step_count += 1

    def read(self):
        return self.backend.observe().reading


def _pipeline(simulator: CountingSimulator) -> SmokePipeline:
    return SmokePipeline(
        step_simulator=simulator.step,
        read=simulator.read,
        builder=S4StateBuilder(ENV_COUNT, 0.02, 0.8),
        terms=timing_terms(),
    )


def test_time_pipeline_runs_warmup_and_timed_ticks():
    simulator = CountingSimulator()
    run = SmokeRun(env_count=ENV_COUNT, step_count=5, warmup_steps=2, device="cpu")
    report = time_pipeline(_pipeline(simulator), run)
    assert simulator.step_count == 7
    assert report["env_count"] == ENV_COUNT and report["step_count"] == 5
    assert report["steps_per_s"] > 0 and report["elapsed_s"] > 0
    assert abs(report["robot_steps_per_s"] - ENV_COUNT * report["steps_per_s"]) < 1e-6
    assert report["torch_peak_allocated_gb"] is None and report["device_used_gb"] is None
    assert report["term_values_finite"]
    assert len(term_names(timing_terms())) > 10


def test_profile_stand_in_stages():
    simulator = CountingSimulator()
    run = SmokeRun(env_count=ENV_COUNT, step_count=20, warmup_steps=3, device="cpu")
    report = profile_pipeline(_pipeline(simulator), run)
    assert simulator.step_count == 23
    assert set(report) == {"simulation", "reader", "state", "terms"}
    assert all(row["calls"] == 20 and row["cpu_us"] > 0 for row in report.values())
    print(f"S4 CPU profile (20 ticks): {report}")


def test_smoke_run_refuses_empty_counts():
    for counts in ((0, 1, 0), (1, 0, 0), (1, 1, -1)):
        try:
            SmokeRun(
                env_count=counts[0], step_count=counts[1], warmup_steps=counts[2], device="cpu"
            )
        except ValueError:
            continue
        raise AssertionError(f"{counts} must be refused")


def test_cli_settings():
    arguments = parse_arguments(
        [
            "--robot-xml", "robot.xml", "--default-joint-positions", STANCE,
            "--self-clearance-margin-m", "0.1", "--leg-action-bound", "4.0",
            "--robot-count", "1024",
        ]
    )  # fmt: skip
    config = env_config_from_arguments(arguments)
    assert config.integrator == "implicitfast" and config.decimation == 40
    assert config.default_joint_positions_rad[9] == 0.87
    assert arguments.robot_count == 1024 and arguments.device == "cuda:0"
    assert arguments.steps == 200 and arguments.warmup_steps == 20
    assert config.contacts_per_robot is None and config.constraints_per_robot is None
    sized = parse_arguments(
        [
            "--robot-xml", "robot.xml", "--default-joint-positions", STANCE,
            "--self-clearance-margin-m", "0", "--leg-action-bound", "4.0",
            "--robot-count", "8", "--contacts-per-robot", "256", "--constraints-per-robot", "1024",
        ]
    )  # fmt: skip
    sized_config = env_config_from_arguments(sized)
    assert (sized_config.contacts_per_robot, sized_config.constraints_per_robot) == (256, 1024)


def test_cli_import_does_not_need_mjlab():
    # This module imported the CLI at the top: without mjlab that import already proves it;
    # with mjlab, nothing this suite ran before should have pulled it in.
    assert "mjlab" not in sys.modules


def test_real_scene_on_cpu_when_available():
    robot_xml = os.environ.get("S4_ROBOT_XML")
    if not HAS_MJLAB or not robot_xml:
        print("skip: real mjlab scene needs mjlab (S4 venv) and S4_ROBOT_XML")
        return
    # Margin 0: MuJoCo Warp refuses a non-zero geom margin while the MJCF enables MULTICCD
    # (open S4 env question); buffers sized so 2 standing robots do not overflow.
    report = main(
        [
            "--robot-xml", robot_xml, "--default-joint-positions", STANCE,
            "--self-clearance-margin-m", "0", "--leg-action-bound", "4.0",
            "--contacts-per-robot", "256", "--constraints-per-robot", "1024",
            "--robot-count", "2", "--steps", "2", "--warmup-steps", "1", "--device", "cpu",
        ]
    )  # fmt: skip
    assert report["env_count"] == 2 and report["term_values_finite"]


def run():
    """Run every check; return (name, status, note) rows."""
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
