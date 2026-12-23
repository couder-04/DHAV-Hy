"""Drive collection workers and publish the run manifest."""

import argparse
import json
import os
import signal
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from importlib import import_module
from multiprocessing import get_context
from pathlib import Path
from types import SimpleNamespace
from typing import BinaryIO, cast

import numpy as np

from deep.data.collection.config import CollectionConfig, add_round3_arguments
from deep.data.collection.episode_parts import DriverRange, EpisodeParts
from deep.data.collection.episode_plan import (
    expand_matched_worlds,
    matched_episode_metadata,
    worker_episode_indices,
    world_count,
)
from deep.data.collection.episode_runner import DriverRuntime, EpisodeRunner, raise_episode_timeout
from deep.data.collection.episode_world import SimulationStack
from deep.data.collection.scene import SceneBuilder
from deep.s0 import physics
from deep.s0.sampler import World, WorldSampler, WorldSamplerConfig, worlds_to_matrix
from deep.s2 import targets

EPISODES_PER_PART = 8
COMMAND_NAMES = ("lin_vel_x", "lin_vel_y", "ang_vel_z")


@dataclass(frozen=True)
class WorkerJob:
    """Carry one worker's index, ordered worlds and collection settings."""

    worker_index: int
    episodes: Sequence[tuple[int, dict[str, float]]]
    config: CollectionConfig


def atomic_write(path: Path, write: Callable[[BinaryIO], object]) -> None:
    """Write to a temporary file and replace the destination once it is complete."""
    temporary_path = path.with_name(path.name + ".tmp")
    with temporary_path.open("wb") as stream:
        write(stream)
    os.replace(temporary_path, path)


def run_tag() -> str:
    """Identify the scheduler job or local parent process in scene filenames."""
    if "SLURM_JOB_ID" in os.environ:
        job_id = os.environ.get("SLURM_ARRAY_JOB_ID", os.environ["SLURM_JOB_ID"])
        task_id = os.environ.get("SLURM_ARRAY_TASK_ID", "0")
        return f"{job_id}_{task_id}"
    job_id = os.environ.get("JOB") or os.environ.get("PBS_JOBID", "").split(".")[0]
    return f"pbs{job_id}" if job_id else f"local{os.getppid()}"


def _driver_range(command_settings: Mapping[str, Sequence[float]]) -> DriverRange:
    return (
        np.array([command_settings.get(name, [-9, 9])[0] for name in COMMAND_NAMES]),
        np.array([command_settings.get(name, [-9, 9])[1] for name in COMMAND_NAMES]),
    )


def _driver_physics(
    proportional_gain: Sequence[float],
    derivative_gain: Sequence[float],
    action_scale: Sequence[float],
) -> dict[str, float]:
    return {
        "kp_calf": float(proportional_gain[2]),
        "kd_calf": float(derivative_gain[2]),
        "scale_calf": float(action_scale[2]),
        "kd_wheel": float(derivative_gain[3]),
        "scale_wheel": float(action_scale[3]),
        "r_wheel": physics.WHEEL_RADIUS_M,
        "wheel_stall": physics.WHEEL_STALL_TORQUE_NM,
        "wheel_noload": 45.0,
    }


def _load_drivers(
    config: CollectionConfig, *, evaluator_actuator_model: str = "auto"
) -> tuple[SimulationStack, list[DriverRuntime], list[dict[str, float]]]:
    sys.path.insert(0, config.scripts_dir)
    # The organiser modules live at the path supplied by the worker's job.
    torch = import_module("torch")
    evaluator = import_module("eval_policy_dhav1w")
    driver_api = import_module("sim2sim_mujoco_dhav1w")
    scene_builder = cast(SceneBuilder, import_module("_scene_builder"))
    torch.set_num_threads(1)
    yaml = import_module("yaml")

    stack = SimulationStack(evaluator, driver_api, scene_builder)
    drivers, driver_physics = [], []
    for driver_dir in config.driver_dirs:
        policy_path = next(
            f"{driver_dir}/{name}"
            for name in ("final.pt", "policy.pt")
            if os.path.exists(f"{driver_dir}/{name}")
        )
        deploy_path = f"{driver_dir}/deploy.yaml"
        runtime = stack.evaluator.build_runtime(
            "s2",
            policy_path,
            deploy_path,
            False,
            actuator_args=SimpleNamespace(actuator_model=evaluator_actuator_model),
        )
        runtime.spawn_yaw = 0.0
        with open(deploy_path, encoding="utf-8") as deploy_file:
            command_settings = (yaml.safe_load(deploy_file) or {}).get("twist_command", {})
        drivers.append(DriverRuntime(runtime, runtime.policy, _driver_range(command_settings)))
        driver_physics.append(_driver_physics(runtime.kp, runtime.kd, runtime.per_joint_scale))
    return stack, drivers, driver_physics


def _record_episode(
    runner: EpisodeRunner, episode_index: int, world_parameters: Mapping[str, float]
) -> None:
    recording = runner.recording
    first_tick = recording.tick_count
    start_time_s = time.monotonic()
    try:
        signal.alarm(int(runner.config.episode_timeout_s))
        recording.episodes.append(runner.run(episode_index, world_parameters, run_tag))
    except Exception as error:
        # Only discard rows from the failed episode. The next one reuses the drivers.
        recording.truncate(first_tick)
        runner.restore()
        for driver in runner.drivers:
            driver.runtime.actuator.__dict__.pop("limits", None)
        error_type = type(error).__name__
        recording.episodes.append(
            {"episode": episode_index, "error": f"{error_type}: {str(error)[:200]}"}
            | matched_episode_metadata(
                world_parameters,
                is_carry_robot_values_enabled=runner.config.is_carry_robot_values_enabled,
            )
        )
        print(
            f"episode {episode_index} dropped after {time.monotonic() - start_time_s:.0f} s: "
            f"{error_type}: {str(error)[:120]}",
            flush=True,
        )
    finally:
        signal.alarm(0)


def worker(job: WorkerJob) -> int:
    """Collect one worker's worlds and return its index after saving the last part."""
    stack, drivers, driver_physics = _load_drivers(job.config)
    recording = EpisodeParts(
        job.config.output_dir,
        job.worker_index,
        driver_physics,
        [driver.command_range for driver in drivers],
    )
    signal.signal(signal.SIGALRM, raise_episode_timeout)
    robot_group = None
    bus_sag_factor = None
    for episode_index, planned_parameters in job.episodes:
        world_parameters = planned_parameters
        if job.config.is_carry_robot_values_enabled:
            next_robot_group = world_parameters["world_group"]
            if next_robot_group != robot_group:
                bus_sag_factor = None
            robot_group = next_robot_group
            if bus_sag_factor is not None:
                world_parameters = world_parameters | {"initial_bus_sag_factor": bus_sag_factor}
        runner = EpisodeRunner(stack, drivers, job.config, recording)
        _record_episode(runner, episode_index, world_parameters)
        if job.config.is_carry_robot_values_enabled:
            outcome = recording.episodes[-1]
            if outcome.get("ticks"):
                bus_sag_factor = outcome["bus_sag_end_factor"]
        if len(recording.episodes) >= EPISODES_PER_PART:
            recording.save(atomic_write)
    recording.save(atomic_write)
    return job.worker_index


def _arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        epilog=(
            "For round 3 or 4 options, run with help-round3 or help-round4"
            " preceded by two hyphens."
        )
    )
    parser.add_argument("--scripts", required=True)
    parser.add_argument("--drivers", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--episodes", type=int, required=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--duration", type=float, default=12.0)
    parser.add_argument(
        "--cmd-mode",
        default="independent",
        choices=["independent", "conditional", "uniform", "driver"],
    )
    parser.add_argument("--hold", default="exponential", choices=["uniform", "exponential"])
    parser.add_argument("--probe-share", type=float, default=0.0)
    parser.add_argument("--nominal-share", type=float, default=0.2)
    parser.add_argument("--soil-share", type=float, default=0.5)
    parser.add_argument("--errors-share", type=float, default=0.5)
    parser.add_argument("--drop-share", type=float, default=0.5)
    parser.add_argument(
        "--fixed-cmd", action="store_true", help="fall test: one command for the whole episode"
    )
    parser.add_argument(
        "--episode-timeout",
        type=float,
        default=900.0,
        help="seconds of wall clock per episode before it is dropped "
        "(24 Nov: one hung worker held a job 1 h)",
    )
    parser.add_argument(
        "--raw",
        action="store_true",
        help="fall test: driver straight on the rollout, no wrapper, no recording",
    )
    parser.add_argument(
        "--budget",
        type=int,
        default=0,
        help="difficulty budget K (0 = old draw; DECIDED 23 Nov: 16)",
    )
    parser.add_argument(
        "--delays-always",
        action="store_true",
        help="delays always drawn, not gated by errors_on (23 Nov)",
    )
    parser.add_argument(
        "--actuator",
        default="sim",
        choices=["sim", "measured", "measured_mirrored"],
        help="leg torque limits: the simulator's linear model, "
        "the organisers' measured curve with a flat braking plateau (23 Nov), "
        "or that curve mirrored on the braking side (28 Nov)",
    )
    add_round3_arguments(parser, is_help_requested="--help-round3" in sys.argv[1:])
    _add_round4_arguments(parser)
    arguments = parser.parse_args()
    if getattr(arguments, "matched_worlds", None) == 0:
        vars(arguments).pop("matched_worlds")
    return arguments


def _add_round4_arguments(parser: argparse.ArgumentParser) -> None:
    """Register opt-in collector options without changing legacy help flags."""
    group = parser.add_argument_group("round 4 options")
    group.add_argument("--help-round4", action="help", help=argparse.SUPPRESS)
    is_help_requested = "--help-round4" in sys.argv[1:]
    help_text = None if is_help_requested else argparse.SUPPRESS
    for name in ("drop-min-height-m", "push-min-impulse-n-s", "event-window-s"):
        group.add_argument(f"--{name}", type=float, default=argparse.SUPPRESS, help=help_text)
    group.add_argument(
        "--grip-change-heads", action="store_true", default=argparse.SUPPRESS, help=help_text
    )
    group.add_argument(
        "--mid-run-motor-share", type=float, default=argparse.SUPPRESS, help=help_text
    )
    group.add_argument("--motor-change-count", type=int, default=argparse.SUPPRESS, help=help_text)
    group.add_argument(
        "--motor-change-factor", type=float, default=argparse.SUPPRESS, help=help_text
    )
    group.add_argument("--driver-shim", nargs="+", default=argparse.SUPPRESS, help=help_text)
    group.add_argument(
        "--wheel-shim",
        choices=("none", "velocity_ratio"),
        default=argparse.SUPPRESS,
        help=help_text,
    )
    group.add_argument(
        "--guaranteed-axis-shares", type=json.loads, default=argparse.SUPPRESS, help=help_text
    )
    group.add_argument("--matched-grip-pairs", type=int, default=argparse.SUPPRESS, help=help_text)
    group.add_argument(
        "--self-contact-label", action="store_true", default=argparse.SUPPRESS, help=help_text
    )


def _draw_worlds(arguments: argparse.Namespace, config: CollectionConfig) -> list[World]:
    sampler_config = WorldSamplerConfig(
        nominal_share=arguments.nominal_share,
        driver_count=len(config.driver_dirs),
        probe_share=arguments.probe_share,
        soil_share=arguments.soil_share,
        errors_share=arguments.errors_share,
        drop_share=arguments.drop_share,
        difficulty_budget=arguments.budget,
        always_draw_delays=arguments.delays_always,
        patch_changes=config.patch_changes,
        guaranteed_axis_shares=getattr(arguments, "guaranteed_axis_shares", None),
        matched_grip_pairs=getattr(arguments, "matched_grip_pairs", 0),
    )
    sampled_count = world_count(arguments.episodes, config.matched_worlds)
    worlds, report = WorldSampler(sampler_config).draw_many(sampled_count, seed=arguments.seed)
    if config.matched_worlds:
        worlds = expand_matched_worlds(worlds, config.matched_worlds, len(config.driver_dirs))
    world_matrix, names = worlds_to_matrix(worlds)
    output_dir = config.output_dir
    np.savez_compressed(output_dir / "worlds.npz", worlds=world_matrix, names=np.array(names))
    metadata = {
        "report": report,
        "args": vars(arguments),
        "truth_names": [*targets.RECORDED_HEAD_NAMES, *config.extra_truth_names()],
        "drivers": list(config.driver_dirs),
    }
    round3_metadata = config.round3_metadata()
    if round3_metadata:
        metadata["round3"] = round3_metadata
    with (output_dir / "collect.json").open("w", encoding="utf-8") as manifest:
        json.dump(metadata, manifest, indent=1)
    plots = import_module("deep.s2.plots")
    plots.plot_worlds(world_matrix, names, report, output_dir / "figures")
    print(json.dumps(report), flush=True)
    return worlds


def _run_workers(jobs: Sequence[WorkerJob], worker_count: int) -> int:
    failed_count = 0
    # The executor surfaces externally killed workers instead of waiting indefinitely.
    with ProcessPoolExecutor(worker_count, mp_context=get_context("fork")) as pool:
        futures = [pool.submit(worker, job) for job in jobs]
        for future in as_completed(futures):
            try:
                print("worker done", future.result(), flush=True)
            except Exception as error:
                failed_count += 1
                print(
                    f"worker FAILED: {type(error).__name__}: {str(error)[:200]} "
                    "(its saved parts are kept)",
                    flush=True,
                )
    return failed_count


def main() -> None:
    """Parse the collection CLI and run the requested workers."""
    arguments = _arguments()
    settings = vars(arguments) | {"drivers": arguments.drivers.split(",")}
    config = CollectionConfig.from_dict(settings)
    world_count(arguments.episodes, config.matched_worlds)
    config.output_dir.mkdir(parents=True, exist_ok=True)
    worlds = _draw_worlds(arguments, config)
    jobs = [
        WorkerJob(
            worker_index,
            [
                (episode_index, worlds[episode_index].to_dict())
                for episode_index in worker_episode_indices(
                    arguments.episodes, worker_index, arguments.workers, config.matched_worlds
                )
            ],
            config,
        )
        for worker_index in range(arguments.workers)
    ]
    failed_count = _run_workers(jobs, arguments.workers)
    if failed_count:
        print(
            f"{failed_count} worker(s) FAILED: the saved parts are valid but the run is incomplete",
            flush=True,
        )
    if not config.is_raw:
        episodes = import_module("deep.data.episodes")
        plots = import_module("deep.s2.plots")
        plots.plot_data(episodes.load([str(config.output_dir)]), config.output_dir / "figures")
    if failed_count:
        sys.exit(3)
