"""Record a driver policy's straight sprints at its own deploy.yaml gains (D85, job D).

Usage::

    python -m deep.s4.references.sprint_recorder --scripts <organiser scripts>
        --policy-dir <folder with final.pt + deploy.yaml> --out <new folder>
        [--speeds 6,7,8,9 --runs 10 --duration-s 20]

The episode loop is the collection runner (``EpisodeRunner``) with sprint
hooks; the world is the S3 nominal world on flat ground. One ``.npz`` per
run plus ``index.json`` (speed, seed, fell, tick count) are written.
"""

import json
from argparse import ArgumentParser
from collections.abc import Callable
from dataclasses import asdict, dataclass, replace
from hashlib import sha256
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from deep.data.collection.cli import _load_drivers
from deep.data.collection.config import CollectionConfig
from deep.data.collection.episode_runner import EpisodeRunner
from deep.jobs.s3_tests.run_flags import speed_list
from deep.s3.harness.episode import TraceOnlyRecording
from deep.s3.harness.grid import Cell
from deep.s3.harness.world_setup import WorldOptions, parameters
from deep.s4.references.sprint_hooks import SprintHooks, SprintScript

SprintFunction = Callable[[float, int], dict[str, NDArray]]


@dataclass(frozen=True, kw_only=True)
class SprintPlan:
    """Speeds (m/s), runs per speed and run length (s); job D: 6-9 m/s, 10 runs, 20 s."""

    speeds_m_s: tuple[float, ...] = (6, 7, 8, 9)
    runs_per_speed: int = 10
    duration_s: float = 20.0
    base_seed: int = 313


def sprint_seed(base_seed: int, speed_m_s: float, run_index: int) -> int:
    """Return a stable 32-bit seed per (speed, run)."""
    digest = sha256(f"{base_seed}:sprint:{speed_m_s}:{run_index}".encode()).digest()
    return int.from_bytes(digest[:4])


def record_sprints(plan: SprintPlan, sprint: SprintFunction, out_folder: Path) -> list[dict]:
    """Run every (speed, run) and write its trace and the index.

    ``sprint(speed_m_s, seed)`` returns the arrays of ``SprintHooks.trace``.
    An existing out folder is refused so earlier recordings are never
    overwritten.
    """
    out_folder.mkdir(parents=True, exist_ok=False)
    index = []
    for speed_m_s in plan.speeds_m_s:
        for run_index in range(plan.runs_per_speed):
            seed = sprint_seed(plan.base_seed, speed_m_s, run_index)
            trace = sprint(speed_m_s, seed)
            file_name = f"sprint_{speed_m_s:g}mps_{run_index:02d}.npz"
            np.savez_compressed(out_folder / file_name, **trace)
            index.append(
                {
                    "file": file_name,
                    "speed_m_s": speed_m_s,
                    "run_index": run_index,
                    "seed": seed,
                    "fell": bool(trace["fall"].any()),
                    "tick_count": int(len(trace["time_s"])),
                }
            )
    with (out_folder / "index.json").open("w", encoding="utf-8") as index_file:
        json.dump({"plan": asdict(plan), "runs": index}, index_file, indent=2)
    return index


def collection_sprint(scripts: Path, policy_dir: Path, plan: SprintPlan) -> SprintFunction:
    """Load the driver once and return a function that simulates one sprint."""
    config = CollectionConfig(
        scripts_dir=str(scripts),
        driver_dirs=(str(policy_dir),),
        output_dir=policy_dir,
        duration_s=plan.duration_s,
        command_mode="driver",
        hold="uniform",
        episode_timeout_s=600,
        actuator_model="measured_mirrored",  # the S3 v6 plant
        is_delay_always_enabled=True,
    )
    stack, (driver,), _ = _load_drivers(config)
    lower, upper = (tuple(map(float, bounds)) for bounds in driver.command_range)

    def sprint(speed_m_s: float, seed: int) -> dict[str, NDArray]:
        script = SprintScript(
            target_speed_m_s=speed_m_s,
            duration_s=plan.duration_s,
            command_lower=lower,
            command_upper=upper,
        )
        hooks = SprintHooks(script)
        runner = EpisodeRunner(
            stack,
            [driver],
            replace(config, duration_s=plan.duration_s + 1),
            TraceOnlyRecording(0),
            hooks=hooks,
        )
        # Flat, nominal S3 world (grip 0.8, nominal delays), no scripted push or seam.
        world_values = parameters(
            Cell(test="SPRINT", axis="speed", speed_m_s=speed_m_s), seed, WorldOptions()
        )
        try:
            runner.run(seed, world_values, lambda: "sprint")
        finally:
            runner.restore()
        return hooks.trace()

    return sprint


def main() -> None:
    """Record the sprints of one driver folder."""
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--scripts", type=Path, required=True)
    parser.add_argument("--policy-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--speeds", type=speed_list, default=SprintPlan().speeds_m_s)
    parser.add_argument("--runs", type=int, default=SprintPlan().runs_per_speed)
    parser.add_argument("--duration-s", type=float, default=SprintPlan().duration_s)
    args = parser.parse_args()
    plan = SprintPlan(speeds_m_s=args.speeds, runs_per_speed=args.runs, duration_s=args.duration_s)
    index = record_sprints(plan, collection_sprint(args.scripts, args.policy_dir, plan), args.out)
    print(f"{len(index)} runs, {sum(run['fell'] for run in index)} fell -> {args.out}")


if __name__ == "__main__":
    main()
