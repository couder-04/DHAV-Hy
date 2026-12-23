"""Round 3 settings, CPU partitions, and command-line parsing."""

import argparse
import json
import math
import os
import sys
import time
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

from deep.experiments import round3, round4
from deep.experiments.round4_old_data import (
    OldDataOptions,
    old_data_cohort_configs,
    old_data_configs,
)
from deep.jobs.round2.job import merged
from deep.jobs.round2.settings import JobSettings as Round2Settings

REPORT_CORES = 8
# 80 GB A100 / ~12 GB per run (round 3 W2 probe peak 11.9 GB, REPORTS 29 Nov) = 6 runs per GPU
ROUND4_RUNS_PER_GPU = 6
ROUND4_GPU_MEMORY_GB = 80.0  # rpgpu009 / rpgpu015: A100 80 GB
WALLTIME_MARGIN_S = 900
DRY_OVERRIDES = {
    "guesses": ["vx", "height", "payload", "stickiness"],
    "train": {"updates": 4, "log_every": 1, "fit_subset": 4, "pred_batch": 2},
}


@dataclass(frozen=True)
class AdmissionOptions:
    """Round 4 admission before and after the first measured run.

    ``unmeasured``: "one_on_node" (old: one run alone until measured) or
    "one_per_gpu" (user, 1 Dec: both GPUs train at once). ``measure_after_updates``:
    a run counts as measured once its metrics log reaches this update (0 = first row).
    """

    unmeasured: str = "one_on_node"
    measure_after_updates: int = 0


@dataclass(frozen=True)
class JobSettings:
    """Shared round 2 worker settings and the round 3 admission inputs."""

    workers: Round2Settings
    expected_counts: dict
    training_cores: tuple[int, ...]
    report_cores: tuple[int, ...]
    plan: str = "round3"
    part: str | None = None
    round4_values: dict = field(default_factory=dict)
    data_source: str | None = None
    runs_per_gpu: int = 1
    gpu_memory_gb: float = 80.0
    speed_probe: str = "off"
    data_generation: str = "new"
    old_data: OldDataOptions = OldDataOptions()
    admission: AdmissionOptions = AdmissionOptions()

    def selects(self, run_name: str) -> bool:
        """Return whether this submission selects a Step 1 run."""
        return not self.workers.run_names or run_name in self.workers.run_names


def affinity_command(cores: tuple[int, ...], command: list[str]) -> list[str]:
    """Pin a child to part of the inherited Slurm CPU affinity mask."""
    return ["taskset", "-c", ",".join(map(str, cores)), *command] if cores else command


def parse(argv: list[str] | None) -> argparse.Namespace:
    """Parse the round 3 CLI, with both gates mandatory under --runs."""
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("--pack", "--split", "--out"):
        parser.add_argument(name, required=True, type=Path)
    parser.add_argument("--devices", help="Comma-separated CUDA devices")
    parser.add_argument("--walltime-end-s", type=float, default=time.time() + 24 * 3600)
    parser.add_argument("--expected-counts", type=json.loads, default="{}")
    parser.add_argument("--runs", default="", help="Comma-separated Step 1 run names")
    parser.add_argument("--dry", action="store_true", help="Run the job on a tiny CPU pack")
    parser.add_argument("--config-overrides", type=json.loads, default="{}")
    add_plan_arguments(parser)
    arguments = parser.parse_args(argv)
    if arguments.plan == "round4":
        known = round4_run_names(parser, arguments)
        arguments.part_runs = tuple(sorted(known))
    else:
        if arguments.part or arguments.data_source or arguments.round4_values:
            parser.error("--part, --data-source and --round4-values need --plan round4")
        known = {config["name"] for config in round3.step0_configs() + round3.step1_configs(True)}
    names = tuple(filter(None, arguments.runs.split(",")))
    if unknown := sorted(set(names) - known):
        parser.error(f"unknown run names: {unknown}")
    if not all(
        isinstance(value, dict) for value in (arguments.expected_counts, arguments.config_overrides)
    ):
        parser.error("--expected-counts and --config-overrides must be JSON objects")
    if not math.isfinite(arguments.walltime_end_s):
        parser.error("--walltime-end-s must be finite")
    if not arguments.dry and not arguments.expected_counts:
        parser.error("--expected-counts is required outside --dry")
    return arguments


def add_plan_arguments(parser: argparse.ArgumentParser) -> None:
    """Add the round 4 plan options; their defaults keep round 3 unchanged."""
    parser.add_argument("--plan", choices=("round3", "round4"), default="round3")
    parser.add_argument(
        "--part",
        choices=round4.PARTS,
        help="round 4: all (default: ref + arms), ref (4-0 + K2), arms, or data",
    )
    parser.add_argument(
        "--runs-per-gpu",
        type=int,
        default=ROUND4_RUNS_PER_GPU,
        help="round 4: GPU share 1/k per run (RAM and GPU memory are admitted separately)",
    )
    parser.add_argument(
        "--gpu-memory-gb",
        type=float,
        default=ROUND4_GPU_MEMORY_GB,
        help="round 4: memory of each GPU for the measured GPU admission rule",
    )
    parser.add_argument(
        "--speed-probe",
        choices=("off", "all"),
        default="off",
        help="round 4: opt-in short runs, writing speed_probe.json",
    )
    parser.add_argument(
        "--round4-values",
        type=json.loads,
        default="{}",
        help="round 4: JSON with the measured floors, event weight, and second held-out driver",
    )
    parser.add_argument(
        "--data-source",
        choices=[*sorted(round4.DATA_SOURCE_ARMS), "C4"],
        help="round 4 part data: the arm whose pack --pack/--split are",
    )
    parser.add_argument(
        "--data-generation",
        choices=("new", "old"),
        default="new",
        help="round 4: old = train at once on the round-3 data (round4_old_data.py)",
    )
    parser.add_argument("--old-data-c3", action="store_true", help="old data: switch C3 on")
    parser.add_argument(
        "--unmeasured-admission", choices=("one_on_node", "one_per_gpu"), default="one_per_gpu"
    )
    parser.add_argument("--measure-after-updates", type=int, default=300)


def round4_run_names(parser: argparse.ArgumentParser, arguments: argparse.Namespace) -> set:
    """Check the round 4 inputs and return the run names of the selected part."""
    arguments.part = arguments.part or "all"
    if arguments.measure_after_updates < 0:
        parser.error("--measure-after-updates must be nonnegative")
    if arguments.runs_per_gpu < 1:
        parser.error("--runs-per-gpu must be positive")
    if (arguments.part == "data") != (arguments.data_source is not None):
        parser.error("--data-source is required with --part data and only there")
    if not isinstance(arguments.round4_values, dict):
        parser.error("--round4-values must be a JSON object")
    try:
        values = round4.values_from(
            arguments.round4_values, data_generation=arguments.data_generation
        )
    except (TypeError, ValueError) as error:
        parser.error(str(error))
    if arguments.data_generation == "old":
        options = old_data_options(arguments)
        if arguments.part == "all":
            configs = old_data_configs(values, options)
        elif arguments.part == "data" and arguments.data_source in ("C4", "S2-1", "S2-6"):
            configs = old_data_cohort_configs(values, options, arguments.data_source)
        else:
            parser.error("old-data cohorts use --part data with C4, S2-1 or S2-6")
    else:
        configs = round4.part_configs(values, arguments.part, arguments.data_source)
    return {config["name"] for config in configs}


def pack_has_grip_change_labels(pack: Path) -> bool:
    """Return whether the old-data pack has the offline grip-change labels."""
    manifest_path = pack / "manifest.json"
    if not manifest_path.is_file():
        return False
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    return "grip_change" in manifest.get("offline_labels", {}).get("sets", ()) and set(
        round4.GRIP_CHANGE_GUESSES
    ) <= set(manifest.get("truth_names", ()))


def old_data_options(arguments: argparse.Namespace) -> OldDataOptions:
    """Return the old-data switches: C3 from the flag, S2-2 from the pack's labels."""
    return OldDataOptions(
        is_c3_enabled=arguments.old_data_c3,
        has_grip_change_labels=pack_has_grip_change_labels(arguments.pack),
    )


def _cpu_partitions(is_dry: bool) -> tuple[tuple[int, ...], tuple[int, ...]]:
    cores = tuple(sorted(os.sched_getaffinity(0)))
    if is_dry:
        report_count = min(REPORT_CORES, len(cores) // 2)
        return (cores[:-report_count], cores[-report_count:]) if report_count else (cores, cores)
    if len(cores) <= REPORT_CORES:
        raise ValueError(f"round 3 needs at least {REPORT_CORES + 1} available CPU cores")
    return cores[:-REPORT_CORES], cores[-REPORT_CORES:]


def _overrides(arguments: argparse.Namespace) -> dict[str, Any]:
    overrides = arguments.config_overrides
    if overrides.keys() & {"name", "arch"} or "seed" in overrides.get("train", {}):
        raise ValueError("config overrides must keep each run's name, architecture, and seed")
    return merged(DRY_OVERRIDES, overrides) if arguments.dry else overrides


def settings_from(arguments: argparse.Namespace) -> JobSettings:
    """Resolve paths, device slots, overrides and disjoint CPU masks."""
    training_cores, report_cores = _cpu_partitions(arguments.dry)
    devices = (
        ("cpu", "cpu:1")
        if arguments.dry
        else tuple((arguments.devices or "cuda:0,cuda:1").split(","))
    )
    if not arguments.dry and (len(devices) != 2 or len(set(devices)) != 2):
        raise ValueError("round 3 requires two distinct CUDA devices")
    workers = Round2Settings(
        pack=arguments.pack.resolve(),
        split=arguments.split.resolve(),
        out=arguments.out.resolve(),
        devices=devices,
        cpu_count=len(training_cores) + len(report_cores),
        walltime_end_s=arguments.walltime_end_s,
        python=sys.executable,
    )
    workers = replace(
        workers,
        is_dry=arguments.dry,
        run_names=tuple(filter(None, arguments.runs.split(",")))
        or getattr(arguments, "part_runs", ()),
        config_overrides=_overrides(arguments),
        threads_per_run=1 if arguments.dry else min(2, max(1, len(training_cores) // 6)),
        report_workers=1 if arguments.dry else 2,
    )
    if getattr(arguments, "plan", "round3") == "round3":
        return JobSettings(workers, arguments.expected_counts, training_cores, report_cores)
    return JobSettings(
        workers,
        arguments.expected_counts,
        training_cores,
        report_cores,
        plan=arguments.plan,
        part=arguments.part,
        round4_values=arguments.round4_values,
        data_source=arguments.data_source,
        runs_per_gpu=arguments.runs_per_gpu,
        gpu_memory_gb=arguments.gpu_memory_gb,
        speed_probe=arguments.speed_probe,
        data_generation=arguments.data_generation,
        old_data=old_data_options(arguments),
        admission=AdmissionOptions(arguments.unmeasured_admission, arguments.measure_after_updates),
    )
