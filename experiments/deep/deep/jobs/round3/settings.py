"""Round 3 settings, CPU partitions, and command-line parsing."""

import argparse
import json
import math
import os
import sys
import time
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from deep.experiments import round3
from deep.jobs.round2.job import merged
from deep.jobs.round2.settings import JobSettings as Round2Settings

REPORT_CORES = 8
WALLTIME_MARGIN_S = 900
DRY_OVERRIDES = {
    "guesses": ["vx", "height", "payload", "stickiness"],
    "train": {"updates": 4, "log_every": 1, "fit_subset": 4, "pred_batch": 2},
}


@dataclass(frozen=True)
class JobSettings:
    """Shared round 2 worker settings and the round 3 admission inputs."""

    workers: Round2Settings
    expected_counts: dict
    training_cores: tuple[int, ...]
    report_cores: tuple[int, ...]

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
    arguments = parser.parse_args(argv)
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
        run_names=tuple(filter(None, arguments.runs.split(","))),
        config_overrides=_overrides(arguments),
        threads_per_run=1 if arguments.dry else min(2, max(1, len(training_cores) // 6)),
        report_workers=1 if arguments.dry else 2,
    )
    return JobSettings(workers, arguments.expected_counts, training_cores, report_cores)
