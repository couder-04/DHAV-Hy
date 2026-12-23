"""Command line of the S2 round 2 node job (param/s2_round2.sbatch calls it).

usage: python -m deep.jobs.round2 --pack DIR --split split.json --out DIR [--devices cuda:0,cuda:1]
           [--walltime-end-s EPOCH] [--collect-python PY --collect-scripts DIR --collect-drivers A,B
           --collect-out DIR] [--collect-root DIR --reference-dir DIR] [--smoke-only] [--dry]
"""

import argparse
import json
import os
import signal
import sys
import time
from pathlib import Path
from types import FrameType

from deep.jobs.round2.job import Round2Job
from deep.jobs.round2.settings import (
    RAM_CEILING_SHARE,
    CollectionSettings,
    FillSettings,
    JobSettings,
    SmokeSettings,
)

# The round 3 data (brief A.3) with the s2_32k collection's settings (collect.json of 5399).
ROUND3_FLAGS = (
    "--duration",
    "12",
    "--cmd-mode",
    "driver",
    "--hold",
    "exponential",
    "--nominal-share",
    "0.2",
    "--soil-share",
    "0.5",
    "--errors-share",
    "0.5",
    "--drop-share",
    "0.5",
    "--budget",
    "16",
    "--delays-always",
    "--actuator",
    "measured",
    "--matched-worlds",
    "3",
    "--exciting-segments",
    "--record-fall-context",
    "--action-noise-ou",
    "--carry-robot-values",
)


def parse(argv: list[str] | None) -> argparse.Namespace:
    """Return the parsed command line."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    for name in ("--pack", "--split", "--out"):
        parser.add_argument(name, required=True, type=Path)
    parser.add_argument("--devices", default="cuda:0,cuda:1")
    parser.add_argument("--walltime-end-s", type=float, default=time.time() + 7 * 24 * 3600)
    parser.add_argument("--cpus", type=int, default=len(os.sched_getaffinity(0)))
    parser.add_argument("--collect-python", default="")
    parser.add_argument("--collect-scripts", default="")
    parser.add_argument("--collect-drivers", default="")
    parser.add_argument("--collect-out", type=Path, default=None)
    parser.add_argument("--collect-episodes", type=int, default=0, help="0 = until training ends")
    parser.add_argument("--patch-changes", type=int, default=None, help="unset = today's rule")
    parser.add_argument("--ram-ceiling", type=float, default=RAM_CEILING_SHARE)
    parser.add_argument("--collect-root", type=Path, default=None, help="s2_collect_* folders")
    parser.add_argument("--reference-dir", type=Path, default=None, help="design CSVs + split")
    parser.add_argument("--fill-items", default=",".join(FillSettings().items))
    parser.add_argument("--runs", default="", help="comma list of main run names (default all)")
    parser.add_argument("--smoke-updates", type=int, default=SmokeSettings().updates)
    parser.add_argument("--max-runs-per-gpu", type=int, default=SmokeSettings().max_runs_per_gpu)
    parser.add_argument("--probe-counts", default="", help="runs per GPU to measure, e.g. 3,4,5")
    parser.add_argument("--redo-smoke", action="store_true", help="measure the packing again")
    parser.add_argument(
        "--packing-rule",
        choices=("throughput", "speed_floor"),
        default=SmokeSettings().packing_rule,
    )
    parser.add_argument("--config-overrides", default="{}", help="JSON merged into every config")
    parser.add_argument("--smoke-only", action="store_true")
    parser.add_argument("--dry", action="store_true", help="CPU plumbing test on tiny data")
    return parser.parse_args(argv)


def collection_settings(arguments: argparse.Namespace) -> CollectionSettings:
    """Return the collection settings; off unless python, scripts and drivers are all set."""
    inputs = (arguments.collect_python, arguments.collect_scripts, arguments.collect_drivers)
    if not all(inputs) or arguments.collect_out is None:
        return CollectionSettings(ram_ceiling_share=arguments.ram_ceiling)
    prefix = [
        arguments.collect_python,
        "-m",
        "deep.data.collect",
        "--scripts",
        arguments.collect_scripts,
        "--drivers",
        arguments.collect_drivers,
        *ROUND3_FLAGS,
    ]
    if arguments.patch_changes is not None:
        prefix += ["--patch-changes", str(arguments.patch_changes)]
    return CollectionSettings(
        tuple(prefix),
        arguments.collect_out,
        target_episodes=arguments.collect_episodes,
        ram_ceiling_share=arguments.ram_ceiling,
    )


def settings_from(arguments: argparse.Namespace) -> JobSettings:
    """Return the job settings from the command line."""
    arguments.out.mkdir(parents=True, exist_ok=True)
    smoke = SmokeSettings(
        arguments.smoke_updates,
        max(1, arguments.smoke_updates // 6) if arguments.dry else SmokeSettings().log_every,
        arguments.max_runs_per_gpu,
        arguments.packing_rule,
        tuple(int(count) for count in arguments.probe_counts.split(",") if count),
        arguments.redo_smoke,
    )
    return JobSettings(
        pack=arguments.pack.resolve(),
        split=arguments.split.resolve(),
        out=arguments.out.resolve(),
        devices=tuple(arguments.devices.split(",")),
        cpu_count=arguments.cpus,
        walltime_end_s=arguments.walltime_end_s,
        python=sys.executable,
        reference_dir=arguments.reference_dir,
        collect_root=arguments.collect_root,
        smoke=smoke,
        collection=collection_settings(arguments),
        fill=FillSettings(tuple(item for item in arguments.fill_items.split(",") if item)),
        is_dry=arguments.dry,
        smoke_only=arguments.smoke_only,
        run_names=tuple(name for name in arguments.runs.split(",") if name),
        config_overrides=json.loads(arguments.config_overrides),
    )


def main(argv: list[str] | None = None) -> int:
    """Run the job; SIGTERM (the walltime trap) ends the runs and the collection first."""
    job = Round2Job(settings_from(parse(argv)))

    def on_term(signal_number: int, frame: FrameType | None) -> None:
        job.log.write("job", "terminated", signal=signal_number)
        job.pool.terminate()
        job.collection.stop()
        raise SystemExit(128 + signal_number)

    signal.signal(signal.SIGTERM, on_term)
    return job.run()


if __name__ == "__main__":
    sys.exit(main())
