"""Settings of the round 4 node chain (COLLECT_FIRST=1 in param/s2_round4.sbatch)."""

import argparse
import json
import time
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class CollectionPart:
    """The new-data collection on its own cores; off without a plan file."""

    plan: Path | None = None
    cores: str = ""  # taskset list; empty = no pinning (CPU tests)
    workers: int = 1
    collector_script: Path | None = None  # a stub collector (CPU tests only)


@dataclass(frozen=True)
class SideGpuWork:
    """Low-priority GPU work started once the first S2 runs are admitted."""

    rescore_runs: tuple[Path, ...] = ()
    rescore_pack: Path | None = None
    rescore_split: Path | None = None
    rescore_prior: Path | None = None
    rescore_device: str = "cuda:0"
    rescore_cores: str = ""
    s4_smoke_script: Path | None = None
    s4_smoke_device: str = "cuda:1"
    s4_smoke_cores: str = ""


@dataclass(frozen=True)
class ChainSettings:
    """Everything the chain reads.

    ``old_dirs``: the round-3 raw collect folders (read-only) that the
    old-data split and pack are rebuilt from. ``old_job_arguments`` /
    ``new_job_arguments``: extra ``deep.jobs.round3`` options of each
    training (the chain adds plan, pack, split, out, values and counts).
    """

    out: Path
    gait_family: Path
    round4_values: dict
    old_dirs: tuple[Path, ...]
    walltime_end_s: float
    is_dry: bool = False
    job_cores: str = ""
    never_heldout: tuple[str, ...] = ()
    old_job_arguments: tuple[str, ...] = ()
    new_job_arguments: tuple[str, ...] = ()
    collection: CollectionPart = CollectionPart()
    side_gpu: SideGpuWork = SideGpuWork()
    admitted_runs_for_side_work: int = 2
    source_split: Path | None = None
    old_label_fix: Path | None = None
    is_controlled_collection: bool = False
    is_data_only: bool = False  # collect -> pack -> split only (CPU box, garuda); no training


def _paths(values: list[str] | None) -> tuple[Path, ...]:
    return tuple(Path(value) for value in values or ())


def parse(argv: list[str] | None) -> ChainSettings:
    """Parse the chain command line (the sbatch script builds it)."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--gait-family", type=Path, required=True)
    parser.add_argument("--round4-values", type=json.loads, required=True)
    parser.add_argument("--old-dirs", nargs="+", required=True)
    parser.add_argument("--source-split", type=Path)
    parser.add_argument("--old-label-fix", type=Path)
    parser.add_argument("--controlled-collection", action="store_true")
    parser.add_argument("--walltime-end-s", type=float, default=time.time() + 24 * 3600)
    parser.add_argument("--dry", action="store_true")
    parser.add_argument("--data-only", action="store_true", help="packs only, no training")
    parser.add_argument("--job-cores", default="")
    parser.add_argument("--never-heldout", nargs="*", default=[])
    parser.add_argument("--old-job-args", type=json.loads, default="[]")
    parser.add_argument("--new-job-args", type=json.loads, default="[]")
    parser.add_argument("--collect-plan", type=Path)
    parser.add_argument("--collect-cores", default="")
    parser.add_argument("--collect-workers", type=int, default=1)
    parser.add_argument("--collector-script", type=Path)
    parser.add_argument("--rescore-runs", nargs="*", default=[])
    parser.add_argument("--rescore-pack", type=Path)
    parser.add_argument("--rescore-split", type=Path)
    parser.add_argument("--rescore-prior", type=Path)
    parser.add_argument("--rescore-device", default="cuda:0")
    parser.add_argument("--rescore-cores", default="")
    parser.add_argument("--s4-smoke-script", type=Path)
    parser.add_argument("--s4-smoke-device", default="cuda:1")
    parser.add_argument("--s4-smoke-cores", default="")
    parser.add_argument("--admitted-runs-for-side-work", type=int, default=2)
    arguments = parser.parse_args(argv)
    if arguments.controlled_collection and arguments.collect_plan is None:
        parser.error("--controlled-collection needs --collect-plan")
    if arguments.rescore_runs and not (arguments.rescore_pack and arguments.rescore_split):
        parser.error("--rescore-runs needs --rescore-pack and --rescore-split")
    return ChainSettings(
        out=arguments.out.resolve(),
        gait_family=arguments.gait_family,
        round4_values=arguments.round4_values,
        old_dirs=_paths(arguments.old_dirs),
        walltime_end_s=arguments.walltime_end_s,
        is_dry=arguments.dry,
        job_cores=arguments.job_cores,
        never_heldout=tuple(arguments.never_heldout),
        old_job_arguments=tuple(arguments.old_job_args),
        new_job_arguments=tuple(arguments.new_job_args),
        collection=CollectionPart(
            arguments.collect_plan,
            arguments.collect_cores,
            arguments.collect_workers,
            arguments.collector_script,
        ),
        side_gpu=SideGpuWork(
            _paths(arguments.rescore_runs),
            arguments.rescore_pack,
            arguments.rescore_split,
            arguments.rescore_prior,
            arguments.rescore_device,
            arguments.rescore_cores,
            arguments.s4_smoke_script,
            arguments.s4_smoke_device,
            arguments.s4_smoke_cores,
        ),
        admitted_runs_for_side_work=arguments.admitted_runs_for_side_work,
        source_split=arguments.source_split,
        old_label_fix=arguments.old_label_fix,
        is_controlled_collection=arguments.controlled_collection,
        is_data_only=arguments.data_only,
    )
