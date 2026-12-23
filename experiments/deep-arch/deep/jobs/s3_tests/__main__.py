"""Run one PBS node's share of the S3 harness."""

import math
import os
import re
from argparse import ArgumentParser, Namespace
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from multiprocessing import get_context
from pathlib import Path
from time import time

from deep.jobs.s3_tests.episodes import Episodes, RunLimits
from deep.jobs.s3_tests.pilot import run_pilot, write_report
from deep.jobs.s3_tests.planner import plan_sha256, priority_queue
from deep.jobs.s3_tests.run_flags import add_harness_flags, harness_options, last_priority
from deep.jobs.s3_tests.runtime import PolicyRuntime, RuntimeSettings, warm_worker
from deep.jobs.s3_tests.stages import AllCellsStages, Node, Stages
from deep.jobs.s3_tests.storage import EpisodeStore, read_json, write_json
from deep.s3.edges import EdgeOptions
from deep.s3.harness.episode import EpisodeResult
from deep.s3.harness.grid import Cell
from deep.s3.harness.world_setup import WorldOptions


def _arguments() -> Namespace:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="shared run directory")
    parser.add_argument("--scripts", type=Path, required=True, help="organiser evaluator scripts")
    parser.add_argument("--policies-dir", type=Path, required=True, help="unpacked pinned exports")
    parser.add_argument("--manifest", type=Path, default=Path("deep/s3/policies.json"))
    parser.add_argument("--code-hash-file", type=Path, required=True)
    parser.add_argument(
        "--nodes-file", type=Path, required=True, help="ordered allocated hosts, one per line"
    )
    parser.add_argument("--node", required=True, help="this node's name in the allocated list")
    parser.add_argument("--job-tag", required=True, help="unique PBS allocation identifier")
    parser.add_argument("--workers", type=int, required=True, help="allocated cores minus two")
    parser.add_argument(
        "--budget-hours", type=float, required=True, help="shared wall-clock budget"
    )
    parser.add_argument(
        "--started-at-s", type=float, default=None, help="shared Unix launch timestamp"
    )
    parser.add_argument(
        "--expected-wall-s", type=float, default=10.0, help="expected wall seconds per episode"
    )
    parser.add_argument(
        "--seed", type=int, default=313, help="base for paired seeds and the pruning audit"
    )
    parser.add_argument("--last-priority", type=int, choices=range(1, 7), default=6)
    parser.add_argument(
        "--pilot", action="store_true", help="benchmark the pilot subset and compare seed traces"
    )
    parser.add_argument("--sensor-noise", choices=("off", "collection", "envsuite"), default="off")
    add_harness_flags(parser)
    args = parser.parse_args()
    if args.workers < 1 or any(
        not math.isfinite(value) or value <= 0
        for value in (args.budget_hours, args.expected_wall_s)
    ):
        parser.error("workers, budget and expected episode duration must be positive and finite")
    if not re.fullmatch(r"[\w.-]+", args.job_tag) or not re.fullmatch(r"[\w.-]+", args.node):
        parser.error("job tag and node must be safe path components")
    return args


def _run(args: Namespace, status_directory: Path, stop_file: Path) -> int:
    nodes = tuple(args.nodes_file.read_text().split())
    if not nodes or len(set(nodes)) != len(nodes) or args.node not in nodes:
        raise ValueError("PBS node list must contain unique names and include this node")
    if args.pilot and len(nodes) != 1:
        raise ValueError("pilot requires exactly one node")
    code_hash = args.code_hash_file.read_text().strip()
    if not re.fullmatch(r"[0-9a-f]{64}", code_hash):
        raise ValueError("CODE_HASH must contain the SHA-256 of the synced tree")
    settings = RuntimeSettings(
        args.scripts,
        args.policies_dir,
        args.manifest,
        args.out,
        f"{args.job_tag}_{args.node}_{os.getpid()}",
        args.expected_wall_s * 5,
        world=WorldOptions(sensor_noise=args.sensor_noise),
        harness=harness_options(args),
    )
    runtime = PolicyRuntime(settings, code_hash)
    queue = priority_queue(list(runtime.ranges), settings.harness.speeds)
    options = EdgeOptions(audit_seed=args.seed)
    plan_settings = {
        "code_hash": code_hash,
        "policies": runtime.policies,
        "actuator": runtime.provenance["actuator"],
        "actuator_version": runtime.provenance["actuator_version"],
        "seed": args.seed,
        "edge": asdict(options),
        "timing": asdict(settings.timing),
        # Preserve the plan's existing collection-error flag and hash the mode separately.
        "world": asdict(settings.world)
        | {"sensor_noise": settings.world.sensor_noise == "collection"},
        "sensor_noise": settings.world.sensor_noise,
        "simulator": runtime.simulator_sources,
    } | settings.harness.plan_entries()
    digest = plan_sha256(queue, plan_settings)
    manifest_path = args.out / "plan.json"
    plan = {"cell_plan_sha256": digest, **plan_settings, "lines": [line.record() for line in queue]}
    try:
        write_json(manifest_path, plan, exclusive=True)
    except FileExistsError as error:
        if read_json(manifest_path)["cell_plan_sha256"] != digest:
            raise ValueError(
                f"run directory already holds a different cell plan: {manifest_path}"
            ) from error
    limits = RunLimits(
        (args.started_at_s or time()) + args.budget_hours * 3600,
        args.seed,
        settings.timeout_s,
        settings.world.sensor_noise,
    )
    with ProcessPoolExecutor(
        args.workers, mp_context=get_context("fork"), initializer=_init_worker, initargs=(runtime,)
    ) as pool:
        pool.submit(warm_worker).result()
        store = EpisodeStore(args.out, digest)
        episodes = Episodes(
            store,
            runtime.policies,
            lambda policy, cell, seed: pool.submit(_episode, policy, cell, seed).result(),
            limits,
            stop_file,
        )
        node = Node(args.node, nodes, status_directory, args.workers)
        stages_type = AllCellsStages if settings.harness.is_all_cells else Stages
        stages = stages_type(episodes, node, runtime.ranges, options)
        monitor = stages.start_monitor()
        try:
            if args.pilot:
                report = run_pilot(
                    episodes,
                    queue,
                    runtime.ranges,
                    runtime.geometry,
                    args.workers,
                )
                return int(report["status"] != "pass" or stop_file.exists())
            if stages.run(queue, last_priority(args, args.last_priority)):
                return 0
            if not stop_file.exists():
                (status_directory / f"{args.node}.incomplete").touch()
            return 1
        finally:
            stages.finished.set()
            monitor.join()


class _Worker:
    runtime: PolicyRuntime


def _init_worker(runtime: PolicyRuntime) -> None:
    _Worker.runtime = runtime


def _episode(policy: str, cell: Cell, seed: int) -> EpisodeResult:
    return _Worker.runtime.episode(policy, cell, seed)


def main() -> int:
    """Start one node, preserving diagnostic reports on failure."""
    args = _arguments()
    status_directory = args.out / "jobs" / args.job_tag
    status_directory.mkdir(parents=True, exist_ok=True)
    stop_file = status_directory / "STOP.json"
    try:
        # A resume uses a new allocation tag and verifies persisted work.
        (status_directory / f"{args.node}.started").touch(exist_ok=False)
        return _run(args, status_directory, stop_file)
    except Exception as error:
        reason = f"{type(error).__name__}: {error}"
        write_json(stop_file, {"node": args.node, "reason": reason})
        if args.pilot:
            write_report(
                args.out,
                {
                    "status": "failed",
                    "eligible": 0,
                    "completed": 0,
                    "out_of_range": 0,
                    "exceptions": 1,
                    "sensor_noise": args.sensor_noise,
                    "failures": [reason],
                    "episodes_per_minute": 0,
                    "simulated_seconds_per_hour": 0,
                    "tiers": {},
                    "policies": {},
                    "geometry": {},
                },
            )
        raise


if __name__ == "__main__":
    raise SystemExit(main())
