"""Estimate the size of an all-cells S3 plan from a previous run's episode rate.

Usage::

    python -m deep.jobs.s3_tests.estimate <previous run folder> --workers 94
        --speeds 2,4,6,8,9,10 --brake-speeds 4,6,8,9,10 [--policy dark_c787840]

Policies and their declared command ranges come from the previous run's
plan.json (in the manifest order of ``deep/s3/policies.json`` where known);
an extra ``--policy`` without a recorded range is counted with every cell in
range (an upper bound).
"""

import json
from argparse import ArgumentParser
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from deep.jobs.s3_tests.planner import PolicyRange, WorkLine, priority_queue
from deep.jobs.s3_tests.run_flags import speed_list
from deep.s3.harness.grid import DEFAULT_GRID_SPEEDS, GridSpeeds

OPEN_RANGE = PolicyRange((-1e9, -1e9, -1e9), (1e9, 1e9, 1e9))


@dataclass(frozen=True)
class PlanEstimate:
    """Upper-bound size of an all-cells plan (priorities 1-5)."""

    cells: int
    episodes_upper_bound: int
    core_hours_upper_bound: float
    cells_per_priority: dict[int, int]


def run_core_seconds_per_episode(run_folder: Path, workers_per_node: int) -> float:
    """Return core seconds per episode attempt from a run's ``node_*.json`` files.

    Each node file holds ``attempts`` and ``elapsed_s``; a node's cores are
    ``workers_per_node`` (allocated cores minus two in v6).
    """
    core_s, attempts = 0.0, 0
    for path in sorted(run_folder.glob("node_*.json")):
        with path.open(encoding="utf-8") as node_file:
            node = json.load(node_file)
        core_s += float(node["elapsed_s"]) * workers_per_node
        attempts += int(node["attempts"])
    if attempts == 0:
        raise ValueError(f"no attempts recorded in {run_folder}/node_*.json")
    return core_s / attempts


def estimate_all_cells(
    queue: Sequence[WorkLine],
    ranges: Mapping[str, PolicyRange],
    confirmation_seeds: int,
    core_seconds_per_episode: float,
) -> PlanEstimate:
    """Count distinct in-range (policy, cell) pairs of P1-P5, each at the full seed count.

    A failing cell stops at its first non-pass seed, so the episode count is
    an upper bound.
    """
    seen: set[tuple[str, str]] = set()
    per_priority: dict[int, int] = {}
    for line in queue:
        if line.priority > 5:
            continue
        for cell in line.cells:
            key = (line.policy, cell.identifier)
            if key in seen or not ranges.get(line.policy, OPEN_RANGE).allows(cell):
                continue
            seen.add(key)
            per_priority[line.priority] = per_priority.get(line.priority, 0) + 1
    episodes = len(seen) * confirmation_seeds
    return PlanEstimate(
        len(seen), episodes, episodes * core_seconds_per_episode / 3600, per_priority
    )


def plan_ranges(plan: dict, manifest_names: Sequence[str]) -> dict[str, PolicyRange]:
    """Read declared ranges from a plan.json, in manifest order where listed."""
    names = [name for name in manifest_names if name in plan["policies"]]
    names += sorted(set(plan["policies"]) - set(names))
    return {
        name: PolicyRange(
            tuple(plan["policies"][name]["contract"]["command_lower"]),
            tuple(plan["policies"][name]["contract"]["command_upper"]),
        )
        for name in names
    }


def main() -> None:
    """Print cells, episodes and core-hours for an all-cells plan."""
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("run_folder", type=Path, help="previous run (plan.json, node_*.json)")
    parser.add_argument("--workers", type=int, required=True, help="workers per node in that run")
    parser.add_argument("--manifest", type=Path, default=Path("deep/s3/policies.json"))
    parser.add_argument("--policy", action="append", default=[], help="extra policy name")
    parser.add_argument("--speeds", type=speed_list, default=DEFAULT_GRID_SPEEDS.shared_m_s)
    parser.add_argument("--brake-speeds", type=speed_list, default=DEFAULT_GRID_SPEEDS.brake_m_s)
    parser.add_argument("--confirmation-seeds", type=int, default=30)
    parser.add_argument(
        "--core-seconds-per-episode",
        type=float,
        default=None,
        help="override the rate (node_*.json hold only the last job, idle tail included)",
    )
    args = parser.parse_args()
    with (args.run_folder / "plan.json").open(encoding="utf-8") as plan_file:
        plan = json.load(plan_file)
    with args.manifest.open(encoding="utf-8") as manifest_file:
        manifest_names = [entry["name"] for entry in json.load(manifest_file)["drivers"]]
    ranges = plan_ranges(plan, manifest_names)
    names = list(ranges) + [name for name in args.policy if name not in ranges]
    speeds = GridSpeeds(shared_m_s=args.speeds, brake_m_s=args.brake_speeds)
    rate_s = args.core_seconds_per_episode or run_core_seconds_per_episode(
        args.run_folder, args.workers
    )
    estimate = estimate_all_cells(
        priority_queue(names, speeds), ranges, args.confirmation_seeds, rate_s
    )
    print(f"policies: {len(names)} ({', '.join(names)})")
    print(f"core seconds per episode (previous run): {rate_s:.1f}")
    per_priority = dict(sorted(estimate.cells_per_priority.items()))
    seeds = args.confirmation_seeds
    print(f"cells: {estimate.cells}  per priority: {per_priority}")
    print(f"episodes (upper bound, cells x {seeds}): {estimate.episodes_upper_bound}")
    print(f"core-hours (upper bound): {estimate.core_hours_upper_bound:.0f}")


if __name__ == "__main__":
    main()
