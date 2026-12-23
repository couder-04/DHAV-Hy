"""Build the S3 priority queue, node shards and pilot selection."""

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from hashlib import sha256

from deep.s3.harness.command_wrapper import out_of_range
from deep.s3.harness.grid import (
    DEFAULT_GRID_SPEEDS,
    FLAGSHIP,
    Cell,
    GridSpeeds,
    grip_speed_lines,
    lines_for_policy,
)

PRIORITIES = tuple(range(1, 7))


@dataclass(frozen=True)
class PolicyRange:
    """Declared bounds for vx, vy and yaw, in m/s, m/s and rad/s."""

    lower: tuple[float, ...]
    upper: tuple[float, ...]

    def allows(self, cell: Cell) -> bool:
        """Return whether the stick can execute the cell as prescribed."""
        return not out_of_range(cell, self.lower, self.upper)


@dataclass(frozen=True)
class WorkLine:
    """One ordered sweep assigned to a priority and a policy."""

    priority: int
    policy: str
    cells: tuple[Cell, ...]

    def record(self) -> dict:
        """Return the line as a dict; unset D109 cell fields are left out (v6 layout)."""
        return {
            "priority": self.priority,
            "policy": self.policy,
            "cells": [cell.record() for cell in self.cells],
        }

    @property
    def identifier(self) -> str:
        """Return the stable row identity for this particular axis line."""
        payload = ":".join(cell.identifier for cell in self.cells)
        return sha256(f"{self.policy}:{self.priority}:{payload}".encode()).hexdigest()[:24]

    @property
    def shard_key(self) -> str:
        """Keep intersecting grip and speed lines on one node within a priority."""
        first = self.cells[0]
        if first.test == "T1" and first.axis in {"grip", "slope_deg"}:
            speed = first.speed_m_s if first.axis == "slope_deg" else ""
            return f"{self.policy}:T1:{first.axis}:{first.delay_level}:{speed}"
        return self.identifier


def _priority(policy: str, cell: Cell) -> int:
    if cell.test.startswith("T8"):
        return 5
    if policy == FLAGSHIP:
        return 1
    if cell.delay_level == "zero":
        return 4
    if cell.test == "T2" or (cell.test == "T1" and cell.axis == "grip"):
        return 2
    return 3


def priority_queue(
    policy_names: Sequence[str], speeds: GridSpeeds = DEFAULT_GRID_SPEEDS
) -> list[WorkLine]:
    """Build the priority queue with aligned longitudinal and transverse grip lines."""
    queue = []
    for policy in policy_names:
        lines = lines_for_policy(policy, speeds)
        for cells in lines + grip_speed_lines(lines):
            priority = _priority(policy, cells[0])
            # A T1 grip line at one fixed speed is P3; the transposed speed line at
            # one grip stays P2. (v6 told them apart by length 6 vs 4, which a
            # six-value speed set would break.)
            is_fixed_speed = len({cell.speed_m_s for cell in cells}) == 1
            if priority == 2 and cells[0].test == "T1" and is_fixed_speed:
                priority = 3
            queue.append(WorkLine(priority, policy, cells))
    queue.sort(key=lambda line: line.priority)
    # P6 can only add seeds to a second neighbour identified by its main sweep.
    return queue + [replace(line, priority=6) for line in queue]


def plan_sha256(queue: Sequence[WorkLine], settings: dict) -> str:
    """Fingerprint the complete plan and the settings that affect episode values."""
    payload = {"lines": [line.record() for line in queue], "settings": settings}
    return sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def node_lines(
    queue: Sequence[WorkLine], priority: int, nodes: Sequence[str], node: str
) -> list[WorkLine]:
    """Return the deterministic shard for a node in one stage."""
    return [
        line
        for line in queue
        if line.priority == priority
        and nodes[int.from_bytes(sha256(line.shard_key.encode()).digest()[:4]) % len(nodes)] == node
    ]


def pilot_cells(
    queue: Sequence[WorkLine],
    ranges: Mapping[str, PolicyRange],
    other_policy_count: int = 10,
) -> list[tuple[str, Cell]]:
    """Include all P1 cells and up to ten executable cells per remaining policy."""
    cells_by_policy: dict[str, dict[str, Cell]] = {policy: {} for policy in ranges}
    for line in queue:
        if line.priority == 6 or (line.policy == FLAGSHIP and line.priority != 1):
            continue
        for cell in line.cells:
            cells_by_policy[line.policy][cell.identifier] = cell
    selected = []
    for policy, by_id in cells_by_policy.items():
        cells = list(by_id.values())
        if policy != FLAGSHIP:
            eligible = [cell for cell in cells if ranges[policy].allows(cell)]
            count = min(other_policy_count, len(eligible))
            if count:
                cells = [eligible[index * len(eligible) // count] for index in range(count)]
            else:
                cells = []
        selected.extend((policy, cell) for cell in cells)
    return selected


def estimated_tier_sizes(
    queue: Sequence[WorkLine], ranges: Mapping[str, PolicyRange]
) -> dict[str, dict]:
    """Count coarse plus confirmation work before adaptive stopping or pruning."""
    estimates = {}
    for name, last_priority in (("A", 3), ("B", 4), ("C", 5)):
        coarse = set()
        confirm = set()
        for line in queue:
            if line.priority > last_priority:
                continue
            cells = [cell for cell in line.cells if ranges[line.policy].allows(cell)]
            coarse.update((line.policy, cell.identifier) for cell in cells)
            confirm.update((line.policy, cell.identifier) for cell in cells[-2:])
        estimates[name] = {
            "coarse_cells": len(coarse),
            "confirmation_cells": len(confirm),
            "estimated_episodes": 3 * len(coarse) + 27 * len(confirm),
        }
    return estimates


def estimated_stage_hours(
    queue: Sequence[WorkLine],
    ranges: Mapping[str, PolicyRange],
    nodes: Sequence[str],
    workers: int,
    worker_seconds_per_episode: float,
) -> list[float]:
    """Estimate each priority wall time from the slowest static node shard."""
    screened: set[tuple[str, str]] = set()
    confirmed: set[tuple[str, str]] = set()
    hours = []
    for priority in PRIORITIES[:5]:
        longest_s = 0.0
        for node in nodes:
            lines = [
                [
                    (line.policy, cell.identifier)
                    for cell in line.cells
                    if ranges[line.policy].allows(cell)
                ]
                for line in node_lines(queue, priority, nodes, node)
            ]
            active = min(workers, sum(bool(line) for line in lines))
            if not active:
                continue
            coarse = {cell for line in lines for cell in line}
            confirm = {cell for line in lines for cell in line[-2:]}
            episodes = 3 * len(coarse - screened) + 27 * len(confirm - confirmed)
            screened.update(coarse)
            confirmed.update(confirm)
            longest_s = max(longest_s, worker_seconds_per_episode * episodes / active)
        hours.append(longest_s / 3600)
    return hours
