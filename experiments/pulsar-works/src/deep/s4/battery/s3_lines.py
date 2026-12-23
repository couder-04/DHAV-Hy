"""Reuse the S3 push, stop and grip lines in the battery, and read S3 line JSONs.

The outcome words follow the design analysis of the S3 v6 run
(``design/experiments/s3_garuda_v6_2026-11-30/analysis_design_2026-11-30.py``):
"edge", "all_pass", "fails_first", "not_reached", "out_of_range", "no_edge".
"""

import json
from collections import Counter
from collections.abc import Callable, Iterable
from pathlib import Path

from deep.s3.edges import AllCellsEdgeSearch, EdgeOptions, EpisodeCheck, all_easier_pass_index
from deep.s3.harness.grid import DEFAULT_GRID_SPEEDS, Cell, GridSpeeds, lines_for_policy

# Battery line kind -> (S3 test, S3 axis or None for every axis of that test).
BATTERY_LINE_KINDS = {"push": ("T8b", None), "stop": ("T2", None), "grip": ("T1", "grip")}
LINE_OUTCOMES = ("edge", "all_pass", "fails_first", "not_reached", "out_of_range", "no_edge")


def battery_lines(
    policy_name: str, speeds: GridSpeeds = DEFAULT_GRID_SPEEDS
) -> list[tuple[str, tuple[Cell, ...]]]:
    """Return (kind, line) for the S3 push (T8b), stop (T2) and grip (T1 grip) lines."""
    selected = []
    for line in lines_for_policy(policy_name, speeds):
        for kind, (test, axis) in BATTERY_LINE_KINDS.items():
            if line[0].test == test and (axis is None or line[0].axis == axis):
                selected.append((kind, line))
    return selected


def line_label(line: tuple[Cell, ...]) -> str:
    """Return a short readable name of a line's fixed settings."""
    first = line[0]
    parts = [f"{first.speed_m_s} m/s", f"delay {first.delay_level}"]
    if first.test != "T1":
        parts.append(f"grip {first.grip}")
    if first.push_direction:
        parts.append(first.push_direction)
    return ", ".join(parts)


def run_line(
    kind: str,
    line: tuple[Cell, ...],
    check: EpisodeCheck,
    in_range: Callable[[Cell], bool],
    seed_count: int,
) -> dict:
    """Run every in-range cell of one line on ``seed_count`` seeds (S3 all-cells, D95 edge)."""
    search = AllCellsEdgeSearch(line, check, in_range, EdgeOptions(confirmation_seeds=seed_count))
    search.coarse_screen()
    report = search.report(search.confirm())
    return {"kind": kind, "test": line[0].test, "line_label": line_label(line)} | json.loads(
        json.dumps(report)
    )


def cell_states(line: dict) -> list[str]:
    """Return each cell's best known state: confirmation over coarse, "-" when never run."""
    coarse, confirmation = line.get("coarse", {}), line.get("confirmation", {})
    return [
        confirmation.get(str(index)) or coarse.get(str(index), "-")
        for index in range(len(line["cell_ids"]))
    ]


def line_outcome(line: dict) -> str:
    """Return the one-word outcome of a line (same meaning as the v6 design analysis)."""
    states = cell_states(line)
    in_range = [state for state in states if state != "out_of_range"]
    if not in_range:
        return "out_of_range"
    if line.get("edge_cell_id") is None:
        if "fail" in in_range:
            return "fails_first"
        if "not_reached" in in_range:
            return "not_reached"
        return "all_pass" if "pass" in in_range else "no_edge"
    hardest_in_range = max(index for index, state in enumerate(states) if state != "out_of_range")
    edge_index = line["cell_ids"].index(line["edge_cell_id"])
    return "all_pass" if edge_index == hardest_in_range and "fail" not in states else "edge"


def d95_edge_index(line: dict) -> int | None:
    """Return the D95 edge (hardest cell with every easier in-range cell passing)."""
    states = cell_states(line)
    outcomes = dict(enumerate(states))
    out_of_range = {index for index, state in outcomes.items() if state == "out_of_range"}
    return all_easier_pass_index(outcomes, len(states), out_of_range)


def summarize_lines(lines: Iterable[dict], policy: str) -> dict:
    """Return outcome and cell-state counts of one policy's lines, P1-P5 (P6 has no cells)."""
    selected = [line for line in lines if line.get("policy") == policy and "coarse" in line]
    return {
        "policy": policy,
        "line_count": len(selected),
        "outcomes": {
            outcome: sum(line_outcome(line) == outcome for line in selected)
            for outcome in LINE_OUTCOMES
        },
        "cell_states": dict(
            sorted(Counter(state for line in selected for state in cell_states(line)).items())
        ),
    }


def read_line_folder(folder: Path) -> list[dict]:
    """Read every ``P*/*.json`` line of an S3 run's ``lines`` folder."""
    lines = []
    for path in sorted(folder.glob("P*/*.json")):
        with path.open(encoding="utf-8") as stream:
            lines.append(json.load(stream))
    return lines
