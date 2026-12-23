"""Plot task dependencies and GPU utilization."""

from __future__ import annotations

import csv
import json
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
from matplotlib.patches import Patch

from deep.s2.plots.style import OKABE_ITO, pyplot, save_figure

if TYPE_CHECKING:
    from deep.jobs.graph.task_model import Task


JOB_STATE_COLORS = {
    "PASS": OKABE_ITO[2],
    "FAIL": OKABE_ITO[3],
    "RUNNING": OKABE_ITO[4],
    "PENDING": "#DDDDDD",
    "BLOCKED": OKABE_ITO[5],
    "MASKED": OKABE_ITO[1],
    "CANCELLED": "#888888",
}


def write_figure_table(rows: Sequence[dict[str, Any]], path: str | Path) -> str:
    """Write a figure's data as CSV and JSON alongside its PNG."""
    stem = Path(path).with_suffix("")
    columns = []
    for row in rows:
        for column in row:
            if column not in columns:
                columns.append(column)
    with open(stem.with_suffix(".csv"), "w", newline="") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    with open(stem.with_suffix(".json"), "w") as json_file:
        json.dump(rows, json_file, indent=1, default=float)
    return str(stem.with_suffix(".csv"))


def _passed_count(state: dict, member_keys: list) -> int:
    return sum(state.get(key) == "PASS" for key in member_keys)


def _task_graph(tasks: Sequence[Task]) -> tuple[list[str], dict[str, list[str]], set]:
    """Group task instances by id and collect (source id, destination id, is_soft) edges."""
    task_ids, members, edges = [], {}, set()
    task_ids_by_key = {task.key: task.id for task in tasks}
    for task in tasks:
        if task.id not in members:
            task_ids.append(task.id)
            members[task.id] = []
        members[task.id].append(task.key)
        for dependency in list(task.needs) + list(task.after):
            if dependency in task_ids_by_key and task_ids_by_key[dependency] != task.id:
                edges.add((task_ids_by_key[dependency], task.id, dependency in task.after))
    return task_ids, members, edges


def _layout_by_depth(task_ids: list[str], edges: set) -> tuple[dict, dict]:
    """Depth = longest dependency chain; each depth is one row, centred on x = 0."""
    depths = {task_id: 0 for task_id in task_ids}
    for _ in range(len(task_ids)):
        for source_id, destination_id, _is_soft in edges:
            depths[destination_id] = max(depths[destination_id], depths[source_id] + 1)
    layers = {}
    for task_id in task_ids:
        layers.setdefault(depths[task_id], []).append(task_id)
    positions = {}
    for depth, row in layers.items():
        for index, task_id in enumerate(row):
            positions[task_id] = (index - (len(row) - 1) / 2, -depth)
    return layers, positions


def _group_states(
    task_ids: list[str], members: dict[str, list[str]], state: dict[str, str]
) -> tuple[dict[str, str], list[dict]]:
    """One status per task id (FAIL > RUNNING > all PASS > most common) and its table rows."""
    group_state, rows = {}, []
    for task_id in task_ids:
        states = [state.get(key, "PENDING") for key in members[task_id]]
        passed_count = states.count("PASS")
        if "FAIL" in states:
            status = "FAIL"
        elif "RUNNING" in states:
            status = "RUNNING"
        elif passed_count == len(states):
            status = "PASS"
        else:
            status = max(set(states), key=states.count)
        group_state[task_id] = status
        rows.append(
            {
                "id": task_id,
                "state": status,
                "n": len(states),
                **{job_state: states.count(job_state) for job_state in JOB_STATE_COLORS},
            }
        )
    return group_state, rows


def plot_job_graph(tasks: Sequence[Task], state: dict[str, str], path: str | Path) -> str:
    """Plot task IDs at their depth in the dependency chain, colored by status."""
    task_ids, members, edges = _task_graph(tasks)
    layers, positions = _layout_by_depth(task_ids, edges)
    group_state, rows = _group_states(task_ids, members, state)
    width = max(len(layer) for layer in layers.values())
    figure, axis = pyplot.subplots(figsize=(max(6, 1.25 * width), 0.75 * len(layers) + 1))
    for source_id, destination_id, is_soft in edges:
        (source_x, source_y), (destination_x, destination_y) = (
            positions[source_id],
            positions[destination_id],
        )
        axis.plot(
            [source_x, destination_x],
            [source_y, destination_y],
            color="#999999",
            lw=0.6,
            ls=":" if is_soft else "-",
            zorder=1,
        )
    for task_id in task_ids:
        position_x, position_y = positions[task_id]
        instance_count = len(members[task_id])
        label = (
            task_id
            if instance_count == 1
            else f"{task_id} {_passed_count(state, members[task_id])}/{instance_count}"
        )
        axis.text(
            position_x,
            position_y,
            label,
            ha="center",
            va="center",
            fontsize=6.5,
            zorder=2,
            bbox=dict(
                boxstyle="round,pad=0.25",
                fc=JOB_STATE_COLORS.get(group_state[task_id], "#FFFFFF"),
                ec="#444444",
                lw=0.5,
            ),
        )
    for status, color in JOB_STATE_COLORS.items():
        axis.scatter([], [], color=color, label=status, s=30)
    axis.legend(fontsize=6, loc="upper right", ncol=4, frameon=False)
    axis.set_xlim(-width / 2 - 0.5, width / 2 + 0.5)
    axis.set_ylim(-len(layers), 0.8)
    axis.axis("off")
    axis.set_title(
        "S2 job 1: graph v2 by task (solid = needs pass, dotted = finished in any state)"
    )
    write_figure_table(rows, path)
    return save_figure(figure, path)


def plot_gpu_timeline(
    usage: dict[str, Any], path: str | Path, telemetry: Sequence[dict[str, Any]] | None = None
) -> str:
    """Plot busy intervals in elapsed time with optional GPU telemetry."""
    intervals = usage.get("intervals", [])
    gpu_count = int(usage.get("n_gpus", 1))
    task_ids = sorted({task_key.split("[")[0] for _, task_key, _, _, _ in intervals})
    palette = (
        OKABE_ITO
        if len(task_ids) <= len(OKABE_ITO)
        else [pyplot.cm.tab20(task_index % 20) for task_index in range(len(task_ids))]
    )
    colors = {
        task_id: palette[task_index % len(palette)] for task_index, task_id in enumerate(task_ids)
    }
    end_time_s = max(
        [stopped_s or started_s for _, _, started_s, stopped_s, _ in intervals] + [1.0]
    )
    seconds_per_unit, unit = (
        (1, "s") if end_time_s < 600 else (60, "min") if end_time_s < 3 * 3600 else (3600, "h")
    )
    telemetry = [record for record in (telemetry or []) if record.get("source") == "nvidia-smi"]
    figure, axes = pyplot.subplots(
        2 if telemetry else 1,
        1,
        figsize=(8, 1.0 * gpu_count + (2.6 if telemetry else 1.4)),
        squeeze=False,
    )
    axis = axes[0, 0]
    lanes, rows = {}, []
    for gpu_index, task_key, started_s, recorded_stop_s, share in sorted(
        intervals, key=lambda interval: interval[2]
    ):
        finished_s = end_time_s if recorded_stop_s is None else recorded_stop_s
        free_lanes = [lane for lane in range(8) if lanes.get((gpu_index, lane), -1.0) <= started_s]
        lane = free_lanes[0] if free_lanes else 0
        lanes[(gpu_index, lane)] = finished_s
        axis.barh(
            gpu_index + 0.1 * lane - 0.35,
            (finished_s - started_s) / seconds_per_unit,
            left=started_s / seconds_per_unit,
            height=0.09,
            color=colors[task_key.split("[")[0]],
            edgecolor="none",
        )
        rows.append(
            {
                "gpu": gpu_index,
                "task": task_key,
                "start_s": started_s,
                "end_s": finished_s,
                "share": share,
            }
        )
    axis.set_yticks(range(gpu_count), [f"GPU {gpu_index}" for gpu_index in range(gpu_count)])
    axis.set_xlabel(f"{unit} since start")
    if task_ids:
        axis.legend(
            handles=[Patch(color=colors[task_id], label=task_id) for task_id in task_ids],
            fontsize=6,
            ncol=min(10, len(task_ids)),
            loc="upper center",
            bbox_to_anchor=(0.5, -0.3),
            frameon=False,
        )
    axis.set_title("GPU timeline: one thin lane per run sharing a card")
    if telemetry:
        telemetry_axis = axes[1, 0]
        for gpu_index in sorted({int(record["gpu"]) for record in telemetry}):
            gpu_rows = [record for record in telemetry if int(record["gpu"]) == gpu_index]
            telemetry_axis.plot(
                [record["t_s"] / seconds_per_unit for record in gpu_rows],
                [record["util_pct"] for record in gpu_rows],
                lw=0.8,
                color=OKABE_ITO[gpu_index % 8],
                label=f"GPU {gpu_index} util %",
            )
            telemetry_axis.plot(
                [record["t_s"] / seconds_per_unit for record in gpu_rows],
                [
                    100 * record["mem_used_mib"] / max(record["mem_total_mib"], 1)
                    for record in gpu_rows
                ],
                lw=0.8,
                ls="--",
                color=OKABE_ITO[gpu_index % 8],
                label=f"GPU {gpu_index} memory %",
            )
        telemetry_axis.set_ylim(0, 105)
        telemetry_axis.set_xlabel(f"{unit} since start")
        telemetry_axis.legend(fontsize=6, ncol=4)
    write_figure_table(rows, path)
    return save_figure(figure, path)


def plot_gpu_hours(usage: dict[str, Any], path: str | Path) -> str:
    """Plot used and idle capacity in GPU card-hours."""
    rows = [{"what": "used", "card_hours": usage.get("used_card_s", 0) / 3600}]
    rows += [
        {"what": f"idle: {cause}", "card_hours": duration_s / 3600}
        for cause, duration_s in sorted(
            usage.get("idle_card_s", {}).items(), key=lambda entry: -entry[1]
        )
    ]
    figure, axis = pyplot.subplots(figsize=(5.5, 0.3 * len(rows) + 1.2))
    positions = np.arange(len(rows))
    axis.barh(
        positions,
        [record["card_hours"] for record in rows],
        color=[OKABE_ITO[2]] + [OKABE_ITO[3]] * (len(rows) - 1),
    )
    axis.set_yticks(positions, [record["what"] for record in rows], fontsize=7)
    axis.invert_yaxis()
    total_card_hours = usage.get("wall_card_s", 0) / 3600
    axis.set_xlabel("card-hours")
    axis.set_title(f"GPU-hours used vs idle (wall x cards = {total_card_hours:.2f} card-hours)")
    write_figure_table(rows, path)
    return save_figure(figure, path)
