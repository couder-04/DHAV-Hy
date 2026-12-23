"""Shared pieces of the job pages: state counts, task notes, number text, JSON writes."""

import math
from pathlib import Path
from typing import Any

from deep.jobs.graph.context import GraphContext
from deep.jobs.graph.task_model import Task
from deep.jobs.scheduling.call import atomic_json

STATES = ("PASS", "FAIL", "RUNNING", "PENDING", "BLOCKED", "MASKED", "CANCELLED")
NOTE_CHARS = 160
NOTE_FIELDS = ("verdict", "problems", "heads", "arms", "skipped", "pack")


def clean_result(result: object) -> object:
    """Return a result without traces and score blobs, for the tables (non-dicts as they are)."""
    if not isinstance(result, dict):
        return result
    return {name: value for name, value in result.items() if name not in ("trace", "score")}


def number_text(value: object, digits: int = 4) -> str:
    """Return a table cell: "-" for None, a float to 4 significant digits (or "nan"), else str."""
    if value is None:
        return "-"
    if isinstance(value, float):
        return "nan" if not math.isfinite(value) else f"{value:.{digits}g}"
    return str(value)


def state_counts(ctx: GraphContext) -> dict[str, int]:
    """Return the number of tasks in each state (every state listed, 0 when none)."""
    counts = dict.fromkeys(STATES, 0)
    for state in ctx.state.values():
        counts[state] = counts.get(state, 0) + 1
    return counts


def job_tasks(ctx: GraphContext) -> list[Task]:
    """Return the job's tasks in scheduler order ([] before the scheduler exists)."""
    return [ctx.sched.tasks[task_key] for task_key in ctx.sched.order] if ctx.sched else []


def task_note(ctx: GraphContext, task_key: str) -> str:
    """Return the note of one task: its error, its reason, or its first telling result field."""
    result = ctx.results.get(task_key) or {}
    if result.get("error"):
        return result["error"][:NOTE_CHARS]
    if result.get("reason"):
        return result["reason"][:NOTE_CHARS]
    for name in NOTE_FIELDS:
        if result.get(name):
            return f"{name}: {result[name]}"[:NOTE_CHARS]
    return ""


def write_json(path: Path, payload: dict[str, Any]) -> None:
    """Write one page's JSON atomically (sorted keys, as every job file)."""
    atomic_json(path, payload)
