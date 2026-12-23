"""Build graph v2: every task with its needs, resource, scope and pass rule, in stage order."""

from collections.abc import Mapping, Sequence
from typing import Any

from deep.jobs.graph.builder import GraphBuilder
from deep.jobs.graph.preflight_stage import add_data_check_tasks, add_preflight_tasks
from deep.jobs.graph.screen_stage import add_run_tasks, add_score_and_final_tasks
from deep.jobs.graph.smoke_stage import add_gate_tasks, add_smoke_tasks
from deep.jobs.graph.spawn import spawn_post_gate4
from deep.jobs.graph.task_model import Task

__all__ = ["build", "spawn_post_gate4"]


def build(
    rules: dict[str, Any], gpus: Sequence[int] = (0, 1), impl: Mapping | None = None
) -> list[Task]:
    """Return every graph v2 task for these rules and cards.

    impl: {ID: fn} replaces real adapters (dry run, tests). Post-GATE4 tasks (L6, SC6, L7, GAIT, L8,
    L78B) are spawned by the internal node P6 once GATE4 is decided, because their arms come from
    GATE4 (rules.json: top 2 per guess group).
    """
    builder = GraphBuilder(rules, gpus, impl)
    add_preflight_tasks(builder)
    add_data_check_tasks(builder)
    add_smoke_tasks(builder)
    add_gate_tasks(builder)
    add_run_tasks(builder)
    add_score_and_final_tasks(builder)
    return builder.checked_tasks()
