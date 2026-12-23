"""GraphBuilder: the task list of one graph build, with the add rule every stage uses."""

from collections.abc import Callable, Mapping, Sequence
from typing import Any

from deep.jobs.graph.adapters import REAL
from deep.jobs.graph.context import GraphContext
from deep.jobs.graph.task_model import Task


class GraphBuilder:
    """Collects the tasks of graph v2 in build order.

    Parameters
    ----------
    rules : dict
        rules.json as `load_rules` returns it.
    gpus : sequence of int
        Card indices of the job.
    impl : mapping or None
        {graph ID: fn} that replaces the real adapters (dry run, tests). Its class is kept, because
        `dry.Planted` wraps `.get()`.
    """

    def __init__(
        self, rules: dict[str, Any], gpus: Sequence[int] = (0, 1), impl: Mapping | None = None
    ) -> None:
        self.rules = rules
        self.gpus = list(gpus)
        self.impl = impl if impl is not None else {}
        self.arms = list(rules["arms"])
        self.round_count = int(rules["rounds"])
        self.tasks = []

    def add(
        self, task_id: str, task_key: str, resource: str, scope: str, rule: str, **options: object
    ) -> Task:
        """Append one task whose callable is the impl one, else the real adapter of its ID."""
        function = self.impl.get(task_id, REAL.get(task_id))
        task = Task(
            id=task_id,
            key=task_key,
            resource=resource,
            scope=scope,
            rule=rule,
            fn=function,
            **options,
        )
        self.tasks.append(task)
        return task

    @staticmethod
    def train_cost(arm: str, updates: float) -> Callable[[GraphContext], float]:
        """Return fn(ctx) -> seconds of one run at the arm's measured (or guessed) speed."""
        return lambda ctx: float(updates) / ctx.ups(arm)

    def keys_of(self, *task_ids: str) -> list[str]:
        """Keys of the tasks built so far with one of these graph IDs, in build order."""
        return [task.key for task in self.tasks if task.id in task_ids]

    def checked_tasks(self) -> list[Task]:
        """Return the task list; a key built twice is an error."""
        keys = [task.key for task in self.tasks]
        duplicates = {task_key for task_key in keys if keys.count(task_key) > 1}
        if duplicates:
            raise ValueError(f"duplicate task keys {sorted(duplicates)}")
        return self.tasks
