"""What a running task sees (Call), the terminal states, the CPU pool size, atomic JSON writes."""

import json
import os
from pathlib import Path
from typing import TYPE_CHECKING, Any, NamedTuple

if TYPE_CHECKING:
    from deep.jobs.graph.task_model import Task
    from deep.jobs.scheduling.scheduler import Scheduler

TERMINAL = ("PASS", "FAIL", "BLOCKED", "MASKED", "CANCELLED")
EPS = 1e-9


class RunningTask(NamedTuple):
    """One launched task: its card and share, its cores, its start time (scheduler clock, s)."""

    task: "Task"
    gpu: int | None
    weight: float
    cpus: int
    start_s: float


class GpuInterval(NamedTuple):
    """One busy interval of a card (scheduler clock, s; end None while running).

    gpu_use.json lists it as [gpu, key, start, end, weight].
    """

    gpu: int
    key: str
    start_s: float
    end_s: float | None
    weight: float


def atomic_json(path: str | Path, payload: Any) -> None:  # noqa: ANN401 - any JSON value
    """Write payload as sorted, indented JSON through a temporary file (no half-written file)."""
    path = Path(path)
    temporary_path = path.with_name(path.name + ".tmp")
    with open(temporary_path, "w") as file:
        json.dump(payload, file, indent=1, sort_keys=True, default=str)
    os.replace(temporary_path, path)


def cpu_pool(rules: dict[str, Any], gpu_count: int) -> int:
    """Return the cores this process may use, minus the reserve for the GPU workers (at least 1)."""
    core_count = len(os.sched_getaffinity(0))
    return max(1, core_count - int(rules.get("cpu_reserve_per_gpu", 0)) * gpu_count)


class Call:
    """What one running task sees: the shared context, its card, its folder, the stop flag."""

    def __init__(self, sched: "Scheduler", task: "Task", gpu: int | None, cpus: int) -> None:
        self.ctx, self.task, self.gpu, self.cpus = sched.ctx, task, gpu, cpus
        self.dir = sched.task_dir(task.key)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.stop = sched.stop_event
        self._sched = sched

    def device(self) -> str:
        """Return the torch device: "cpu" (rules device cpu, or no card), else cuda:<card>."""
        if self.ctx.rules.get("device") == "cpu" or self.gpu is None:
            return "cpu"
        return f"cuda:{self.gpu}"

    def note_run(self, run_dir: str | Path) -> None:
        """Record the run folder of this task (telemetry reads its metrics, R draws its curves)."""
        self._sched.run_dirs[self.task.key] = str(run_dir)

    def log(self, message: object) -> None:
        """Append a log event of this task to events.jsonl."""
        self._sched.event("log", self.task.key, msg=str(message))
