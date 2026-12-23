"""Graph tasks: one Task per key of a graph-v2 ID, the key and folder-name rules, NotWired."""

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from deep.jobs.graph.context import GraphContext

# pre = check of a before-submission output, none = a gate
RESOURCES = ("pre", "cpu", "sim", "gpu", "none")
SCOPES = ("ALL", "DEVICE", "PROCESS", "ARM", "HEAD", "FALLBACK", "NONE")
ROLES = ("reference", "baseline", "offline_ref", "candidate")


# The class name is part of the saved error text ("NotWired: ..." in DONE.json), so it stays.
class NotWired(RuntimeError):  # noqa: N818
    """The real implementation of this task is not connected yet (integration step)."""


@dataclass
class Task:
    """One node of the job graph: what it needs, where it runs, how a failure spreads.

    The field names are the job's record names (state.json, DONE.json, the report), so they stay.
    """

    id: str  # graph v2 ID
    key: str  # unique key
    resource: str
    scope: str
    rule: str  # the pass rule, in words (graph v2 table)
    fn: Callable[..., dict[str, Any]] | None = None  # fn(call, task) -> result dict
    needs: list[str] = field(default_factory=list)
    after: list[str] = field(default_factory=list)
    arm: str | None = None
    seed: int | None = None  # seed round of E1 / EX / L6 runs
    gpu: int | None = None  # pinned card (G0, RES)
    group: str | None = None  # guess group (GATE4)
    params: dict[str, Any] = field(default_factory=dict)
    cost: float | Callable[[Any], float] = 1.0  # seconds, or fn(ctx) -> seconds: slowest first
    weight: float | None = None  # share of a GPU; None = 1 / packing number of the arm
    exclusive: bool = False  # needs a whole card (PK)
    cpus: int | str = 1  # cores, or "spare" (XC)
    priority: int = 0  # EX = -1: only idle capacity
    real_data: bool = True  # an ALL failure stops it
    finally_: bool = False  # R: runs when every other task is terminal, or on SIGTERM
    retries: int = 0  # PROCESS: one retry for a transient failure
    spawn: Callable[[Any], list["Task"]] | None = None  # fn(ctx) -> new tasks (post-GATE4)

    def cost_s(self, ctx: "GraphContext") -> float:
        """Return the expected run time in seconds (a callable cost reads the context)."""
        return float(self.cost(ctx) if callable(self.cost) else self.cost)


def key(task_id: str, *parts: object) -> str:
    """Return the task key of a graph ID and its parts: key("E1", "tcn", "s0") -> "E1[tcn/s0]"."""
    return f"{task_id}[{'/'.join(str(part) for part in parts)}]" if parts else task_id


def safe(task_key: str) -> str:
    """Return the folder name of a task key (every character outside [A-Za-z0-9-_.=] -> "_")."""
    return "".join(
        character if character.isalnum() or character in "-_.=" else "_" for character in task_key
    )


def score_key(run_key: str) -> str:
    """Return the key of the SC task that scores one run: "E1[tcn/s0]" -> "SC[E1:tcn/s0]"."""
    return key("SC", run_key.replace("[", ":").rstrip("]"))
