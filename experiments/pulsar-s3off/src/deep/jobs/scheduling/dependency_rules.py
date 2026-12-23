"""When a pending task may start: needs and their failure scopes, EX rounds, GPU and CPU shares."""

from typing import Any

from deep.jobs.graph.task_model import Task
from deep.jobs.scheduling.call import EPS, TERMINAL

# A resolve result: "ready", "wait", or (state, reason, cause) with state BLOCKED / MASKED.
Resolution = str | tuple[str, str, dict[str, Any]]


class DependencyRules:
    """Scheduler part: resolve a pending task to ready, wait, BLOCKED, MASKED or CANCELLED."""

    def live_gpus(self) -> list[int]:
        """Return the cards that no DEVICE failure took out."""
        return [gpu for gpu in self.ctx.gpus if str(gpu) not in self.ctx.masks["devices"]]

    def cause(self, need_key: str) -> dict[str, Any] | None:
        """Return why a finished need did not pass, as {scope, gpu, arms} (None for a pass).

        The cause is the need's own failure, or the root cause it was BLOCKED or MASKED by.
        """
        state = self.ctx.state.get(need_key)
        need, result = self.tasks.get(need_key), self.ctx.results.get(need_key, {})
        if state == "FAIL":
            return {
                "scope": result.get("_scope", need.scope),
                "gpu": need.gpu if need.gpu is not None else result.get("_gpu"),
                "arms": [arm for arm in (result.get("arms") or [need.arm]) if arm is not None],
            }
        if state == "MASKED":
            return {"scope": "ARM", "arms": [need.arm]}
        if state in ("BLOCKED", "CANCELLED"):
            return result.get("_cause") or {"scope": "ALL"}
        return None

    def satisfied(self, need_key: str, task: Task) -> bool | None:
        """Return True when this need lets task run, False when it never will, None before it ends.

        A failure (or a block that comes from one) reaches the task only inside its scope:
        ARM -> the same arm, DEVICE -> a task pinned to that card, HEAD / FALLBACK / NONE -> never,
        ALL / PROCESS -> always.
        """
        state = self.ctx.state.get(need_key)
        if state in ("PENDING", "RUNNING"):
            return None
        if state is None or state == "PASS":
            return state == "PASS"
        cause = self.cause(need_key)
        scope = cause.get("scope")
        if scope in ("HEAD", "FALLBACK", "NONE"):
            return True
        if scope == "ARM":
            return bool(cause.get("arms")) and (task.arm is None or task.arm not in cause["arms"])
        if scope == "DEVICE":
            return task.gpu is None or task.gpu != cause.get("gpu")
        return False

    def _resolve_needs(self, task: Task) -> Resolution:
        """Return "ready" when every need is satisfied and every after-need finished."""
        for need_key in task.needs:
            is_satisfied = self.satisfied(need_key, task)
            if is_satisfied is False:
                cause = self.cause(need_key) if need_key in self.tasks else {"scope": "ALL"}
                return (
                    "BLOCKED",
                    f"need {need_key} {self.ctx.state.get(need_key, 'missing')}",
                    cause,
                )
            if is_satisfied is None:
                return "wait"
        for need_key in task.after:
            if need_key in self.ctx.state and self.ctx.state[need_key] not in TERMINAL:
                return "wait"
        return "ready"

    def _resolve(self, task: Task) -> Resolution:
        """Return "ready", "wait", or (BLOCKED | MASKED, reason, cause) for one pending task."""
        masks = self.ctx.masks
        if task.real_data and masks["all"] and not task.finally_:
            return ("BLOCKED", f"ALL stop: {', '.join(masks['all'])}", {"scope": "ALL"})
        if task.arm is not None and task.arm in masks["arms"]:
            reason = f"arm {task.arm}: {masks['arms'][task.arm]}"
            return ("MASKED", reason, {"scope": "ARM", "arms": [task.arm]})
        resolution = self._resolve_needs(task)
        if resolution == "ready" and task.resource == "gpu":
            resolution = self._resolve_card(task)
        if resolution != "ready":
            return resolution
        if task.priority < 0 and not self._ex_open(task):
            return "wait"
        return "ready"

    def _resolve_card(self, task: Task) -> Resolution:
        """Return "ready" when a GPU task still has a live card (its pinned one, if pinned)."""
        live = self.live_gpus()
        if not live:
            return ("BLOCKED", "no live GPU", {"scope": "ALL"})
        if task.gpu is not None and task.gpu not in live:
            return ("BLOCKED", f"GPU {task.gpu} out", {"scope": "DEVICE", "gpu": task.gpu})
        return "ready"

    def _ex_scan(self) -> None:
        """Once per tick: is any E1 still pending, and the lowest EX round still pending."""
        is_e1_pending, lowest_ex_round = False, None
        for task_key in self.order:
            if self.ctx.state[task_key] != "PENDING":
                continue
            other = self.tasks[task_key]
            if other.id == "E1":
                is_e1_pending = True
            elif (
                other.id == "EX" and other.params.get("variant") == "ex" and other.seed is not None
            ):
                lowest_ex_round = (
                    other.seed if lowest_ex_round is None else min(lowest_ex_round, other.seed)
                )
        self._ex = (is_e1_pending, lowest_ex_round)

    def _ex_open(self, task: Task) -> bool:
        """Return whether an EX task may start now.

        Only after every E1 has started, round r only after every task of round r-1 started, and
        only if the task still fits before the walltime minus the margin.
        """
        is_e1_pending, lowest_ex_round = getattr(self, "_ex", (False, None))
        if is_e1_pending:
            return False
        is_later_round = (
            task.params.get("variant") == "ex"
            and lowest_ex_round is not None
            and task.seed is not None
            and task.seed > lowest_ex_round
        )
        if is_later_round:
            return False
        return self.time_left() - task.cost_s(self.ctx) * self.slowdown() >= 0

    def time_left(self) -> float:
        """Return the seconds left before the walltime minus ex_margin_s."""
        rules = self.ctx.rules
        walltime_end = self.ctx.t0 + float(rules["walltime_s"]) - float(rules.get("ex_margin_s", 0))
        return walltime_end - self.clock()

    def slowdown(self) -> float:
        """Return the packing slowdown factor (PK measures it; 1 before)."""
        return float(self.ctx.pack.get("slowdown", 1.0))

    def weight(self, task: Task) -> float:
        """Return the card share of one GPU task: 1 if exclusive, its weight, else 1 / packing."""
        if task.exclusive:
            return 1.0
        return float(task.weight) if task.weight is not None else 1.0 / self.ctx.pack_n(task.arm)

    def _cpus_for(self, task: Task) -> int:
        """Return the cores a CPU task takes (0 for gates; "spare": spare_share of the pool)."""
        if task.resource == "none" or task.cpus == 0:
            return 0
        if task.cpus == "spare":
            share = float(self.ctx.rules.get("spare_share", 0.5))
            return max(1, min(self.cpus - self.cpu_used, int(self.cpus * share)))
        return max(1, min(int(task.cpus), self.cpus))

    def _pick_gpu(self, task: Task, weight: float) -> int | None:
        """Return the live card with the most free share that fits weight (None when none fits)."""
        live = self.live_gpus()
        candidates = [task.gpu] if task.gpu is not None else live
        free = [
            (1.0 - self.gpu_used[gpu], gpu)
            for gpu in candidates
            if gpu in live and 1.0 - self.gpu_used[gpu] >= weight - EPS
        ]
        if task.exclusive:
            free = [(share, gpu) for share, gpu in free if share >= 1.0 - EPS]
        if not free:
            return None
        return max(free, key=lambda entry: (entry[0], -entry[1]))[1]
