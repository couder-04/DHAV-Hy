"""Task results: finish a run (retry, scope masks, DONE.json), resume PASS records, mark states."""

import json
import traceback
from concurrent.futures import Future
from typing import Any

from deep.jobs.graph.task_model import NotWired, Task
from deep.jobs.scheduling.call import GpuInterval, RunningTask, atomic_json

PACK_KEYS = ("per_gpu", "per_arm", "slowdown")
REASON_CHARS = 300
TRACE_FRAMES = 3


class TaskResults:
    """Scheduler part: what a finished, resumed or marked task changes in the job context."""

    def _resume_record(self, task: Task) -> dict[str, Any] | None:
        """Return the PASS record of a pending task whose fingerprint matches (None otherwise)."""
        done_path = self.task_dir(task.key) / "DONE.json"
        if not done_path.exists():
            return None
        try:
            with open(done_path) as file:
                record = json.load(file)
        except (OSError, json.JSONDecodeError):
            return None
        is_match = record.get("status") == "PASS" and record.get("fp") == self.fingerprint(task)
        return record if is_match else None

    def _resume(self) -> None:
        """Take PASS records with a matching fingerprint; re-apply masks and packing; spawn."""
        is_changed = True
        while is_changed:
            is_changed = False
            for task_key in list(self.order):
                task = self.tasks[task_key]
                if task.finally_ or self.ctx.state[task_key] != "PENDING":
                    continue
                record = self._resume_record(task)
                if record is None:
                    continue
                self.ctx.state[task_key] = "PASS"
                self.ctx.results[task_key] = record.get("result", {})
                self._absorb(task, self.ctx.results[task_key])
                self.resumed.append(task_key)
                if task.spawn:
                    for new_task in task.spawn(self.ctx):
                        is_changed |= self.add(new_task)
        if self.resumed:
            self.event("resume", n=len(self.resumed))

    def _absorb(self, task: Task, result: dict[str, Any]) -> None:
        """Apply the side effects of a result: masks it reports, packing number, measured speed."""
        for scope, masked in (result.get("masks") or {}).items():
            if scope in self.ctx.masks and isinstance(masked, dict):
                self.ctx.masks[scope].update(masked)
        if isinstance(result.get("pack"), dict):
            packing = {name: value for name, value in result["pack"].items() if name in PACK_KEYS}
            self.ctx.pack.update(packing)
        if task.id == "S1A" and result.get("ups"):
            self.ctx.measured_ups[task.arm] = float(result["ups"])

    def _release(self, running: RunningTask, end_s: float) -> None:
        """Give back the cores and the card share of a task that ended; log its busy interval."""
        self.cpu_used -= running.cpus
        if running.task.resource == "gpu":
            used = self.gpu_used[running.gpu] - running.weight
            self.gpu_used[running.gpu] = max(0.0, used)
            interval = GpuInterval(
                running.gpu, running.task.key, running.start_s, end_s, running.weight
            )
            self.intervals.append(interval)

    def _error_result(self, task: Task, error: Exception) -> dict[str, Any] | None:
        """Return the FAIL result of a raised task, or None when it goes back to PENDING (retry).

        A transient error (anything but NotWired) is retried while the task has retries left.
        """
        is_transient = not isinstance(error, NotWired)
        has_retry = self.retries.get(task.key, 0) > 0
        if is_transient and has_retry and not self.stop_event.is_set():
            self.retries[task.key] -= 1
            self.ctx.state[task.key] = "PENDING"
            self.event("retry", task.key, error=repr(error))
            return None
        trace = traceback.format_exception(type(error), error, error.__traceback__)
        return {
            "ok": False,
            "error": f"{type(error).__name__}: {error}",
            "trace": trace[-TRACE_FRAMES:],
            "not_wired": isinstance(error, NotWired),
        }

    def _finish(self, future: Future) -> None:
        """Turn one ended future into the task's state, masks, DONE.json and spawned tasks."""
        running = self.running.pop(future)
        task = running.task
        end_s = self.clock()
        self._release(running, end_s)
        try:
            result, error = future.result(), None
        except Exception as raised:  # every failure is a task result
            result, error = None, raised
        if error is not None and self.stop_event.is_set():
            reason = f"stopped while running ({self.stop_reason}): {type(error).__name__}: {error}"
            self._mark(task, "CANCELLED", reason)
            self.ctx.results[task.key]["_s"] = round(end_s - running.start_s, 3)
            return
        if error is not None:
            result = self._error_result(task, error)
            if result is None:
                return
        result["_s"] = round(end_s - running.start_s, 3)
        if running.gpu is not None:
            result["_gpu"] = running.gpu
        self._record(task, result)
        self._spawn_after(task)

    def _record(self, task: Task, result: dict[str, Any]) -> None:
        """Store a finished result: PASS or FAIL (with its scope masks), DONE.json, end event."""
        self._absorb(task, result)
        if result.get("ok", True):
            self.ctx.state[task.key] = "PASS"
        else:
            self.ctx.state[task.key] = "FAIL"
            result["_scope"] = result.get("scope", task.scope)
            self._apply_scope(task, result)
        self.ctx.results[task.key] = result
        self._done_record(task, result)
        self.event(
            "end",
            task.key,
            status=self.ctx.state[task.key],
            scope=result.get("_scope"),
            s=result["_s"],
            error=result.get("error"),
        )

    def _spawn_after(self, task: Task) -> None:
        """Add the tasks an ended task spawns (P6); a spawn error is an event, not a failure."""
        if not task.spawn:
            return
        try:
            for new_task in task.spawn(self.ctx):
                if self.add(new_task):
                    self.event("spawn", new_task.key, by=task.key)
        except Exception as error:  # a broken spawn is reported; the job goes on
            self.event("spawn_error", task.key, error=repr(error))

    def _apply_scope(self, task: Task, result: dict[str, Any]) -> None:
        """Mask what a failure reaches: everything, a card, arms, heads, or a fallback."""
        masks = self.ctx.masks
        reason = f"{task.key}: {result.get('error') or 'failed its pass rule'}"[:REASON_CHARS]
        scope = result["_scope"]
        if scope == "ALL":
            masks["all"][task.key] = reason
        elif scope == "DEVICE":
            gpu = task.gpu if task.gpu is not None else result.get("_gpu")
            masks["devices"][str(gpu)] = reason
        elif scope == "ARM":
            for arm in result.get("arms") or [task.arm]:
                if arm is not None:
                    masks["arms"][arm] = reason
        elif scope == "HEAD":
            for head in result.get("heads") or task.params.get("heads", []):
                masks["heads"][head] = reason
        elif scope == "FALLBACK":
            masks["fallbacks"][task.key] = result.get("fallback", {})
            if task.id in ("PK0", "PK"):
                self.ctx.pack["per_gpu"] = 1

    def _done_record(self, task: Task, result: dict[str, Any]) -> None:
        """Write tasks/<key>/DONE.json: key, id, status, fingerprint, result."""
        record = {
            "key": task.key,
            "id": task.id,
            "status": self.ctx.state[task.key],
            "fp": self.fingerprint(task),
            "result": result,
        }
        atomic_json(self.task_dir(task.key) / "DONE.json", record)

    def _mark(self, task: Task, state: str, reason: str, cause: dict | None = None) -> None:
        """Set a task that did not run to BLOCKED, MASKED or CANCELLED, with its reason."""
        self.ctx.state[task.key] = state
        self.ctx.results[task.key] = {
            "ok": False,
            "reason": reason,
            "_cause": cause or {"scope": "ALL"},
        }
        self.event(state.lower(), task.key, reason=reason)
