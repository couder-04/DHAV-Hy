"""Dependency scheduler for S2 job 1 (contract E, test plan section 21).

A task starts as soon as the tasks it needs have passed; independent tasks run at the same time; a
failure blocks only its scope; R runs last, always.

Resources
  CPU pool   cores from os.sched_getaffinity, minus cpu_reserve_per_gpu per card (GPU worker
             threads, loaders)
  GPU queue  one queue over N cards; each card holds 1.0 of work, a run takes 1 / packing number
             (PK0, then PK); the slowest task first (cost from measured updates/s once S1A has
             run); EX only on idle capacity and only as complete seed rounds, and only if the round
             still fits before the walltime
States: PENDING -> RUNNING -> PASS | FAIL; PENDING -> BLOCKED (a need failed in a scope that reaches
this task, or an ALL stop) | MASKED (its arm is masked) | CANCELLED (stop, or no time left). Each
terminal task writes tasks/<key>/DONE.json; a resumed job takes PASS records whose fingerprint
matches and runs the rest.
Files: state.json, masks.json, events.jsonl, gpu_use.json (busy intervals, idle seconds by cause),
status.html.
"""

import hashlib
import json
import threading
import time
from collections.abc import Callable, Iterable
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from deep.jobs.graph.context import GraphContext
from deep.jobs.graph.task_model import NotWired, Task, safe
from deep.jobs.scheduling.call import (
    TERMINAL,
    Call,
    RunningTask,
    atomic_json,
    cpu_pool,
)
from deep.jobs.scheduling.dependency_rules import DependencyRules
from deep.jobs.scheduling.gpu_accounting import GpuAccounting
from deep.jobs.scheduling.job_end import JobEnd
from deep.jobs.scheduling.task_results import TaskResults

FINGERPRINT_CHARS = 20
SPARE_THREADS = 8


@dataclass(frozen=True)
class SchedulerOptions:
    """How one scheduler runs.

    cpus: CPU pool size (None: affinity minus the GPU reserve); poll_s: wait between ticks;
    should_resume: take matching PASS records; status_every_s: live page period (None: rules
    status_every_s); clock: time source in s (tests pass a fake one).
    """

    cpus: int | None = None
    poll_s: float = 0.05
    should_resume: bool = True
    status_every_s: float | None = None
    clock: Callable[[], float] = time.time


class Scheduler(DependencyRules, GpuAccounting, TaskResults, JobEnd):
    """Dependency scheduler of one job: CPU pool, one GPU queue over the cards, scopes, R."""

    def __init__(
        self, tasks: Iterable[Task], ctx: GraphContext, options: SchedulerOptions | None = None
    ) -> None:
        options = options or SchedulerOptions()
        self.ctx = ctx
        ctx.sched = self
        self.tasks = {}
        self.order = []
        self.clock = options.clock
        self.poll = options.poll_s
        self.stop_event = threading.Event()
        self.stop_reason = None
        self.lock = threading.RLock()
        self.cpus = int(options.cpus or cpu_pool(ctx.rules, len(ctx.gpus)))
        self.cpu_used = 0
        self.gpu_used = {gpu: 0.0 for gpu in ctx.gpus}
        self.running = {}  # future -> RunningTask
        self.retries = {}
        self.run_dirs = {}
        self.intervals = []  # GpuInterval of every ended GPU task
        self.idle = {}  # cause -> card-seconds of free capacity
        self.used_s = 0.0
        self.t_last = None
        rules_status_s = float(ctx.rules.get("status_every_s", 30))
        is_given = options.status_every_s is not None
        self.status_every = options.status_every_s if is_given else rules_status_s
        self.t_status = 0.0
        self.resumed = []
        self.dirty, self.t_saved = True, 0.0
        self.save_every = float(ctx.rules.get("save_every_s", 1.0))
        (ctx.out / "tasks").mkdir(parents=True, exist_ok=True)
        for task in tasks:
            self.add(task)
        if options.should_resume:
            self._resume()

    def add(self, task: Task) -> bool:
        """Add a task as PENDING; return False when its key is already in the job."""
        if task.key in self.tasks:
            return False
        self.tasks[task.key] = task
        self.order.append(task.key)
        self.ctx.state[task.key] = "PENDING"
        self.retries[task.key] = int(task.retries)
        return True

    def task_dir(self, task_key: str) -> Path:
        """Return the folder of one task: <out>/tasks/<safe key>."""
        return self.ctx.out / "tasks" / safe(task_key)

    def fingerprint(self, task: Task) -> str:
        """Return what resume matches: key, ID, rules hash and params, hashed (20 hex chars)."""
        body = json.dumps(
            [task.key, task.id, self.ctx.rules.get("_sha256"), task.params],
            sort_keys=True,
            default=str,
        )
        return hashlib.sha256(body.encode()).hexdigest()[:FINGERPRINT_CHARS]

    def event(self, kind: str, task_key: str | None = None, **fields: object) -> None:
        """Append one event (time since the job start, kind, task, fields) to events.jsonl."""
        record = {
            "t": round(self.clock() - self.ctx.t0, 3), "kind": kind, "task": task_key, **fields
        }  # fmt: skip
        with self.lock, open(self.ctx.out / "events.jsonl", "a") as file:
            file.write(json.dumps(record, default=str) + "\n")

    def _save(self) -> None:
        """Write state.json, masks.json and gpu_use.json."""
        state = {
            "state": self.ctx.state,
            "stop": self.stop_reason,
            "resumed": self.resumed,
            "cpus": self.cpus,
            "gpus": self.ctx.gpus,
        }
        atomic_json(self.ctx.out / "state.json", state)
        atomic_json(self.ctx.out / "masks.json", self.ctx.masks)
        atomic_json(self.ctx.out / "gpu_use.json", self.gpu_use())

    def stop(self, reason: str = "stop") -> None:
        """Stop from the SIGTERM handler: no new task starts, running ones get the flag, R runs."""
        if not self.stop_event.is_set():
            self.stop_reason = reason
            self.stop_event.set()

    def _launch(
        self, pool: ThreadPoolExecutor, task: Task, gpu: int | None, weight: float, cpus: int
    ) -> None:
        """Start one task in the thread pool with its card share and cores."""
        call = Call(self, task, gpu, cpus)
        start_s = self.clock()
        self.ctx.state[task.key] = "RUNNING"
        self.cpu_used += cpus
        if task.resource == "gpu":
            self.gpu_used[gpu] += weight
        self.event("start", task.key, gpu=gpu, weight=weight, cpus=cpus)
        future = pool.submit(self._call, task, call)
        self.running[future] = RunningTask(task, gpu, weight, cpus, start_s)

    @staticmethod
    def _call(task: Task, call: Call) -> dict[str, Any]:
        """Run a task's callable; a non-dict result becomes {"ok": bool(result)} (None is ok)."""
        if task.fn is None:
            raise NotWired(f"{task.id}: no callable")
        result = task.fn(call, task)
        if isinstance(result, dict):
            return result
        return {"ok": bool(result) if result is not None else True}

    def run(self) -> dict[str, str]:
        """Run until every task is terminal (or the stop flag), then R; return the states."""
        max_per_gpu = int(self.ctx.rules["pack"].get("max_per_gpu", 8))
        thread_count = self.cpus + len(self.ctx.gpus) * max_per_gpu + SPARE_THREADS
        self.event("job_start", cpus=self.cpus, gpus=self.ctx.gpus)
        pool = ThreadPoolExecutor(thread_count, thread_name_prefix="s2task")
        try:
            self._loop(pool)
        finally:
            self._final(pool)
            pool.shutdown(wait=False, cancel_futures=True)
        return dict(self.ctx.state)

    def _tick_and_save(self, pool: ThreadPoolExecutor) -> bool:
        """Account the cards, launch what fits, save the files when due; return progress."""
        with self.lock:
            self._account()
            is_progressed = self._tick(pool)
            self.dirty |= is_progressed
            if self.dirty and self.clock() - self.t_saved >= self.save_every:
                self._save()
                self.dirty, self.t_saved = False, self.clock()
        return is_progressed

    def _wait_for_ends(self) -> None:
        """Wait up to one poll for running tasks; finish those that ended."""
        done, _ = wait(list(self.running), timeout=self.poll, return_when=FIRST_COMPLETED)
        with self.lock:
            for future in done:
                self._finish(future)
            self.dirty |= bool(done)

    def _loop(self, pool: ThreadPoolExecutor) -> None:
        """Tick until every normal task is terminal, the stop flag is set, or nothing can run."""
        while not self.stop_event.is_set():
            is_progressed = self._tick_and_save(pool)
            self._status()
            normal_keys = [task_key for task_key in self.order if not self.tasks[task_key].finally_]
            if self.stop_event.is_set():
                return
            if all(self.ctx.state[task_key] in TERMINAL for task_key in normal_keys):
                return
            if not self.running and not is_progressed:
                self._deadlock(normal_keys)
                continue
            if self.running:
                self._wait_for_ends()
            else:
                time.sleep(self.poll)

    def _resolve_pending(self) -> tuple[list[Task], bool]:
        """Resolve every pending normal task; return (ready tasks, any state changed)."""
        is_changed = False
        ready = []
        self._ex_scan()
        for task_key in list(self.order):
            task = self.tasks[task_key]
            if self.ctx.state[task_key] != "PENDING" or task.finally_:
                continue
            resolution = self._resolve(task)
            if resolution == "ready":
                ready.append(task)
            elif resolution != "wait":
                self._mark(task, *resolution)
                is_changed = True
        self._ready = ready
        return ready, is_changed

    def _tick(self, pool: ThreadPoolExecutor) -> bool:
        """Resolve pending tasks; launch what fits (CPU first, then GPU slowest first)."""
        ready, is_changed = self._resolve_pending()
        if self.stop_event.is_set():  # stopping: resolve states, start nothing new
            return is_changed
        cpu_ready = [task for task in ready if task.resource != "gpu"]
        gpu_ready = sorted(
            (task for task in ready if task.resource == "gpu"),
            key=lambda task: (-task.priority, -task.cost_s(self.ctx), task.key),
        )
        for task in cpu_ready:
            cpus = self._cpus_for(task)
            if cpus == 0 or self.cpu_used + cpus <= self.cpus:
                self._launch(pool, task, None, 0.0, cpus)
                is_changed = True
        for task in gpu_ready:
            is_normal_waiting = any(
                other.priority >= 0 for other in gpu_ready if self.ctx.state[other.key] == "PENDING"
            )
            if task.priority < 0 and is_normal_waiting:
                continue
            weight = self.weight(task)
            gpu = self._pick_gpu(task, weight)
            if gpu is not None:
                self._launch(pool, task, gpu, weight, 0)
                is_changed = True
        return is_changed

    def _deadlock(self, normal_keys: list[str]) -> None:
        """Nothing runs and nothing can start: EX that cannot fit CANCELLED, the rest BLOCKED."""
        for task_key in [key for key in normal_keys if self.ctx.state[key] == "PENDING"]:
            task = self.tasks[task_key]
            if task.priority < 0:
                self._mark(task, "CANCELLED", "no time left before the walltime")
            else:
                self._mark(task, "BLOCKED", "deadlock: needs never finish")
