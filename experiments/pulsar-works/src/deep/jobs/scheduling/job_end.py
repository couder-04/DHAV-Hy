"""End of a job: drain the running tasks, cancel the rest, run the finally tasks (R) alone."""

import traceback
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait

from deep.jobs.graph.task_model import Task
from deep.jobs.scheduling.call import Call, GpuInterval

FINAL_TRACE_FRAMES = 4


class JobEnd:
    """Scheduler part: what happens after the loop (normal end, stop flag, or an error)."""

    def _drain(self) -> None:
        """Wait up to stop_grace_s for running tasks to end."""
        end_s = self.clock() + float(self.ctx.rules.get("stop_grace_s", 60))
        while self.running and self.clock() < end_s:
            timeout_s = min(1.0, max(0.01, end_s - self.clock()))
            done, _ = wait(list(self.running), timeout=timeout_s, return_when=FIRST_COMPLETED)
            with self.lock:
                for future in done:
                    self._finish(future)
                self._account()

    def _cancel_left(self) -> None:
        """Cancel the tasks still running (their card share back, no core count) and not started."""
        with self.lock:
            for future, running in list(self.running.items()):
                self.running.pop(future)
                task = running.task
                if task.resource == "gpu":
                    self.gpu_used[running.gpu] = max(
                        0.0, self.gpu_used[running.gpu] - running.weight
                    )
                    self.intervals.append(
                        GpuInterval(
                            running.gpu, task.key, running.start_s, self.clock(), running.weight
                        )
                    )
                self._mark(task, "CANCELLED", f"still running at stop ({self.stop_reason})")
            not_started = f"not started before stop ({self.stop_reason})"
            for task_key in self.order:
                if self.ctx.state[task_key] == "PENDING" and not self.tasks[task_key].finally_:
                    reason = not_started if self.stop_reason else "not started"
                    self._mark(self.tasks[task_key], "CANCELLED", reason)
            self.ctx.partial = bool(self.stop_reason)
            self._save()

    def _run_finally(self, task: Task) -> None:
        """Run one finally task (R) in this thread; record its result like any other."""
        call = Call(self, task, None, 1)
        self.ctx.state[task.key] = "RUNNING"
        start_s = self.clock()
        try:
            result = self._call(task, call)
        except Exception as error:  # a failed R is recorded; the job still ends
            result = {
                "ok": False,
                "error": f"{type(error).__name__}: {error}",
                "trace": traceback.format_exc(limit=FINAL_TRACE_FRAMES),
            }
        result["_s"] = round(self.clock() - start_s, 3)
        self.ctx.state[task.key] = "PASS" if result.get("ok", True) else "FAIL"
        self.ctx.results[task.key] = result
        self._done_record(task, result)
        self.event("end", task.key, status=self.ctx.state[task.key], error=result.get("error"))

    def _final(self, pool: ThreadPoolExecutor) -> None:
        """After the loop (end, stop flag or error): drain, cancel the rest, then run R alone."""
        self._drain()
        self._cancel_left()
        for task_key in self.order:
            if self.tasks[task_key].finally_:
                self._run_finally(self.tasks[task_key])
        with self.lock:
            self._save()
        self._status(force=True)
        self.event("job_end", stop=self.stop_reason)
