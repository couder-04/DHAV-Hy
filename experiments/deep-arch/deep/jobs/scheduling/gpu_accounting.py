"""GPU use: busy intervals and idle card-seconds by cause, telemetry progress, the status page."""

import threading
from typing import Any

from deep.jobs.graph.training_runs import metrics
from deep.jobs.scheduling.call import GpuInterval

OUTSIDE_LOOP = "outside the scheduler loop (start, R)"
OUTSIDE_LOOP_MIN_S = 1e-3


class GpuAccounting:
    """Scheduler part: card-seconds used and idle (by cause), progress, the live status page."""

    def gpu_use(self) -> dict[str, Any]:
        """Return gpu_use.json: busy intervals, used / idle / wall card-seconds, card count."""
        now = self.clock()
        intervals = list(self.intervals)
        for running in list(self.running.values()):
            if running.task.resource == "gpu":
                intervals.append(
                    GpuInterval(
                        running.gpu, running.task.key, running.start_s, None, running.weight
                    )
                )
        wall_card_s = (now - self.ctx.t0) * len(self.ctx.gpus)
        idle = dict(self.idle)
        rest_s = wall_card_s - self.used_s - sum(idle.values())
        if rest_s > OUTSIDE_LOOP_MIN_S:  # before the first tick and after the loop (R, shutdown)
            idle[OUTSIDE_LOOP] = rest_s
        return {
            "intervals": [self._interval_row(interval) for interval in intervals],
            "used_card_s": round(self.used_s, 3),
            "idle_card_s": {cause: round(seconds, 3) for cause, seconds in idle.items()},
            "wall_card_s": round(wall_card_s, 3),
            "n_gpus": len(self.ctx.gpus),
        }

    def _interval_row(self, interval: GpuInterval) -> list:
        """Return one interval as [gpu, key, start, end, weight] in seconds since the job start."""
        end_s = None if interval.end_s is None else round(interval.end_s - self.ctx.t0, 3)
        start_s = round(interval.start_s - self.ctx.t0, 3)
        return [interval.gpu, interval.key, start_s, end_s, interval.weight]

    def _idle_cause(self, gpu: int, pending_gpu_tasks: list, ready_keys: set[str]) -> str:
        """Return why a card has free share now."""
        if str(gpu) in self.ctx.masks["devices"]:
            return "device failed"
        if self.stop_event.is_set():
            return "stopping"
        if not pending_gpu_tasks:
            return "no GPU work left"
        if any(task.key in ready_keys for task in pending_gpu_tasks):
            return "packing or exclusive wait"
        if all(task.priority < 0 for task in pending_gpu_tasks):
            return "EX held (round or walltime)"
        return "waiting on dependencies"

    def _account(self) -> None:
        """Add the card-seconds since the last tick: busy share, and free share by cause."""
        now = self.clock()
        if self.t_last is None:
            self.t_last = now
            return
        elapsed_s, self.t_last = now - self.t_last, now
        pending_gpu_tasks = [
            self.tasks[task_key]
            for task_key in self.order
            if self.ctx.state[task_key] == "PENDING" and self.tasks[task_key].resource == "gpu"
        ]
        ready_keys = {task.key for task in getattr(self, "_ready", [])}
        for gpu in self.ctx.gpus:
            used_share = min(1.0, self.gpu_used[gpu])
            self.used_s += used_share * elapsed_s
            free_card_s = (1.0 - used_share) * elapsed_s
            if free_card_s <= 0:
                continue
            cause = self._idle_cause(gpu, pending_gpu_tasks, ready_keys)
            self.idle[cause] = self.idle.get(cause, 0.0) + free_card_s

    def progress(self) -> dict[str, Any]:
        """Return for telemetry: GPU work left (s at solo speed), projected finish (s), live ups."""
        work_left_s = sum(
            self.tasks[task_key].cost_s(self.ctx)
            for task_key in self.order
            if self.ctx.state[task_key] in ("PENDING", "RUNNING")
            and self.tasks[task_key].resource == "gpu"
        )
        capacity = max(1, len(self.live_gpus())) * max(1, self.ctx.pack_n())
        live_ups, run_count = 0.0, 0
        for running in list(self.running.values()):
            task = running.task
            if task.resource == "gpu" and task.key in self.run_dirs:
                rows = metrics(self.run_dirs[task.key])
                if rows:
                    live_ups += float(rows[-1].get("ups") or 0.0)
                    run_count += 1
        states = list(self.ctx.state.values())
        return {
            "gpu_work_left_s": round(work_left_s, 1),
            "projected_finish_s": round(work_left_s * self.slowdown() / capacity, 1),
            "ups": round(live_ups, 2),
            "gpu_runs": run_count,
            "running": states.count("RUNNING"),
            "pending": states.count("PENDING"),
        }

    def _draw_status(self) -> None:
        """Write the status page; a broken page is an event, it never stops the job."""
        try:
            # Imported when drawn, so a broken page module cannot stop the job either.
            from deep.jobs.report import status_page  # noqa: PLC0415

            status_page.write_status(self.ctx)
        except Exception as error:  # a broken page never stops the job
            self.event("status_error", error=repr(error))

    def _status(self, *, force: bool = False) -> None:
        """Draw the live page in its own thread (never holds up a launch); force = now, here."""
        now = self.clock()
        if self.status_every <= 0 or (not force and now - self.t_status < self.status_every):
            return
        status_thread = getattr(self, "_status_th", None)
        if status_thread is not None and status_thread.is_alive():
            if not force:
                return
            status_thread.join()
        self.t_status = now
        if force:
            self._draw_status()
        else:
            self._status_th = threading.Thread(
                target=self._draw_status, daemon=True, name="s2status"
            )
            self._status_th.start()
