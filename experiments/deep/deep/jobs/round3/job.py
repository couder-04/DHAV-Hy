"""Run the Step 0 gates, admit eligible Step 1 work, and publish job results."""

import logging
import os
import socket
import time
from dataclasses import asdict
from threading import Event

from deep.experiments import round3
from deep.jobs.round2.gpu_pool import GpuPool, RunningTask, RunTask
from deep.jobs.round2.job import merged
from deep.jobs.round2.node_monitor import NodeMonitor
from deep.jobs.round2.reports import ReportQueue
from deep.jobs.round2.stage_log import StageLog
from deep.jobs.round3.gate import evaluate_gate, read_object
from deep.jobs.round3.preflight import check_inputs
from deep.jobs.round3.reporting import queue_run_report, run_row, write_job_tables
from deep.jobs.round3.settings import WALLTIME_MARGIN_S, JobSettings
from deep.jobs.round3.tasks import (
    PROBE_NAME,
    make_task,
    persist_config,
    probe_config,
    probe_result,
    task_priority,
)
from deep.training.checkpoint_io import atomic_json
from deep.training.hashing import code_hash

LOG = logging.getLogger(__name__)
POLL_S = 0.25
STOP_GRACE_S = 60.0


def has_ram_for_run(running_count: int, *, is_dry: bool) -> bool:
    """Return whether one more training run fits in node RAM (814208, 29 Nov).

    A step 1 run holds ~58 GB of host RAM while training on the round 3 data, and more while it
    joins its predictions; 4 at once (the 41 GB estimate from step 0) ran the node out of memory
    (8 runs failed). A run starts only if (running + 1) x RUN_RAM_GB + RESERVE_GB fits in the
    node's total RAM and the RAM available now covers one run (reports and caches included), so a
    187 GB node takes 2 runs.
    """
    if is_dry:
        return True
    total_gb, available_gb = memory_gb()
    is_count_ok = (running_count + 1) * RUN_RAM_GB + RESERVE_RAM_GB <= total_gb
    return is_count_ok and available_gb >= RUN_RAM_GB + AVAILABLE_MARGIN_GB


def memory_gb() -> tuple[float, float]:
    """Return (MemTotal, MemAvailable) of this node in GiB from /proc/meminfo."""
    values = {}
    with open("/proc/meminfo", encoding="utf-8") as meminfo:
        for line in meminfo:
            name, value = line.split(":", 1)
            values[name] = float(value.split()[0]) / 1024**2
    return values["MemTotal"], values["MemAvailable"]


RUN_RAM_GB = 62.0  # host RAM of one step 1 run: 58 GB measured on rpgpu015 + prediction joins
RESERVE_RAM_GB = 16.0  # OS, MPS, page cache of the pack, the scheduler
AVAILABLE_MARGIN_GB = 4.0


class Round3Job:
    """Manage gate results and one shared GPU queue across both steps."""

    def __init__(self, settings: JobSettings) -> None:
        self.settings = settings
        self.out = settings.workers.out
        self.log = StageLog(self.out)
        self.pool = GpuPool(settings.workers)
        self.reports = ReportQueue(settings.workers)
        self.monitor = NodeMonitor(self.out, period_s=2.0 if settings.workers.is_dry else 30.0)
        self.stop = Event()
        self.queue: list[RunTask] = []
        self.gates: dict[str, dict] = {}
        self.probe: dict = {}
        self.status: dict[str, dict] = {}
        self.tasks = self._tasks()

    def _tasks(self) -> dict[str, RunTask]:
        overrides = self.settings.workers.config_overrides
        tasks = {
            original["name"]: make_task(self.settings, merged(original, overrides), kind)
            for kind, configs in (
                ("gate", round3.step0_configs()),
                ("main", round3.step1_configs(True)),
            )
            for original in configs
        }
        probe = probe_config(tasks["N3_s0"].config, is_dry=self.settings.workers.is_dry)
        tasks[PROBE_NAME] = make_task(self.settings, probe, "probe")
        return tasks

    def _preflight(self) -> dict:
        self.log.write("preflight", "start")
        provenance = check_inputs(self.settings)
        receipt = {
            **provenance,
            "code_sha256": code_hash(),
            "is_dry": self.settings.workers.is_dry,
            "configs": {name: task.config for name, task in self.tasks.items()},
        }
        path = self.out / "job_inputs.json"
        previous = read_object(path)
        # The W2 self-check result may differ between submissions; it is not a job input.
        receipt.pop("w2_self_check_failed", None)
        previous.pop("w2_self_check_failed", None)
        if previous and previous != receipt:
            raise ValueError(f"{path}: config, code or data changed since the first submission")
        atomic_json(path, receipt)
        self.log.write("preflight", "done", **provenance)
        if provenance.get("w2_self_check_failed"):
            self.probe = {"passed": False, "updates_per_s": 0.0, "reason": "W2 self-check failed"}
            atomic_json(self.out / "STOPPED_N3.json", self.probe)
        return {name: value for name, value in receipt.items() if name != "configs"}

    def _path_exists(self, task: RunTask) -> bool:
        return (task.run_dir / "DONE.json").is_file()

    def _enqueue(self, task: RunTask) -> None:
        if self._path_exists(task) and (
            (task.run_dir / "best" / "DONE.json").is_file()
            or not (task.run_dir / "checkpoint" / "best.pt").exists()
        ):
            self._record_finished(task, 0, None)
        else:
            self.queue.append(task)

    def _gate(self, task: RunTask, exit_code: int) -> None:
        record = asdict(evaluate_gate(task.run_dir))
        if exit_code:
            record.update(passed=False, exit_code=exit_code)
        self.gates[task.name] = record
        atomic_json(self.out / "step0" / f"{task.name}_gate.json", record)
        self.log.write("step0", "decision", run=task.name, passed=record["passed"])
        if task.name == round3.STEP0_TCN and not record["passed"]:
            atomic_json(
                self.out / "STOPPED.json", {"reason": "tcn_store gate failed", "gate": record}
            )

    def _speed_result(self, task: RunTask, exit_code: int) -> None:
        self.probe = probe_result(task, exit_code)
        atomic_json(self.out / "step1" / "w2_speed.json", self.probe)
        self.log.write("w2_probe", "done", **self.probe)
        if not self.probe["passed"]:
            atomic_json(
                self.out / "STOPPED_N3.json", {"reason": "W2 speed probe failed", **self.probe}
            )

    def _record_finished(self, task: RunTask, exit_code: int, running: RunningTask | None) -> None:
        done = read_object(task.run_dir / "DONE.json")
        if task.kind != "probe" and not done:
            exit_code = exit_code or 1
        status = "done" if exit_code == 0 else "interrupted" if self.stop.is_set() else "failed"
        previous = self.status.get(task.name, {})
        self.status[task.name] = {
            "status": status,
            "exit_code": exit_code,
            "wall_time_s": (
                round(time.time() - running.start_s, 2)
                if running
                else previous.get("wall_time_s", done.get("elapsed_s"))
            ),
            "job_id": os.environ.get("SLURM_JOB_ID") if running else previous.get("job_id"),
        }
        self.log.write(task.kind, status, run=task.name, **self.status[task.name])
        if status == "interrupted":
            return
        if task.kind == "gate":
            self._gate(task, exit_code)
        if task.kind == "probe":
            self._speed_result(task, exit_code)
        elif status == "done":
            queue_run_report(self.reports, self.settings, task.run_dir)

    def _admit(self) -> None:
        if not self.gates.get(round3.STEP0_TCN, {}).get("passed"):
            return
        is_lru_ready = self.gates.get(round3.STEP0_LRU, {}).get("passed")
        candidates = [
            task
            for task in self.tasks.values()
            if task.kind == "main" and self.settings.selects(task.name)
        ]
        needs_probe = any(task.name.startswith("N3_") for task in candidates)
        if needs_probe and not self.probe:
            candidates.append(self.tasks[PROBE_NAME])
        active = {task.name for task in self.queue} | {run.task.name for run in self.pool.running}
        for task in candidates:
            if task.name in self.status or task.name in active:
                continue
            if task.config["arch"] == "lru" and not is_lru_ready:
                continue
            if task.kind == "main" and task.name.startswith("N3_"):
                if not self.probe.get("passed"):
                    continue
                task = make_task(
                    self.settings,
                    task.config,
                    task.kind,
                    w2_updates_per_s=self.probe["updates_per_s"],
                )
                self.tasks[task.name] = task
            self._enqueue(task)

    def _start_ready(self) -> None:
        for task in sorted(self.queue, key=task_priority):
            if self.stop.is_set():
                break
            if not has_ram_for_run(len(self.pool.running), is_dry=self.settings.workers.is_dry):
                break
            device = self.pool.device_for(task)
            remaining_s = self.settings.workers.walltime_end_s - time.time()
            if device is None or remaining_s < task.expected_s + WALLTIME_MARGIN_S:
                continue
            persist_config(task)
            self.pool.start(task, device)
            self.queue.remove(task)
            self.log.write(
                task.kind, "start", run=task.name, device=device, expected_s=task.expected_s
            )

    def _finished(self) -> None:
        for running, code in self.pool.finished():
            self._record_finished(running.task, code, running)
        self.reports.pump()

    def _schedule(self) -> None:
        for name in (round3.STEP0_TCN, round3.STEP0_LRU):
            self._enqueue(self.tasks[name])
        while not self.stop.is_set():
            self._finished()
            self._admit()
            self._start_ready()
            if not self.pool.running:
                if self.queue:
                    self.stop.set()
                break
            if self.settings.workers.walltime_end_s - time.time() <= WALLTIME_MARGIN_S:
                self.stop.set()
            self.stop.wait(POLL_S)

    def _finish(self, provenance: dict) -> int:
        tcn_passed = self.gates.get(round3.STEP0_TCN, {}).get("passed")
        lru_passed = self.gates.get(round3.STEP0_LRU, {}).get("passed")
        step0 = dict(
            gates=self.gates, n4_eligible=lru_passed, n4_admitted=bool(tcn_passed and lru_passed)
        )
        atomic_json(self.out / "step0" / "summary.json", step0)
        for task in self.tasks.values():
            if (
                task.kind == "main"
                and self.settings.selects(task.name)
                and task.name not in self.status
            ):
                self.status[task.name] = {"status": "pending" if self.stop.is_set() else "skipped"}
        rows = [
            run_row(self.tasks[name], status, self.gates.get(name))
            for name, status in sorted(self.status.items())
        ]
        write_job_tables(
            self.out,
            rows,
            dict(
                **provenance,
                node=socket.gethostname(),
                step0=step0,
                w2_speed=self.probe,
                reports=self.reports.results,
                interrupted=self.stop.is_set(),
            ),
        )
        self.log.write("job", "interrupted" if self.stop.is_set() else "done", **step0)
        if self.stop.is_set():
            return 143
        return int(
            any(item["status"] == "failed" for item in self.status.values())
            or any(self.reports.results.values())
        )

    def _shutdown(self) -> None:
        self.pool.terminate()
        report_processes = [process for _, process in self.reports.running]
        for process in report_processes:
            if process.poll() is None:
                process.terminate()
        processes = [run.process for run in self.pool.running] + report_processes
        until_s = time.monotonic() + STOP_GRACE_S
        while any(process.poll() is None for process in processes) and time.monotonic() < until_s:
            time.sleep(POLL_S)
        for process in processes:
            if process.poll() is None:
                process.kill()
            process.wait()
        for running, code in self.pool.finished():
            self._record_finished(running.task, code, running)

    def run(self) -> int:
        """Resume durable stages, run the gated comparison, and collect job reports."""
        self.out.joinpath("step0").mkdir(parents=True, exist_ok=True)
        provenance = self._preflight()
        self._restore()
        self.monitor.start()
        try:
            self._schedule()
            while (self.reports.pending or self.reports.running) and not self.stop.is_set():
                self.reports.pump()
                self.stop.wait(POLL_S)
        except BaseException:
            self.stop.set()
            raise
        finally:
            if self.stop.is_set():
                self._shutdown()
            self.monitor.stop()
        return self._finish(provenance)

    def _restore(self) -> None:
        if self.log.is_done("w2_probe"):
            self.probe = read_object(self.out / "step1" / "w2_speed.json")
        for record in self.log.records():
            if record["event"] == "done" and record.get("run") in self.tasks:
                self.status[record["run"]] = {
                    name: record[name] for name in ("status", "exit_code", "wall_time_s", "job_id")
                }
        # Re-derive admission and report state from the durable outputs.
        self.status = {
            name: status
            for name, status in self.status.items()
            if name != PROBE_NAME and self._path_exists(self.tasks[name])
        }
        for name in list(self.status):
            task = self.tasks[name]
            if task.kind == "main":
                status = self.status.pop(name)
                if self.settings.selects(name):
                    self._record_finished(task, status["exit_code"], None)
