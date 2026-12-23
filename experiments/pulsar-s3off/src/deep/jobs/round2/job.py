"""The S2 round 2 node job: pre-flight, smoke, 99 runs in one GPU queue, collection, fill, reports.

Stages log to OUT/stages.jsonl; a resubmit skips finished stages and finished runs (the trainer
resumes the rest from its checkpoints).
"""

import json
import time
from pathlib import Path
from typing import Any

from deep.experiments import round2
from deep.jobs.round2.collection import CollectionRunner
from deep.jobs.round2.fill import FillPlanner
from deep.jobs.round2.gpu_pool import GpuPool, RunningTask, RunTask
from deep.jobs.round2.node_monitor import NodeMonitor
from deep.jobs.round2.pairing import arms_without_clear_win, write_job_pairwise
from deep.jobs.round2.preflight import check_inputs
from deep.jobs.round2.reports import (
    ReportQueue,
    data_table_command,
    reference_command,
    report_command,
)
from deep.jobs.round2.settings import FILL_STOP_BEFORE_END_S, JobSettings
from deep.jobs.round2.smoke import BaseSpeed, SmokeStage, load_packing

POLL_S = 10.0
END_MARGIN_S = 900.0  # a fill run must be expected to end 15 min before the walltime
FILL_CHECK_S = 600.0  # recompute the mid-job pairwise for fill item 1 every 10 min


def merged(config: dict[str, Any], overrides: dict[str, Any]) -> dict[str, Any]:
    """Return config with overrides applied one level deep (dicts merged, other values replaced)."""
    result = json.loads(json.dumps(config))
    for key, value in overrides.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = {**result[key], **value}
        else:
            result[key] = value
    return result


def task_for(
    config: dict[str, Any], settings: JobSettings, speeds: dict[str, BaseSpeed], kind: str
) -> RunTask:
    """Return the run task: share 1/k of a GPU and expected time from the smoke speeds."""
    config = merged(config, settings.config_overrides)
    speed = speeds.get(config["arch"]) or speeds.get("tcn") or BaseSpeed()
    chosen = [wave for wave in speed.waves if wave["runs_per_gpu"] == speed.chosen_runs_per_gpu]
    packed = chosen[-1]["updates_per_s"] if chosen else []
    updates_per_s = (min(packed) if packed else 0.0) or speed.alone_updates_per_s or 1.0
    expected_s = config["train"]["updates"] / updates_per_s
    run_dir = settings.out / ("runs" if kind == "main" else "fill_runs") / config["name"]
    share = 1.0 / speed.chosen_runs_per_gpu
    return RunTask(config["name"], config, run_dir, share, expected_s, kind)


class Round2Job:
    """One submission of the round 2 job."""

    def __init__(self, settings: JobSettings) -> None:
        from deep.jobs.round2.stage_log import StageLog  # noqa: PLC0415

        self.settings = settings
        self.log = StageLog(settings.out)
        self.monitor = NodeMonitor(settings.out, period_s=2.0 if settings.is_dry else 30.0)
        self.pool = GpuPool(settings)
        self.reports = ReportQueue(settings)
        self.collection = CollectionRunner(settings.collection, self.monitor, self._spare_cores)
        configs = round2.run_configs()
        if settings.run_names:
            configs = [config for config in configs if config["name"] in settings.run_names]
        self.main_configs = {config["name"]: config for config in configs}
        self.fill = FillPlanner(settings.fill.items, settings.out / "runs", self.main_configs)
        self.status: dict[str, dict[str, Any]] = {}

    def run(self) -> int:
        """Run every stage; return 0 when at least one main run finished."""
        self.monitor.start()
        self.log.write("preflight", "start")
        self.log.write("preflight", "done", **check_inputs(self.settings))
        self._start_data_tables()
        speeds = self._smoke()
        if self.settings.smoke_only:
            self.log.write("job", "done", smoke_only=True)
            return 0
        self.collection.start()
        self.log.write(
            "main", "start", runs=len(self.main_configs), collection=self.collection.is_enabled
        )
        self._schedule(speeds)
        self.collection.stop()
        self.log.write("collection", "done")
        return self._finish()

    def _start_data_tables(self) -> None:
        if self.log.is_done("data_tables"):
            return
        data_dir = self.settings.out / "report" / "data"
        self.reports.submit(
            "data_tables", data_table_command(self.settings), data_dir / "report.log"
        )
        reference = reference_command(self.settings)
        if reference is not None:
            log_path = self.settings.out / "report" / "reference_match" / "report.log"
            self.reports.submit("reference_match", reference, log_path)

    def _smoke(self) -> dict[str, BaseSpeed]:
        if self.log.is_done("smoke") and not self.settings.smoke.is_redo:
            return load_packing(self.settings.out)
        templates = {}
        for config in self.main_configs.values():
            tag = config["name"].removeprefix(config["arch"] + "_").rsplit("_s", 1)[0]
            if config["name"].endswith("_s0") and tag in ("base", "K5"):
                templates[config["arch"]] = merged(config, self.settings.config_overrides)
        self.log.write("smoke", "start", bases=sorted(templates))
        speeds = SmokeStage(self.settings, templates, self.monitor).measure(self.collection.start)
        estimate = self._estimate_s(speeds)
        self.log.write(
            "smoke",
            "done",
            packing={base: speed.chosen_runs_per_gpu for base, speed in speeds.items()},
            main_estimate_h=round(estimate / 3600, 2),
        )
        return speeds

    def _estimate_s(self, speeds: dict[str, BaseSpeed]) -> float:
        tasks = [
            task_for(config, self.settings, speeds, "main") for config in self.main_configs.values()
        ]
        gpu_seconds = sum(task.expected_s * task.gpu_share for task in tasks)
        return gpu_seconds / max(len(self.settings.devices), 1)

    def _schedule(self, speeds: dict[str, BaseSpeed]) -> None:
        """One shared queue, slowest first; fill only after every main run is placed."""
        queue = sorted(
            (
                task_for(config, self.settings, speeds, "main")
                for config in self.main_configs.values()
            ),
            key=lambda task: -task.expected_s,
        )
        fill_queue: list[tuple[int, RunTask]] = []
        last_fill_check = 0.0
        is_final_check_done = False
        while queue or fill_queue or self.pool.running or not is_final_check_done:
            if not queue and not fill_queue and not self.pool.running:
                last_fill_check, is_final_check_done = 0.0, True  # one last look for fill work
            for item, code in self.pool.finished():
                self._on_finished(item, code, fill_queue, speeds)
            queue = self._start_from(queue)
            if not queue and time.time() - last_fill_check > FILL_CHECK_S:
                last_fill_check = time.time()
                fill_queue += [
                    (rank, task_for(config, self.settings, speeds, "fill"))
                    for rank, config in self._fill_configs()
                ]
                fill_queue.sort(key=lambda pair: (pair[0], -pair[1].expected_s))
            if not queue:
                fill_queue = self._start_fill(fill_queue)
            self.reports.pump()
            if not queue and not self.pool.running and fill_queue and not self._can_start_fill():
                break
            time.sleep(POLL_S if not self.settings.is_dry else 0.5)
        self.log.write("main", "done", status=self.status)

    def _fill_configs(self) -> list[tuple[int, dict[str, Any]]]:
        configs = self.fill.static_tasks()
        pairs_dir = self.settings.out / "report" / "pairwise_midjob"
        try:
            write_job_pairwise(self.settings.out / "report" / "runs", pairs_dir)
        except Exception as error:  # a failed mid-job pairing skips item 1 for now
            self.log.write("fill", "pairwise_failed", error=f"{type(error).__name__}: {error}")
            return configs
        return configs + self.fill.extra_seed_tasks(arms_without_clear_win(pairs_dir / "wins.csv"))

    def _start_from(self, queue: list[RunTask]) -> list[RunTask]:
        """Start queued main runs while a GPU has room; return those still waiting."""
        waiting = []
        for task in queue:
            device = self.pool.device_for(task)
            if device is None:
                waiting.append(task)
                continue
            self.pool.start(task, device)
            self.log.write(
                "run",
                "start",
                name=task.name,
                device=device,
                kind=task.kind,
                gpu_share=round(task.gpu_share, 3),
                expected_h=round(task.expected_s / 3600, 2),
            )
        return waiting

    def _can_start_fill(self) -> bool:
        left_s = self.settings.walltime_end_s - time.time()
        ceiling = self.settings.collection.ram_ceiling_share
        return left_s > FILL_STOP_BEFORE_END_S and self.monitor.latest.ram_share < ceiling

    def _start_fill(self, fill_queue: list[tuple[int, RunTask]]) -> list[tuple[int, RunTask]]:
        waiting = []
        for rank, task in fill_queue:
            ends_in_time = (
                time.time() + task.expected_s < self.settings.walltime_end_s - END_MARGIN_S
            )
            device = self.pool.device_for(task) if self._can_start_fill() else None
            if device is None or not ends_in_time:
                if ends_in_time:
                    waiting.append((rank, task))
                else:
                    self.log.write(
                        "fill", "skipped", name=task.name, reason="would not end before walltime"
                    )
                continue
            self.pool.start(task, device)
            self.log.write("run", "start", name=task.name, device=device, kind="fill")
        return waiting

    def _on_finished(self, item: RunningTask, code: int, fill_queue: list, speeds: dict) -> None:
        task = item.task
        elapsed_s = round(time.time() - item.start_s, 1)
        self.status[task.name] = dict(
            kind=task.kind, exit_code=code, elapsed_s=elapsed_s, device=item.device
        )
        self.log.write(
            "run", "end", name=task.name, kind=task.kind, exit_code=code, elapsed_s=elapsed_s
        )
        if code != 0 or task.command is not None:
            return
        self.reports.submit_run(task.run_dir)
        long_run = self.fill.long_run_task(task.run_dir, self._long_run_command(task.run_dir))
        if long_run is not None:
            long_run.gpu_share = task.gpu_share
            fill_queue.append((3, long_run))

    def _long_run_command(self, run_dir: Path) -> list[str]:
        out_dir = self.settings.out / "fill_long_run" / run_dir.name
        return [
            self.settings.python,
            "-m",
            "deep.jobs.round2.long_run",
            "--run",
            str(run_dir),
            "--pack",
            str(self.settings.pack),
            "--split",
            str(self.settings.split),
            "--out",
            str(out_dir),
            "--device",
            "DEVICE",
        ]

    def _spare_cores(self) -> int:
        used = (
            len(self.pool.running) * self.settings.threads_per_run
            + self.settings.report_workers
            + 2
        )
        return self.settings.cpu_count - used

    def _finish(self) -> int:
        """Job tables: runs.csv / head_gains.csv over all runs, pairwise per switch, summary."""
        self.reports.wait()
        out = self.settings.out
        for folder, name in ((out / "runs", "job"), (out / "fill_runs", "fill")):
            if folder.exists():
                command = report_command(self.settings, folder, out / "report" / name, ("runs",))
                self.reports.submit(f"tables:{name}", command, out / "report" / name / "report.log")
        results = self.reports.wait()
        pairs = write_job_pairwise(out / "report" / "runs", out / "report" / "job")
        done = [
            name
            for name, entry in self.status.items()
            if entry["kind"] == "main" and entry["exit_code"] == 0
        ]
        summary = dict(
            status=self.status,
            reports=results,
            pairs=pairs,
            peak_gpu_memory_mib=self.monitor.peak_gpu_memory_mib,
        )
        with open(out / "report" / "job_summary.json", "w") as file:
            json.dump(summary, file, indent=1, default=str)
        self.log.write("job", "done", main_done=len(done), main_total=len(self.main_configs))
        self.monitor.stop()
        return 0 if done else 1
