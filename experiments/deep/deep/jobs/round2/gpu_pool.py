"""Run training processes on the GPUs: one shared queue, each run takes a share of one GPU."""

import json
import os
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from deep.jobs.round2.settings import JobSettings

SHARE_TOLERANCE = 1e-6


@dataclass
class RunTask:
    """One training run: its config, folder, share of a GPU and expected GPU time."""

    name: str
    config: dict[str, Any]
    run_dir: Path
    gpu_share: float = 1.0
    expected_s: float = 0.0
    kind: str = "main"  # "main", "fill" or "smoke"
    command: list[str] | None = None  # a non-training GPU task (e.g. the long-run check)


@dataclass
class RunningTask:
    """A started task: its process, device and start time."""

    task: RunTask
    process: subprocess.Popen
    device: str
    start_s: float = field(default_factory=time.time)


class GpuPool:
    """Start tasks where a GPU has room; report finished ones. One process per task."""

    def __init__(self, settings: JobSettings) -> None:
        self.settings = settings
        self.running: list[RunningTask] = []

    def free_share(self, device: str) -> float:
        """Return the unused share of a device (1.0 when nothing runs there)."""
        used = sum(item.task.gpu_share for item in self.running if item.device == device)
        return 1.0 - used

    def device_for(self, task: RunTask) -> str | None:
        """Return the device with the most free share that fits the task, or None."""
        best = max(self.settings.devices, key=self.free_share)
        return best if self.free_share(best) + SHARE_TOLERANCE >= task.gpu_share else None

    def start(self, task: RunTask, device: str) -> RunningTask:
        """Launch the task's process on the device; its output goes to RUN_DIR/process.log."""
        task.run_dir.mkdir(parents=True, exist_ok=True)
        if task.command is not None:
            command = [device if part == "DEVICE" else part for part in task.command]
        else:
            command = self._training_command(task, device)
        environment = {
            **os.environ,
            "OMP_NUM_THREADS": str(self.settings.threads_per_run),
            "MKL_NUM_THREADS": str(self.settings.threads_per_run),
            "PYTHONUNBUFFERED": "1",
        }
        log = open(task.run_dir / "process.log", "a")  # noqa: SIM115 - closed with the process
        process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, env=environment)
        running = RunningTask(task, process, device)
        self.running.append(running)
        return running

    def _training_command(self, task: RunTask, device: str) -> list[str]:
        config_path = task.run_dir / "run_config.json"
        with open(config_path, "w") as file:
            json.dump(task.config, file, indent=1)
        return [
            self.settings.python,
            "-m",
            "deep.jobs.round2.run_process",
            "--config",
            str(config_path),
            "--pack",
            str(self.settings.pack),
            "--split",
            str(self.settings.split),
            "--out",
            str(task.run_dir),
            "--device",
            device,
        ]

    def finished(self) -> list[tuple[RunningTask, int]]:
        """Remove and return the tasks whose process ended, with their exit codes."""
        ended = [(item, item.process.poll()) for item in self.running]
        ended = [(item, code) for item, code in ended if code is not None]
        for item, _ in ended:
            self.running.remove(item)
        return ended

    def wait_all(self, poll_s: float = 5.0) -> list[tuple[RunningTask, int]]:
        """Block until every running task ended; return them all."""
        done = []
        while self.running:
            done += self.finished()
            time.sleep(poll_s)
        return done

    def terminate(self) -> None:
        """Send SIGTERM to every running task (the walltime trap)."""
        for item in self.running:
            item.process.terminate()


def python_executable() -> str:
    """Return the interpreter running this job (the synced venv's python)."""
    return sys.executable
