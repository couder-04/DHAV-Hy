"""Start, log and stop the chain's child processes (each in its own process group)."""

import contextlib
import os
import signal
import subprocess
import threading
from dataclasses import dataclass, field
from pathlib import Path


@dataclass(frozen=True)
class Placement:
    """Where a child runs: cores (taskset list, empty = inherited), niceness, GPU and log."""

    log_path: Path
    cores: str = ""
    niceness: int = 0
    visible_gpu: str | None = None  # "cuda:1" -> CUDA_VISIBLE_DEVICES=1


@dataclass
class Children:
    """Track live children so one stop request reaches all of them."""

    processes: list[subprocess.Popen] = field(default_factory=list)
    lock: threading.RLock = field(default_factory=threading.RLock)
    is_stopping: threading.Event = field(default_factory=threading.Event)

    def start(self, command: list[str], placement: Placement) -> subprocess.Popen:
        """Start ``command`` pinned and niced as placed; its output goes to the log file."""
        prefix = ["taskset", "-c", placement.cores] if placement.cores else []
        if placement.niceness:
            prefix += ["nice", "-n", str(placement.niceness)]
        environment = dict(os.environ)
        if placement.visible_gpu is not None and placement.visible_gpu.startswith("cuda:"):
            index = int(placement.visible_gpu.split(":", 1)[1])
            visible = environment.get("CUDA_VISIBLE_DEVICES")
            environment["CUDA_VISIBLE_DEVICES"] = (
                visible.split(",")[index] if visible else str(index)
            )
        placement.log_path.parent.mkdir(parents=True, exist_ok=True)
        with placement.log_path.open("a", encoding="utf-8") as log:
            process = subprocess.Popen(
                [*prefix, *command],
                stdout=log,
                stderr=subprocess.STDOUT,
                env=environment,
                start_new_session=True,
            )
        with self.lock:
            self.processes.append(process)
            if self.is_stopping.is_set():
                with contextlib.suppress(ProcessLookupError):
                    os.killpg(process.pid, signal.SIGTERM)
        return process

    def run(self, command: list[str], placement: Placement) -> int:
        """Run ``command`` to its end (or until a stop) and return its exit code."""
        process = self.start(command, placement)
        return process.wait()

    def stop(self) -> None:
        """Forward SIGTERM to every live child's process group."""
        self.is_stopping.set()
        with self.lock:
            for process in self.processes:
                if process.poll() is None:
                    with contextlib.suppress(ProcessLookupError):
                        os.killpg(process.pid, signal.SIGTERM)
