"""Measure host RAM and GPU memory of running training runs for the round 4 admission rules.

Round 3 admitted runs by a fixed 62 GB per run (814208); with memory-mapped rows (M0.9) the
footprint is unknown, so round 4 starts ONE run, waits until it has trained (a metrics row exists,
so the data preparation peak is behind it) and then admits by the largest private RAM (RssAnon,
summed over the run's process tree) seen in any run so far, plus a margin. The figure only grows:
a later, larger peak (for example the prediction join at the end of a run) tightens the rule.
GPU memory per run is the trainer's logged peak (`gpu_mem_mb`, torch max_memory_allocated) plus
the same margin and a fixed CUDA context allowance.
"""

import json
import time
from pathlib import Path

from deep.jobs.round2.gpu_pool import RunningTask
from deep.jobs.round2.smoke import run_speed
from deep.training.checkpoint_io import atomic_json

RAM_MARGIN_SHARE = 0.25  # implementer choice: the probe sees training, not the prediction join
SAMPLE_PERIOD_S = 5.0
KIB_PER_GIB = 1024**2
MIB_PER_GIB = 1024
GPU_MARGIN_GB = 4.0  # implementer choice: MPS server and fragmentation headroom per GPU
CUDA_CONTEXT_GIB = 1.0  # implementer choice: context + allocator slack outside max_memory_allocated


def _children(pid: int) -> list[int]:
    found = []
    for task_dir in Path(f"/proc/{pid}/task").glob("*"):
        try:
            found += [int(text) for text in (task_dir / "children").read_text().split()]
        except OSError:
            continue  # the thread or process ended between listing and reading
    return found


def private_ram_gib(pid: int) -> float:
    """Return the summed RssAnon of a process and its descendants in GiB (0 if it ended)."""
    total_kib, pending = 0, [pid]
    while pending:
        current = pending.pop()
        try:
            status = Path(f"/proc/{current}/status").read_text()
        except OSError:
            continue
        for line in status.splitlines():
            if line.startswith("RssAnon:"):
                total_kib += int(line.split()[1])
        pending += _children(current)
    return total_kib / KIB_PER_GIB


def has_trained(run_dir: Path, min_updates: int = 0) -> bool:
    """Return whether a run has logged an update record at or past ``min_updates``."""
    path = run_dir / "metrics.jsonl"
    if not path.is_file() or path.stat().st_size == 0:
        return False
    if min_updates <= 0:
        return True
    with path.open(encoding="utf-8") as metrics:
        for line in metrics:
            try:
                if int(json.loads(line).get("update", 0)) >= min_updates:
                    return True
            except (ValueError, TypeError, AttributeError):
                continue  # a line being written right now
    return False


def peak_gpu_gib(run_dir: Path) -> float:
    """Return the largest logged gpu_mem_mb of a run in GiB (0 when none is logged yet)."""
    path = run_dir / "metrics.jsonl"
    if not path.is_file():
        return 0.0
    peak_mib = 0.0
    with path.open(encoding="utf-8") as metrics:
        for line in metrics:
            try:
                peak_mib = max(peak_mib, float(json.loads(line).get("gpu_mem_mb") or 0.0))
            except (ValueError, AttributeError):
                continue  # a line being written right now
    return peak_mib / MIB_PER_GIB


class RunRamProbe:
    """Track the peak private RAM per run; report the per-run figure once one run trained."""

    def __init__(self, record_path: Path, min_updates: int = 0) -> None:
        self.record_path = record_path
        self.min_updates = min_updates
        self.peak_gib_by_run: dict[str, float] = {}
        self.peak_gpu_gib_by_run: dict[str, float] = {}
        self.trained_runs: set[str] = set()
        self.updates_per_s_by_run: dict[str, float] = {}
        self._next_sample_s = 0.0

    def sample(self, running: list[RunningTask], *, is_forced: bool = False) -> None:
        """Read RssAnon of every running run (at most every SAMPLE_PERIOD_S seconds)."""
        if not is_forced and time.monotonic() < self._next_sample_s:
            return
        self._next_sample_s = time.monotonic() + SAMPLE_PERIOD_S
        is_changed = False
        for item in running:
            name = item.task.name
            used_gib = private_ram_gib(item.process.pid)
            if used_gib > self.peak_gib_by_run.get(name, 0.0):
                self.peak_gib_by_run[name] = used_gib
                is_changed = True
            if name not in self.trained_runs and has_trained(item.task.run_dir, self.min_updates):
                self.trained_runs.add(name)
                is_changed = True
            if name in self.trained_runs:
                # The real runs report their own speed (user, 1 Dec: no separate probe needed).
                updates_per_s, _ = run_speed(item.task.run_dir)
                is_changed |= self.updates_per_s_by_run.get(name) != updates_per_s
                self.updates_per_s_by_run[name] = updates_per_s
            gpu_gib = peak_gpu_gib(item.task.run_dir)
            if gpu_gib > self.peak_gpu_gib_by_run.get(name, 0.0):
                self.peak_gpu_gib_by_run[name] = gpu_gib
                is_changed = True
        if is_changed:
            atomic_json(
                self.record_path,
                {
                    "peak_rss_anon_gib_by_run": self.peak_gib_by_run,
                    "trained_runs": sorted(self.trained_runs),
                    "run_ram_gb": self.run_ram_gb(),
                    "peak_gpu_gib_by_run": self.peak_gpu_gib_by_run,
                    "run_gpu_gb": self.run_gpu_gb(),
                    "updates_per_s_by_run": self.updates_per_s_by_run,
                    "margin_share": RAM_MARGIN_SHARE,
                },
            )

    def run_ram_gb(self) -> float | None:
        """Return the per-run RAM for admission, or None while no run has trained yet."""
        measured = [self.peak_gib_by_run.get(name, 0.0) for name in self.trained_runs]
        if not measured or max(measured) <= 0:
            return None
        return max(self.peak_gib_by_run.values()) * (1 + RAM_MARGIN_SHARE)

    def run_gpu_gb(self) -> float | None:
        """Return the per-run GPU memory for admission, or None before a logged peak."""
        if not self.trained_runs or not self.peak_gpu_gib_by_run:
            return None
        return max(self.peak_gpu_gib_by_run.values()) * (1 + RAM_MARGIN_SHARE) + CUDA_CONTEXT_GIB


def has_gpu_room(runs_on_device: int, run_gpu_gb: float | None, gpu_memory_gb: float) -> bool:
    """Return whether one more run fits in the device memory (unknown peak: no extra check)."""
    if run_gpu_gb is None:
        return True
    return (runs_on_device + 1) * run_gpu_gb + GPU_MARGIN_GB <= gpu_memory_gb
