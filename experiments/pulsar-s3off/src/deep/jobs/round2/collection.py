"""Round 3 collection on the node's spare cores, in parallel with training (B3).

The collector runs in batches of `episodes_per_batch` episodes (one folder each, its own seed), so a
stop at the end of training loses at most one batch. The whole process group is paused (SIGSTOP)
while node RAM is above the ceiling (default 85 %) and resumed 5 points below. Each batch's line in
collection.jsonl holds its
episodes, wall time and episodes per hour.
"""

import contextlib
import json
import os
import signal
import subprocess
import threading
import time
from collections.abc import Callable
from pathlib import Path

from deep.jobs.round2.node_monitor import NodeMonitor
from deep.jobs.round2.settings import CollectionSettings

RAM_RESUME_GAP = 0.05  # resume 5 points below the ceiling, so it does not flap
GUARD_PERIOD_S = 10.0


def batch_command(settings: CollectionSettings, batch_index: int, worker_count: int) -> list[str]:
    """Return the collector command of one batch (the prefix holds python, scripts and drivers)."""
    assert settings.out_dir is not None
    return [
        *settings.command_prefix,
        "--out",
        str(settings.out_dir / f"{settings.batch_prefix}_{batch_index:04d}"),
        "--episodes",
        str(settings.episodes_per_batch),
        "--workers",
        str(worker_count),
        "--seed",
        str(settings.first_seed + 10_000 * batch_index),
    ]


def folder_episodes(folder: Path) -> int:
    """Count the episodes listed in a collect folder's part_*.json files."""
    count = 0
    for path in folder.glob("part_*.json"):
        try:
            with open(path) as file:
                count += len(json.load(file)["episodes"])
        except (OSError, ValueError, KeyError):
            continue  # a part being written right now
    return count


def collected_episodes(out_dir: Path, batch_prefix: str = "s2_round3_batch") -> int:
    """Count episodes written so far over every batch folder."""
    return sum(folder_episodes(folder) for folder in out_dir.glob(f"{batch_prefix}_*"))


class CollectionRunner:
    """Background thread: batch after batch until stopped or the target count is reached."""

    def __init__(
        self, settings: CollectionSettings, monitor: NodeMonitor, worker_count: Callable[[], int]
    ) -> None:
        self.settings, self.monitor, self.worker_count = settings, monitor, worker_count
        self.is_enabled = bool(settings.command_prefix) and settings.out_dir is not None
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._process: subprocess.Popen | None = None
        self._is_paused = False
        self._is_started = False

    def start(self) -> None:
        """Start collecting in the background (no-op when the collection is off)."""
        if self.is_enabled and not self._is_started:
            self._is_started = True
            assert self.settings.out_dir is not None
            self.settings.out_dir.mkdir(parents=True, exist_ok=True)
            self._thread.start()

    def is_alive(self) -> bool:
        """Return whether the batch loop still runs."""
        return self._thread.is_alive()

    def stop(self) -> None:
        """Stop after ending the running batch (SIGTERM to its process group)."""
        self._stop.set()
        if self._process is not None and self._process.poll() is None:
            self._signal(signal.SIGCONT)
            self._signal(signal.SIGTERM)
        if self._thread.is_alive():
            self._thread.join(timeout=120)

    def _loop(self) -> None:
        assert self.settings.out_dir is not None
        batch_index = len(list(self.settings.out_dir.glob(f"{self.settings.batch_prefix}_*")))
        failed_in_a_row = 0
        while not self._stop.is_set() and not self._is_target_reached():
            if failed_in_a_row >= self.settings.max_failed_batches:
                self._write_stop(f"{failed_in_a_row} batches failed in a row: see batch logs")
                return
            workers = max(1, self.worker_count())
            command = batch_command(self.settings, batch_index, workers)
            start_s = time.time()
            log = open(self.settings.out_dir / f"batch_{batch_index:04d}.log", "a")  # noqa: SIM115
            niced = ["nice", "-n", str(self.settings.niceness), *command]
            self._process = subprocess.Popen(
                niced, stdout=log, stderr=subprocess.STDOUT, start_new_session=True
            )
            while self._process.poll() is None and not self._stop.is_set():
                self._guard_ram()
                time.sleep(GUARD_PERIOD_S)
            code = self._process.wait()
            log.close()
            episodes = self._write_batch(batch_index, workers, code, time.time() - start_s)
            # A batch that "succeeds" with no episode is a failure too (1 Dec: a collector that
            # only imported and exited 0 ran 1,840 empty batches).
            is_failed = code != 0 or episodes == 0
            failed_in_a_row = failed_in_a_row + 1 if is_failed and not self._stop.is_set() else 0
            batch_index += 1

    def _guard_ram(self) -> None:
        share = self.monitor.latest.ram_share
        ceiling = self.settings.ram_ceiling_share
        if not self._is_paused and share > ceiling:
            self._signal(signal.SIGSTOP)
            self._is_paused = True
        elif self._is_paused and share < ceiling - RAM_RESUME_GAP:
            self._signal(signal.SIGCONT)
            self._is_paused = False

    def _signal(self, signal_number: int) -> None:
        if self._process is not None:
            with contextlib.suppress(ProcessLookupError):
                os.killpg(self._process.pid, signal_number)

    def _is_target_reached(self) -> bool:
        target = self.settings.target_episodes
        assert self.settings.out_dir is not None
        prefix = self.settings.batch_prefix
        return bool(target) and collected_episodes(self.settings.out_dir, prefix) >= target

    def _write_stop(self, reason: str) -> None:
        assert self.settings.out_dir is not None
        with open(self.settings.out_dir / "collection.jsonl", "a") as file:
            file.write(json.dumps({"stopped": reason}) + "\n")

    def _write_batch(self, batch_index: int, workers: int, code: int, wall_s: float) -> int:
        """Append the batch record to collection.jsonl and return the batch's episode count."""
        assert self.settings.out_dir is not None
        folder = self.settings.out_dir / f"{self.settings.batch_prefix}_{batch_index:04d}"
        episodes = folder_episodes(folder)
        record = dict(
            batch=batch_index,
            workers=workers,
            exit_code=code,
            wall_s=round(wall_s, 1),
            episodes=episodes,
            episodes_per_hour=round(3600 * episodes / max(wall_s, 1), 1),
            total_episodes=collected_episodes(self.settings.out_dir, self.settings.batch_prefix),
        )
        with open(self.settings.out_dir / "collection.jsonl", "a") as file:
            file.write(json.dumps(record) + "\n")
        return episodes
