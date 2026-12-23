"""Telemetry for S2 job 1 (contract E): cards, node and scheduler progress -> telemetry.csv.

Every 5 s, per card, utilisation, memory and power from nvidia-smi (a stub row with source "stub"
when there is no nvidia-smi), plus the node (load, RAM) and the scheduler's progress (updates/s of
the live runs, GPU work left, projected finish), appended to telemetry.csv in the job folder.

The judge of the job is updates/s and the finish time, not % memory (test plan 20.2); the report
draws both.
"""

import contextlib
import csv
import os
import subprocess
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

FIELDS = [
    "time", "t_s", "gpu", "source", "util_pct", "mem_used_mib", "mem_total_mib", "power_w",
    "load1", "ram_used_gb", "running", "pending", "gpu_runs", "ups", "gpu_work_left_s",
    "projected_finish_s",
]  # fmt: skip
PROGRESS_FIELDS = (
    "running", "pending", "gpu_runs", "ups", "gpu_work_left_s", "projected_finish_s"
)  # fmt: skip
QUERY = "index,utilization.gpu,memory.used,memory.total,power.draw"
QUERY_FIELD_COUNT = 5
KIB_PER_GIB = 2**20
TEXT_COLUMNS = ("time", "source")
JOIN_EXTRA_S = 5


def nvidia_smi(timeout_s: float = 10) -> list[dict[str, float]] | None:
    """Return one row per card {gpu, util_pct, mem_used_mib, mem_total_mib, power_w}.

    None when nvidia-smi is missing or fails.
    """
    try:
        process = subprocess.run(
            ["nvidia-smi", f"--query-gpu={QUERY}", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if process.returncode != 0:
        return None
    return parse_nvidia_smi(process.stdout)


def number_or_nan(text: str) -> float:
    """Return text as a float, nan when it is not a number (e.g. "[N/A]")."""
    try:
        return float(text)
    except ValueError:
        return float("nan")


def parse_nvidia_smi(text: str) -> list[dict[str, float]]:
    """Return one dict per card of `nvidia-smi --query-gpu=QUERY --format=csv,noheader,nounits`.

    A line with fewer than 5 fields is skipped; a field that is not a number is nan.
    """
    rows = []
    for line in text.strip().splitlines():
        fields = [field.strip() for field in line.split(",")]
        if len(fields) < QUERY_FIELD_COUNT:
            continue
        rows.append(
            {
                "gpu": int(number_or_nan(fields[0])),
                "util_pct": number_or_nan(fields[1]),
                "mem_used_mib": number_or_nan(fields[2]),
                "mem_total_mib": number_or_nan(fields[3]),
                "power_w": number_or_nan(fields[4]),
            }
        )
    return rows


def node_info() -> dict[str, float]:
    """Return the node load (1 min) and RAM in use (GiB), nan where /proc is unreadable."""
    info = {"load1": float("nan"), "ram_used_gb": float("nan")}
    try:
        info["load1"] = os.getloadavg()[0]
        memory_kib = {}
        with open("/proc/meminfo") as file:
            for line in file:
                name, value = line.split(":", 1)
                memory_kib[name] = int(value.split()[0])
        used_kib = memory_kib["MemTotal"] - memory_kib["MemAvailable"]
        info["ram_used_gb"] = round(used_kib / KIB_PER_GIB, 2)
    except (OSError, KeyError, ValueError):
        pass
    return info


def stub_rows(gpus: list[int]) -> list[dict[str, float]]:
    """Return one row per card with every measured value nan (no nvidia-smi)."""
    nan = float("nan")
    return [
        {"gpu": gpu, "util_pct": nan, "mem_used_mib": nan, "mem_total_mib": nan, "power_w": nan}
        for gpu in gpus
    ]


@dataclass(frozen=True)
class TelemetrySettings:
    """How the sampler samples: every_s period, smi source of card rows, t0 time base (s)."""

    every_s: float = 5.0
    smi: Callable[[], list[dict] | None] = nvidia_smi
    t0: float | None = None


class Telemetry:
    """Background sampler of the cards, the node and the scheduler's progress -> telemetry.csv.

    progress: fn() -> dict (Scheduler.progress); gpus: cards to write stub rows for.
    """

    def __init__(
        self,
        out: str | Path,
        gpus: tuple[int, ...] | list[int] = (0,),
        progress: Callable[[], dict] | None = None,
        settings: TelemetrySettings | None = None,
    ) -> None:
        settings = settings or TelemetrySettings()
        self.path = Path(out) / "telemetry.csv"
        self.gpus, self.every, self.progress = list(gpus), float(settings.every_s), progress
        self.smi = settings.smi
        self.t0 = settings.t0 or time.time()
        self._stop = threading.Event()
        self._th = None
        self.samples = 0

    def progress_now(self) -> dict[str, Any]:
        """Return the scheduler's progress ({} without one, or when it fails)."""
        if self.progress is None:
            return {}
        try:
            return self.progress() or {}
        except Exception:  # telemetry never stops the job
            return {}

    def sample(self) -> list[dict[str, Any]]:
        """Append one row per card to telemetry.csv; return the rows."""
        now = time.time()
        card_rows = self.smi()
        node = node_info()
        progress = self.progress_now()
        progress_values = {name: progress.get(name) for name in PROGRESS_FIELDS}
        rows = [
            {
                "time": time.strftime("%H:%M:%S", time.localtime(now)),
                "t_s": round(now - self.t0, 2),
                "source": "nvidia-smi" if card_rows else "stub",
                **card,
                **node,
                **progress_values,
            }
            for card in (card_rows or stub_rows(self.gpus))
        ]
        is_new = not self.path.exists()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.path, "a", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=FIELDS, extrasaction="ignore")
            if is_new:
                writer.writeheader()
            writer.writerows(rows)
        self.samples += 1
        return rows

    def _loop(self) -> None:
        while not self._stop.is_set():
            started_s = time.time()
            with contextlib.suppress(Exception):  # a failed sample is skipped, the next one runs
                self.sample()
            self._stop.wait(max(0.0, self.every - (time.time() - started_s)))

    def start(self) -> "Telemetry":
        """Start the sampler thread (once); return self."""
        if self._th is None:
            self._th = threading.Thread(target=self._loop, daemon=True, name="s2telemetry")
            self._th.start()
        return self

    def stop(self) -> None:
        """Stop the sampler and wait for its thread (at most one period + 5 s)."""
        self._stop.set()
        if self._th is not None:
            self._th.join(timeout=self.every + JOIN_EXTRA_S)


def read(path: str | Path) -> list[dict[str, Any]]:
    """Return telemetry.csv rows with numbers as floats (blank or "None" -> nan)."""
    path = Path(path)
    if not path.exists():
        return []
    rows = []
    with open(path) as file:
        for raw_row in csv.DictReader(file):
            row = {}
            for name, value in raw_row.items():
                if name in TEXT_COLUMNS:
                    row[name] = value
                    continue
                try:
                    row[name] = float(value) if value not in ("", "None") else float("nan")
                except ValueError:
                    row[name] = float("nan")
            rows.append(row)
    return rows
