"""Node telemetry for the round 2 job: GPU memory and use, RAM, CPU load, every 30 s."""

import csv
import os
import subprocess
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

SAMPLE_PERIOD_S = 30.0
GPU_QUERY = "index,memory.used,memory.total,utilization.gpu"


@dataclass
class GpuSample:
    """One nvidia-smi reading of one GPU (MiB, percent)."""

    index: int
    memory_used_mib: float
    memory_total_mib: float
    utilisation_percent: float


@dataclass
class NodeSnapshot:
    """The latest node reading, read by the scheduler and the collection guard."""

    time_s: float = 0.0
    ram_share: float = 0.0
    load_1min: float = 0.0
    gpus: list[GpuSample] = field(default_factory=list)


def ram_share() -> float:
    """Return the used share of node RAM: (MemTotal - MemAvailable) / MemTotal (/proc/meminfo)."""
    values = {}
    with open("/proc/meminfo") as file:
        for line in file:
            name, amount = line.split(":", 1)
            values[name] = float(amount.split()[0])
    return 1.0 - values["MemAvailable"] / values["MemTotal"]


def gpu_samples() -> list[GpuSample]:
    """Return one sample per GPU, or [] where nvidia-smi is missing (CPU dry runs)."""
    try:
        text = subprocess.run(
            ["nvidia-smi", f"--query-gpu={GPU_QUERY}", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=20,
            check=True,
        ).stdout
    except (OSError, subprocess.SubprocessError):
        return []
    samples = []
    for line in text.strip().splitlines():
        index, used, total, utilisation = (part.strip() for part in line.split(","))
        samples.append(GpuSample(int(index), float(used), float(total), float(utilisation)))
    return samples


class NodeMonitor:
    """Background sampler: writes telemetry/node.csv and gpu.csv, keeps the latest snapshot."""

    def __init__(self, out_dir: Path, period_s: float = SAMPLE_PERIOD_S) -> None:
        self.directory = out_dir / "telemetry"
        self.directory.mkdir(parents=True, exist_ok=True)
        self.period_s = period_s
        self.latest = NodeSnapshot()
        self.peak_gpu_memory_mib: dict[int, float] = {}
        self.peak_ram_share = 0.0
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, daemon=True)

    def start(self) -> None:
        """Take a first sample now, then sample every period in the background."""
        self.sample()
        self._thread.start()

    def stop(self) -> None:
        """End the sampler thread."""
        self._stop.set()

    def reset_peaks(self) -> None:
        """Forget the GPU memory and RAM peaks (the smoke stage measures one packing at a time)."""
        self.peak_gpu_memory_mib = {}
        self.peak_ram_share = 0.0

    def sample(self) -> NodeSnapshot:
        """Read the node once, append it to the CSV files and return it."""
        snapshot = NodeSnapshot(time.time(), ram_share(), os.getloadavg()[0], gpu_samples())
        self.latest = snapshot
        self.peak_ram_share = max(self.peak_ram_share, snapshot.ram_share)
        _append(
            self.directory / "node.csv",
            ["time_s", "ram_share", "load_1min"],
            [round(snapshot.time_s, 1), round(snapshot.ram_share, 4), snapshot.load_1min],
        )
        for gpu in snapshot.gpus:
            peak = self.peak_gpu_memory_mib.get(gpu.index, 0.0)
            self.peak_gpu_memory_mib[gpu.index] = max(peak, gpu.memory_used_mib)
            _append(
                self.directory / "gpu.csv",
                ["time_s", "gpu", "memory_used_mib", "memory_total_mib", "utilisation_percent"],
                [
                    round(snapshot.time_s, 1),
                    gpu.index,
                    gpu.memory_used_mib,
                    gpu.memory_total_mib,
                    gpu.utilisation_percent,
                ],
            )
        return snapshot

    def _loop(self) -> None:
        while not self._stop.wait(self.period_s):
            self.sample()


def _append(path: Path, header: list[str], row: list) -> None:
    is_new = not path.exists()
    with open(path, "a", newline="") as file:
        writer = csv.writer(file)
        if is_new:
            writer.writerow(header)
        writer.writerow(row)
