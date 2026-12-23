"""Smoke stage: speed and memory of each base alone and packed k per GPU (B, B3).

A base is packed k per GPU while the total speed (k x the slowest packed run) still rises and the
GPU stays under 90 % memory (rule "throughput", user 27 Nov: full GPU capacity); rule
"speed_floor" is brief B's line (each packed run >= 70 % of its alone speed). Alone speeds are
measured before the collection starts; packed speeds with it running, so the chosen packing
already includes the collection's load.
"""

import json
import statistics
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from deep.jobs.round2.gpu_pool import GpuPool, RunTask
from deep.jobs.round2.node_monitor import NodeMonitor
from deep.jobs.round2.settings import (
    GPU_MEMORY_CEILING_SHARE,
    SMOKE_BASES,
    SPEED_FLOOR_SHARE,
    JobSettings,
)


@dataclass
class BaseSpeed:
    """Measured speed of one base: alone, per packing, and the packing chosen."""

    alone_updates_per_s: float = 0.0
    chosen_runs_per_gpu: int = 1
    best_total_updates_per_s: float = 0.0  # runs per GPU x the slowest packed run's speed
    waves: list[dict[str, Any]] = field(default_factory=list)


def run_speed(run_dir: Path) -> tuple[float, float]:
    """Return (median updates/s after the first log step, peak gpu_mem_mb) from metrics.jsonl."""
    path = run_dir / "metrics.jsonl"
    if not path.exists():
        return 0.0, 0.0
    with open(path) as file:
        records = []
        for line in file:
            try:
                record = json.loads(line)
            except ValueError:
                continue  # a live trainer may still be writing the last line
            if isinstance(record, dict):
                records.append(record)
    speeds = [
        record["updates_per_s"] for record in records if record.get("updates_per_s") is not None
    ]
    speeds = speeds[1:] or speeds
    memory = [record.get("gpu_mem_mb") or 0.0 for record in records]
    return (statistics.median(speeds) if speeds else 0.0), (max(memory) if memory else 0.0)


def smoke_config(template: dict[str, Any], name: str, settings: JobSettings) -> dict[str, Any]:
    """Return the template run config shortened to the smoke budget under a new name."""
    config = json.loads(json.dumps(template))
    config["name"] = name
    config["train"]["updates"] = settings.smoke.updates
    config["train"]["log_every"] = settings.smoke.log_every
    return config


class SmokeStage:
    """Measure every smoke base on the node; write OUT/smoke/packing.json."""

    def __init__(
        self, settings: JobSettings, templates: dict[str, dict], monitor: NodeMonitor
    ) -> None:
        self.settings, self.templates, self.monitor = settings, templates, monitor
        self.directory = settings.out / "smoke" / time.strftime("%Y%m%d_%H%M%S")
        self.speeds = {base: BaseSpeed() for base in SMOKE_BASES if base in templates}

    def measure(self, start_collection: Callable[[], None]) -> dict[str, BaseSpeed]:
        """Alone speeds first (if probed), then start the collection, then the packings per base."""
        bases = list(self.speeds)
        smoke = self.settings.smoke
        counts = sorted(smoke.probe_counts or range(1, smoke.max_runs_per_gpu + 1))
        if counts[0] == 1:
            for pair in _pairs(bases, len(self.settings.devices)):
                self._wave({base: 1 for base in pair})
            counts = counts[1:]
        start_collection()
        open_bases = bases
        for runs_per_gpu in counts:
            if not open_bases:
                break
            for pair in _pairs(open_bases, len(self.settings.devices)):
                self._wave({base: runs_per_gpu for base in pair})
            open_bases = [
                base for base in open_bases if self.speeds[base].chosen_runs_per_gpu == runs_per_gpu
            ]
        self._write()
        return self.speeds

    def _wave(self, packing: dict[str, int]) -> None:
        """Run k copies of each base, one base per GPU, at the same time; record the result."""
        pool = GpuPool(self.settings)
        self.monitor.reset_peaks()
        tasks = {}
        for device, (base, count) in zip(self.settings.devices, packing.items(), strict=False):
            for copy_index in range(count):
                name = f"{base}_k{count}_{copy_index}"
                task = RunTask(
                    name,
                    smoke_config(self.templates[base], name, self.settings),
                    self.directory / name,
                    kind="smoke",
                )
                pool.start(task, device)
                tasks.setdefault(base, []).append((task, device))
        pool.wait_all()
        self.monitor.sample()
        for base, items in tasks.items():
            self._record(base, len(items), items)

    def _record(self, base: str, count: int, items: list[tuple[RunTask, str]]) -> None:
        speeds = [run_speed(task.run_dir)[0] for task, _ in items]
        device_index = int(items[0][1].split(":")[-1]) if ":" in items[0][1] else 0
        peak_mib = self.monitor.peak_gpu_memory_mib.get(device_index, 0.0)
        total_mib = next(
            (gpu.memory_total_mib for gpu in self.monitor.latest.gpus if gpu.index == device_index),
            0.0,
        )
        record = self.speeds[base]
        if count == 1:
            record.alone_updates_per_s = speeds[0]
        total_updates_per_s = count * min(speeds) if speeds else 0.0
        floor = SPEED_FLOOR_SHARE * record.alone_updates_per_s
        if self.settings.smoke.packing_rule == "throughput":  # user, 27 Nov: full GPU capacity
            is_fast_enough = total_updates_per_s > record.best_total_updates_per_s
        else:  # brief B: every packed run keeps >= 70 % of its alone speed
            is_fast_enough = bool(speeds) and min(speeds) >= floor and min(speeds) > 0
        has_memory = not total_mib or peak_mib <= GPU_MEMORY_CEILING_SHARE * total_mib
        has_ram = self.monitor.peak_ram_share <= self.settings.collection.ram_ceiling_share
        # RAM is recorded, not gated: the collection and the data-table step hold most of it and
        # pause or end on their own (812958 rejected k=3 at 0.89 RAM that was not the training's).
        if count == 1 or (is_fast_enough and has_memory):
            record.chosen_runs_per_gpu = count
            record.best_total_updates_per_s = total_updates_per_s
        record.waves.append(
            dict(
                runs_per_gpu=count,
                updates_per_s=speeds,
                peak_memory_mib=peak_mib,
                total_memory_mib=total_mib,
                is_fast_enough=is_fast_enough,
                has_memory=has_memory,
                has_ram=has_ram,
                peak_ram_share=round(self.monitor.peak_ram_share, 4),
                ram_share=self.monitor.latest.ram_share,
            )
        )

    def _write(self) -> None:
        packing = {base: vars(speed) for base, speed in self.speeds.items()}
        self.directory.mkdir(parents=True, exist_ok=True)
        for path in (self.directory / "packing.json", self.settings.out / "smoke" / "packing.json"):
            with open(path, "w") as file:
                json.dump(packing, file, indent=1)


def _pairs(bases: list[str], device_count: int) -> list[list[str]]:
    """Group bases so each wave puts one base on each device."""
    return [bases[start : start + device_count] for start in range(0, len(bases), device_count)]


def load_packing(out_dir: Path) -> dict[str, BaseSpeed]:
    """Read the last smoke stage's packing.json (resubmit after a finished smoke stage)."""
    with open(out_dir / "smoke" / "packing.json") as file:
        return {base: BaseSpeed(**values) for base, values in json.load(file).items()}
