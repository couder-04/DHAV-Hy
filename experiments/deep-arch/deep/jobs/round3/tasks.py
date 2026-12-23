"""Create pinned tasks and prioritize the longer Step 1 runs."""

import math
from pathlib import Path
from typing import Any

from deep.jobs.round2.gpu_pool import RunTask
from deep.jobs.round2.job import merged
from deep.jobs.round2.smoke import run_speed
from deep.jobs.round3.gate import metric_rows
from deep.jobs.round3.settings import JobSettings, affinity_command
from deep.training.checkpoint_io import atomic_json

PROBE_NAME = "N3_s0_probe"
PROBE_UPDATES = 300
MIN_W2_UPDATES_PER_S = 5.0
ALONE_UPDATES_PER_S = {"lru": 8.0, "tcn": 21.0, "tcn_store": 20.0}
PACKED_SPEED_FRACTION = 0.8
RUNS_PER_GPU = 3


def probe_config(config: dict[str, Any], *, is_dry: bool) -> dict[str, Any]:
    """Shorten the effective N3 seed-zero config and disable early stopping."""
    probe = merged(config, {"name": PROBE_NAME})
    training = probe["train"]
    budget = min(PROBE_UPDATES, training["updates"]) if is_dry else PROBE_UPDATES
    training.update(updates=budget, log_every=1 if is_dry else 50)
    training.pop("early_stop_fraction", None)
    return probe


def probe_result(task: RunTask, exit_code: int) -> dict:
    """Measure the median interval speed after warm-up and check the floor."""
    measured, peak_mib = run_speed(task.run_dir)
    rows = metric_rows(task.run_dir)
    budget = task.config["train"]["updates"]
    is_complete = exit_code == 0 and bool(rows) and rows[-1].get("update") == budget
    is_finite = math.isfinite(measured)
    return dict(
        passed=is_complete and is_finite and measured >= MIN_W2_UPDATES_PER_S,
        updates_per_s=measured if is_finite else None,
        minimum_updates_per_s=MIN_W2_UPDATES_PER_S,
        updates=budget,
        is_complete=is_complete,
        peak_gpu_memory_mib=peak_mib if math.isfinite(peak_mib) else None,
        exit_code=exit_code,
    )


def task_priority(task: RunTask) -> tuple[int, float, str]:
    """Order LRU first, W2 second, then the other arms by expected duration."""
    group = 0 if task.config["arch"] == "lru" else 1 if task.name.startswith("N3_") else 2
    return group, -task.expected_s, task.name


def _command(settings: JobSettings, run_dir: Path, *, is_probe: bool) -> list[str]:
    workers = settings.workers
    command = [
        workers.python,
        "-m",
        "deep.jobs.round3.worker",
        "--pack",
        str(workers.pack),
        "--split",
        str(workers.split),
        "--out",
        str(run_dir),
        "--config",
        str(run_dir / "run_config.json"),
        "--device",
        "DEVICE",
    ]
    if is_probe:
        command.append("--probe")
    return affinity_command(settings.training_cores, command)


def make_task(
    settings: JobSettings,
    config: dict[str, Any],
    kind: str,
    *,
    w2_updates_per_s: float | None = None,
    gpu_share: float | None = None,
) -> RunTask:
    """Return a runnable task with its packing share and estimated training time."""
    name = config["name"]
    run_dir = (
        settings.workers.out
        / {"gate": "step0", "probe": "step1", "main": "runs", "speed": "speed_probe"}[kind]
        / name
    )
    share = gpu_share or (1.0 if kind == "gate" else 1 / RUNS_PER_GPU)
    speed = ALONE_UPDATES_PER_S[config["arch"]]
    if kind != "gate":
        speed *= PACKED_SPEED_FRACTION
    if w2_updates_per_s is not None and name.startswith("N3_"):
        speed = w2_updates_per_s
    return RunTask(
        name=name,
        config=config,
        run_dir=run_dir,
        gpu_share=share,
        expected_s=updates_cap(config["train"]) / speed,
        kind=kind,
        command=_command(settings, run_dir, is_probe=kind in ("probe", "speed")),
    )


def updates_cap(train_settings: dict[str, Any]) -> int:
    """Return the update cap, including the D90 multiplier (1 in round 3 configs)."""
    return train_settings["updates"] * train_settings.get("update_cap_multiplier", 1)


def persist_config(task: RunTask) -> None:
    """Write the exact run configuration before spawning the pinned worker."""
    task.run_dir.mkdir(parents=True, exist_ok=True)
    atomic_json(task.run_dir / "run_config.json", task.config)
