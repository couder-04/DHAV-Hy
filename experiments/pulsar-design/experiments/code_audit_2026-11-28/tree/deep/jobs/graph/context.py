"""The job context every task of one job shares: rules, folders, GPU pool, masks, results."""

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from deep.jobs.gpu_worker import Pool


@dataclass(frozen=True)
class JobInputs:
    """Where the job's data comes from.

    data: raw collect folders (DP packs them); packed: a pack folder (default <out>/packed);
    split: split.json (SP), or None.
    """

    data: tuple[str, ...] = ()
    packed: str | Path | None = None
    split: str | Path | None = None


class GraphContext:
    """Shared by every task of one job: rules, folders, the GPU pool, telemetry, results so far.

    The attribute names are read by every adapter and by the report, so they stay as they were.
    """

    def __init__(
        self,
        rules: dict[str, Any],
        out: str | Path,
        *,
        inputs: JobInputs | None = None,
        gpus: tuple[int, ...] | list[int] = (0,),
        pool: Pool | None = None,
    ) -> None:
        inputs = inputs or JobInputs()
        self.rules, self.out = rules, Path(out)
        self.data = [str(folder) for folder in inputs.data]
        self.packed = Path(inputs.packed) if inputs.packed else self.out / "packed"
        self.split = Path(inputs.split) if inputs.split else None
        self.gpus = list(gpus)
        self.pool = pool  # gpu_worker.Pool (or None: train() fails)
        self.telemetry = None
        self.trap = False  # SIGTERM handler installed (run.main sets it; P0 checks it)
        self.results = {}  # key -> result dict (scheduler fills it)
        self.state = {}  # key -> status
        mask_kinds = ("all", "devices", "arms", "heads", "fallbacks", "cells")
        self.masks = {kind: {} for kind in mask_kinds}
        self.pack = {"per_gpu": int(rules["pack"].get("default_per_gpu", 1)), "per_arm": {}}
        self.measured_ups = {}  # arm -> updates/s from S1A
        self.t0 = time.time()
        self.sched = None

    def ups(self, arm: str) -> float:
        """Return the updates per second of an arm: measured in S1A, else ups_guess / arm_cost."""
        if arm in self.measured_ups:
            return self.measured_ups[arm]
        guess_ups = float(self.rules.get("ups_guess", 100.0))
        return guess_ups / float(self.rules["arm_cost"].get(arm, 1.0))

    def pack_n(self, arm: str | None = None) -> int:
        """Return the packing number (runs per card) of one arm, at least 1."""
        return max(1, int(self.pack["per_arm"].get(arm, self.pack["per_gpu"])))

    def result(self, task_key: str) -> dict[str, Any]:
        """Return the result of one task so far ({} before it ends)."""
        return self.results.get(task_key) or {}
