"""Dry run of S2 job 1 (contract F): graph v2 on CPU in seconds, fake leaves, the real job logic.

Faked: the trainer (writes DONE.json, metrics.jsonl, a contract-(a) val_pred.npz and a checkpoint,
sleeping in proportion to updates x arm cost), the data loader, and the leaf checks that need real
data, the simulator or code not written yet (B0, SP, FRZ, STG, P0, C1S, C1A, G0, DP, DRAW, D1, N1,
XC, XV, WNULL, L8E, C2, N4, L7, L8). Real: the scheduler, every gate, S1R, S1A (LR rule, bf16
branch), K1-K5 pass rules, PK0/PK packing, AUD, E1/EX/L6 output checks, SC scoring, GATE4, P6 and
its spawned tasks, telemetry (stub rows) and the report.

plant = {task key: "fail" | "raise" | "transient" | "hang"} turns one task into a failure (or a
hang, for the stop test): "fail" returns ok False in the task's own scope, "raise" raises,
"transient" raises once then works (PROCESS retry), "hang" sleeps until the stop flag.
"""

import threading
import time
from collections.abc import Callable
from typing import Any

from deep.jobs.dry_trainer import heads_of, kind_of, make_trainer
from deep.jobs.graph.task_model import NotWired, Task
from deep.jobs.scheduling.call import Call

TICK_S = 0.4  # 30 ticks span 12 s: every time bin gets rows
SLIP_AFTER_S = 4.0
METRIC_ROWS = 10
BASE_UPS = 100.0
EVENT_NAMES = ["t_since_start", "slip_seen", "sat_seen", "t_to_fall"]
# make_trainer is part of the dry run's API (run.py, the deep.training.job.dry entry).
__all__ = ["DRY_RULES", "Planted", "c2", "impl", "loader", "make_trainer", "ok_leaf", "p0"]
FAKE_LEAF_IDS = (
    "B0", "SP", "FRZ", "STG", "C1S", "C1A", "G0", "DP", "DRAW", "D1", "N1", "XC", "XV", "L8E",
    "N4", "L7", "L8",
)  # fmt: skip


def loader(data: object, device: str) -> tuple[None, dict[str, Any]]:
    """Return the dry data view (none) and its load info."""
    return None, {"ok": True, "rows": 0, "episodes": 0, "hashes": "dry", "views": {}}


def ok_leaf(sleep_s: float = 0.01, **result_fields: object) -> Callable:
    """Return a fake leaf adapter that sleeps, then passes with these result fields."""

    def fn(call: Call, task: Task) -> dict[str, Any]:
        time.sleep(sleep_s)
        return {"ok": True, "dry": True, **result_fields}

    return fn


def c2(call: Call, task: Task) -> dict[str, Any]:
    """Return the dry C2 prior: N(0, 1) for Gaussian heads, p = 0.3 for Bernoulli heads."""
    prior = {}
    for head in heads_of(call.ctx.rules):
        prior[head] = {"mu": 0.0, "sd": 1.0} if kind_of(head) == "gauss" else {"p": 0.3}
    return {"ok": True, "dry": True, "prior": prior}


def p0(call: Call, task: Task) -> dict[str, Any]:
    """Return the dry P0: passes unless rules dry_need_trap asks for the SIGTERM trap."""
    return {
        "ok": bool(call.ctx.trap) or not call.ctx.rules.get("dry_need_trap", False),
        "dry": True,
        "trap": call.ctx.trap,
    }


def impl(plant: dict[str, str] | None = None) -> "Planted":
    """Return {ID: fn} for build(): fake leaves, with the plants wrapped around every fn."""
    adapters = {task_id: ok_leaf() for task_id in FAKE_LEAF_IDS}
    adapters["P0"] = p0
    adapters["C2"] = c2
    adapters["WNULL"] = ok_leaf(z=2.0)
    adapters["L78B"] = ok_leaf()
    return Planted(adapters, plant or {})


class Planted(dict):
    """The impl map, plus the plants.

    build() asks .get(ID), and the scheduler then calls fn(call, task); a planted key's fn is
    wrapped so only that key (not every instance of its ID) fails.
    """

    def __init__(self, adapters: dict[str, Callable], plant: dict[str, str]) -> None:
        super().__init__(adapters)
        self.plant = dict(plant)
        self.seen = {}
        self.lock = threading.Lock()

    def get(self, task_id: str, default: Callable | None = None) -> Callable:
        """Return the adapter of a graph ID, wrapped by the plant check."""
        base = super().get(task_id, default)
        return self._wrap(task_id, base)

    def _is_first_try(self, task_key: str) -> bool:
        with self.lock:
            is_first = not self.seen.get(task_key)
            self.seen[task_key] = True
        return is_first

    def _wrap(self, task_id: str, base: Callable | None) -> Callable:
        def fn(call: Call, task: Task) -> dict[str, Any]:
            mode = self.plant.get(task.key)
            if mode == "fail":
                return {"ok": False, "planted": True}
            if mode == "raise":
                raise RuntimeError(f"planted failure in {task.key}")
            if mode == "transient" and self._is_first_try(task.key):
                raise RuntimeError(f"planted transient failure in {task.key}")
            if mode == "hang":
                while not call.stop.is_set():
                    time.sleep(0.02)
                raise RuntimeError(f"{task.key} stopped")
            if base is None:
                raise NotWired(f"{task_id}: no callable")
            return base(call, task)

        fn.__name__ = f"dry_{task_id}"
        return fn


DRY_RULES = {
    "updates": 200,
    "smoke_updates": 20,
    "ups_guess": 100.0,
    "rounds": 3,
    "device": "cpu",
    "allow_no_gpu": True,
    "cells_min_episodes": 20,
    "status_every_s": 2.0,
    "telemetry_s": 0.2,
    "stop_grace_s": 3,
    "walltime_s": 3600,
    "ex_margin_s": 0,
    "cpu_reserve_per_gpu": 0,
    "ex": {"rounds": 1, "curve": [0.5]},
    "l7": {"seeds": [0], "cells": ["grip0.15_d40_drop5", "grip0.6_d0_none"]},
    "l6": {"switches": ["phys_plus", "stores"]},
    "run_curves_for": ["E1"],
}
