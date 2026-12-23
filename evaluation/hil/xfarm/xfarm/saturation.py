"""Notice when a training curve has gone flat, from the same rows as train/metrics.jsonl.

A metric is saturated when the mean of its last ``window`` values is within ``tol`` (relative)
of the mean of the ``window`` values before them. It can flag again after it moves away.
"""
from __future__ import annotations

import json
from collections import deque
from pathlib import Path
from typing import Any

DEFAULTS = {"window": 100, "tol": 0.01, "min_iterations": 300, "max_saved": 5}
EPS = 1e-9


def tracked(row: dict) -> dict[str, float]:
    """The curves that matter: total episode reward and every loss."""
    out = {k: v for k, v in row.items() if k.startswith("loss/") and isinstance(v, (int, float))}
    rewards = [v for k, v in row.items() if k.startswith("reward/") and isinstance(v, (int, float))]
    if rewards:
        out["reward_total"] = sum(rewards)
    return out


class Watcher:
    def __init__(self, window=100, tol=0.01, min_iterations=300):
        self.window, self.tol, self.min_iterations = int(window), float(tol), int(min_iterations)
        self.series: dict[str, deque] = {}
        self.flat: set[str] = set()
        self.flags: list[dict] = []
        self.count = 0

    def update(self, row: dict) -> list[dict]:
        """Feed one row. Returns the metrics that have just become saturated."""
        self.count += 1
        new = []
        for name, value in tracked(row).items():
            s = self.series.setdefault(name, deque(maxlen=2 * self.window))
            s.append(float(value))
            if self.count < self.min_iterations or len(s) < 2 * self.window:
                continue
            items = list(s)
            old = sum(items[:self.window]) / self.window
            now = sum(items[self.window:]) / self.window
            change = abs(now - old) / max(abs(old), EPS)
            if change < self.tol and name not in self.flat:
                self.flat.add(name)
                flag = {"metric": name, "iteration": row.get("iteration"), "value": round(now, 6), "change": round(change, 6)}
                self.flags.append(flag)
                new.append(flag)
            elif change > 5 * self.tol:
                self.flat.discard(name)     # it moved again, so a later plateau counts as new
        return new


def analyse(metrics_path, **settings) -> dict:
    """The same check on a finished run's metrics.jsonl (also works for any trainer that writes one)."""
    w = Watcher(**{k: v for k, v in {**DEFAULTS, **settings}.items() if k != "max_saved"})
    for line in Path(metrics_path).read_text(encoding="utf-8").splitlines():
        try:
            w.update(json.loads(line))
        except ValueError:
            continue
    return {"flags": w.flags, "still_flat": sorted(w.flat), "rows": w.count}


def attach(settings: dict | None, log_dir, save) -> Any:
    """Returns on_row(row) for the training loop. ``save(path)`` stores a checkpoint. Never stops training."""
    s = {**DEFAULTS, **(settings or {})}
    w = Watcher(s["window"], s["tol"], s["min_iterations"])
    path = Path(log_dir) / "saturation.json"
    saved: list[str] = []

    def on_row(row: dict) -> None:
        new = w.update(row)
        if not new:
            return
        for f in new:
            print(f"[xfarm][saturation] {f['metric']} flat at iteration {f['iteration']} (value {f['value']})", flush=True)
        if s.get("save", True) and len(saved) < int(s["max_saved"]):
            ck = Path(log_dir) / f"saturated_{row.get('iteration')}.pt"
            try:
                save(str(ck))
                saved.append(ck.name)
                print(f"[xfarm][saturation] saved {ck.name}", flush=True)
            except Exception as e:  # noqa: BLE001 - a failed extra checkpoint must not stop training
                print(f"[xfarm][saturation] could not save a checkpoint: {e}", flush=True)
        path.write_text(json.dumps({"flags": w.flags, "checkpoints": saved}, indent=1), encoding="utf-8")

    return on_row
