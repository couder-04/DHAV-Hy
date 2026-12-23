"""Cockpit session log + lightweight replay of commands/teleports."""
from __future__ import annotations

import csv
import json
import time
from pathlib import Path


TICK_COLS = ("t_sim", "tick_id", "track", "cmd_vx", "cmd_vy", "cmd_wz",
             "body_vx", "body_vy", "body_wz", "roll_deg", "pitch_deg", "yaw_deg",
             "applied_ms", "compute_ms", "dwell_ms", "overrun", "event")


class SessionLog:
    def __init__(self, root: Path | str, meta: dict):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.meta = dict(meta)
        self.meta["started"] = time.strftime("%Y-%m-%d %H:%M:%S")
        (self.root / "meta.json").write_text(json.dumps(self.meta, indent=2))
        self._ticks = open(self.root / "ticks.csv", "w", newline="")
        self._tw = csv.writer(self._ticks)
        self._tw.writerow(TICK_COLS)
        self._events = open(self.root / "hud_events.jsonl", "a")

    def tick(self, row: dict) -> None:
        self._tw.writerow([row.get(c, "") for c in TICK_COLS])

    def event(self, kind: str, **kw) -> None:
        self._events.write(json.dumps({"t": time.time(), "kind": kind, **kw}) + "\n")
        self._events.flush()

    def close(self) -> None:
        self.meta["ended"] = time.strftime("%Y-%m-%d %H:%M:%S")
        (self.root / "meta.json").write_text(json.dumps(self.meta, indent=2))
        self._ticks.close()
        self._events.close()


def load_session(path: Path | str) -> dict:
    p = Path(path)
    meta = json.loads((p / "meta.json").read_text())
    ticks = list(csv.DictReader((p / "ticks.csv").open()))
    events = []
    ep = p / "hud_events.jsonl"
    if ep.is_file():
        events = [json.loads(line) for line in ep.read_text().splitlines() if line.strip()]
    return {"meta": meta, "ticks": ticks, "events": events, "root": str(p)}
