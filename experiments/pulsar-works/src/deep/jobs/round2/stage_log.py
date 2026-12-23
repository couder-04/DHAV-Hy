"""Append-only job log (`stages.jsonl`) that makes every stage resumable."""

import json
import time
from pathlib import Path
from typing import Any


class StageLog:
    """One JSON line per event; a stage whose `done` line exists is skipped on resubmit."""

    def __init__(self, out_dir: Path) -> None:
        out_dir.mkdir(parents=True, exist_ok=True)
        self.path = out_dir / "stages.jsonl"

    def write(self, stage: str, event: str, **details: Any) -> None:  # noqa: ANN401
        """Append one event with a wall-clock time stamp (seconds since the epoch)."""
        record = {"time_s": round(time.time(), 1), "stage": stage, "event": event, **details}
        with open(self.path, "a") as file:
            file.write(json.dumps(record, default=str) + "\n")
        print(json.dumps(record, default=str), flush=True)

    def is_done(self, stage: str) -> bool:
        """Return True when the stage logged `done` in this or an earlier submission."""
        return any(
            record["stage"] == stage and record["event"] == "done" for record in self.records()
        )

    def records(self) -> list[dict[str, Any]]:
        """Return every logged event, oldest first."""
        if not self.path.exists():
            return []
        with open(self.path) as file:
            return [json.loads(line) for line in file if line.strip()]
