"""Job cards and the record of every job. A job is always named xterra_####."""
import hashlib
import json
import os
import time
from contextlib import contextmanager
from pathlib import Path

import yaml

from . import config

try:
    import fcntl
except ImportError:     # Windows: teammates there never write job records
    fcntl = None

REQUIRED = ("goal", "submitter", "code", "command", "est_hours")
FIRST_NUMBER = 1001
FINAL = ("done", "failed", "oom", "cancelled", "refused")
OOM_WORDS = "CUDA out of memory|OutOfMemoryError|CUBLAS_STATUS_ALLOC_FAILED|out of memory|oom-kill|Killed process"


def load_card(path):
    card = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    if not isinstance(card, dict):
        raise ValueError(f"{path}: not a job card")
    return card


def check_card(card, root="."):
    errors = [f"{k}: required" for k in REQUIRED if card.get(k) in (None, "")]
    if card.get("code") and not (Path(root) / card["code"]).is_dir():
        errors.append(f"code: no such folder: {card['code']}")
    if card.get("est_hours") is not None and float(card["est_hours"]) <= 0:
        errors.append("est_hours: must be above 0")
    has_vram = (card.get("gpus", 1) == 0 or card.get("bots") == "auto" or card.get("est_vram_gib") is not None
                or (card.get("vram_per_bot_mib") is not None and card.get("bots")))
    if not has_vram:
        errors.append("memory: give bots: auto, est_vram_gib, or bots with vram_per_bot_mib, so an out-of-memory crash can be avoided")
    gpus = card.get("gpus", 1)
    if gpus not in (0, 1, 2):
        errors.append("gpus: 0 for a CPU job, or 1 or 2")
    from .twogpu import card_problems
    return errors + card_problems(card)


def card_sha(card):
    return hashlib.sha256(json.dumps(card, sort_keys=True).encode()).hexdigest()[:16]


@contextmanager
def _locked(path):
    """Only the bridge machine writes records, and it is macOS or Linux. Without fcntl, skip the lock."""
    with open(path, "a+") as fh:
        if fcntl:
            fcntl.flock(fh, fcntl.LOCK_EX)
        yield


class Ledger:
    """Every job and its state, kept on the machine that runs the bridge. Several processes may use it at
    once (the bridge and `gpu-runner run`), so each write re-reads the file under a lock and changes one job."""

    def __init__(self, path=None):
        self.path = Path(path) if path else config.home() / "state" / "jobs.json"
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.lock = self.path.with_suffix(".lock")
        self.data = self._read()

    def _read(self):
        """The ledger, or the last good copy if the file is damaged. A job record must never be lost to a half-written file."""
        for path in (self.path, self.path.with_suffix(".bak")):
            if path.exists():
                try:
                    return json.loads(path.read_text(encoding="utf-8"))
                except ValueError:
                    continue
        return {"next": FIRST_NUMBER, "jobs": {}}

    def _write(self):
        """Two good copies, each written to a temporary file, flushed to disk and renamed into place. A crash or a damaged
        file leaves the other one intact, and the main file is never missing."""
        for target in (self.path, self.path.with_suffix(".bak")):
            tmp = target.with_suffix(f".{os.getpid()}.part")
            with open(tmp, "w", encoding="utf-8") as fh:
                fh.write(json.dumps(self.data, indent=1))
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp, target)

    def _update(self, job):
        """Bring in what other processes wrote, and keep this process's job objects current."""
        fresh = self._read()
        self.data["next"] = fresh["next"]
        for job_id, other in fresh["jobs"].items():
            mine = self.jobs.get(job_id)
            if mine is None:
                self.jobs[job_id] = other
            elif job is None or job_id != job["id"]:
                mine.clear()
                mine.update(other)
        if job is not None:
            self.jobs[job["id"]] = job

    @property
    def jobs(self):
        return self.data["jobs"]

    def add(self, card, source=None):
        with _locked(self.lock):
            self._update(None)
            job_id = f"xterra_{self.data['next']:04d}"
            self.data["next"] += 1
            self.jobs[job_id] = {"id": job_id, "card": card, "source": source, "sha": card_sha(card), "state": "queued",
                                 "note": "", "created": time.time()}
            self._write()
        return self.jobs[job_id]

    def set(self, job, **fields):
        with _locked(self.lock):
            job.update(fields)
            self._update(job)
            self._write()

    def open_jobs(self):
        return [j for j in self.jobs.values() if j["state"] not in FINAL]

    def by_source(self, source):
        """The newest job made from a card."""
        found = [j for j in self.jobs.values() if j.get("source") == source]
        return max(found, key=lambda j: j["id"]) if found else None

    def seen(self, source, sha):
        return any(j.get("source") == source and j.get("sha") == sha for j in self.jobs.values())

    def prior_peak(self, card):
        """Largest VRAM an earlier run of the same code and bot count really used. Only a run that finished
        counts: one that crashed early used little and says nothing."""
        peaks = [(j.get("result") or {}).get("peak_vram_gib") for j in self.jobs.values()
                 if j["card"].get("code") == card.get("code") and j["card"].get("bots") == card.get("bots")
                 and j.get("state") == "done" and (j.get("result") or {}).get("exit", 0) == 0]
        peaks = [p for p in peaks if p]
        return max(peaks) if peaks else None
