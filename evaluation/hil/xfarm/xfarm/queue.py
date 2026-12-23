"""Job queue = JSON files on an orphan ``queue`` branch of the xfarm repo.

Every mutation is: fetch -> reset to origin/queue -> edit files -> commit -> push.
A push is accepted only if it fast-forwards, so two workers that claim the same
job race on the push and the loser re-reads, sees the job taken, and moves on.
No server, no double-claims, and the branch history is the audit log.

Layout on the branch::

    jobs/<job_id>.json      one file per job
    ledger/usage.json       Kaggle GPU-hours per ISO week per account
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import secrets as _secrets
import time
from pathlib import Path
from typing import Callable

from . import gitutil
from .config import Config

STATES = ("queued", "claimed", "running", "done", "failed", "cancelled")
TRANSITIONS = {
    "queued": {"claimed", "cancelled"},
    "claimed": {"running", "queued", "failed", "cancelled"},
    "running": {"done", "failed", "queued", "cancelled"},
    "failed": {"queued", "done"},  # done: `xfarm collect` of a run that trained but failed in eval
    "done": set(),
    "cancelled": {"queued"},
}
ACTIVE = ("claimed", "running")


class QueueError(RuntimeError):
    pass


class Conflict(QueueError):
    """A semantic conflict (e.g. job not in the expected state); not retried."""


def now() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def parse_ts(s: str) -> dt.datetime:
    return dt.datetime.strptime(s, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=dt.timezone.utc)


def week_key(t: dt.datetime | None = None) -> str:
    y, w, _ = (t or dt.datetime.now(dt.timezone.utc)).isocalendar()
    return f"{y}-W{w:02d}"


def new_job_id(experiment: str) -> str:
    return f"{dt.datetime.now(dt.timezone.utc):%Y%m%d-%H%M%S}-{experiment}-{_secrets.token_hex(2)}"


def queue_remote(cfg: Config) -> str:
    r = cfg["queue"].get("remote")
    if r:
        return str(r)
    url = gitutil.origin_url(cfg.root)
    if url:
        return url
    g = cfg["github"]
    return f"https://github.com/{g['org']}/{g['xfarm_repo']}.git"


class QueueStore:
    def __init__(self, remote: str, branch: str = "queue", workdir: Path | None = None, retries: int = 8):
        self.remote, self.branch, self.retries = remote, branch, retries
        h = hashlib.sha1(f"{remote}#{branch}".encode()).hexdigest()[:10]
        self.dir = Path(workdir) if workdir else Path.home() / ".xfarm" / f"queue-{h}"

    @classmethod
    def from_config(cls, cfg: Config) -> "QueueStore":
        return cls(queue_remote(cfg), cfg["queue"].get("branch", "queue"))

    # ---- git plumbing -------------------------------------------------
    def _git(self, *a: str, check: bool = True) -> str:
        return gitutil.git(*a, cwd=self.dir, check=check)

    def _remote_has_branch(self) -> bool:
        out = gitutil.git("ls-remote", "--heads", self.remote, self.branch)
        return bool(out.strip())

    def sync(self) -> None:
        if not (self.dir / ".git").is_dir():
            self.dir.mkdir(parents=True, exist_ok=True)
            self._git("init", "-q")
            self._git("remote", "add", "origin", self.remote)
        self._git("config", "user.name", "xfarm")
        self._git("config", "user.email", "xfarm@localhost")
        if self._remote_has_branch():
            self._git("fetch", "-q", "origin", f"+refs/heads/{self.branch}:refs/remotes/origin/{self.branch}")
            self._git("checkout", "-q", "-B", self.branch, f"origin/{self.branch}")
            self._git("reset", "-q", "--hard", f"origin/{self.branch}")
            self._git("clean", "-qfd")
        else:
            self._git("checkout", "-q", "--orphan", self.branch, check=False)
            self._git("rm", "-rqf", ".", check=False)
            (self.dir / "jobs").mkdir(exist_ok=True)
            (self.dir / "ledger").mkdir(exist_ok=True)
            (self.dir / "README.md").write_text("xfarm job queue (managed by `xfarm`; do not edit by hand).\n", encoding="utf-8")
            (self.dir / "jobs" / ".keep").write_text("", encoding="utf-8")
            (self.dir / "ledger" / "usage.json").write_text(json.dumps({"weeks": {}}, indent=2) + "\n", encoding="utf-8")
            self._git("add", "-A")
            self._git("commit", "-q", "-m", "init queue")
            if not gitutil.ok("push", "-q", "origin", f"HEAD:refs/heads/{self.branch}", cwd=self.dir):
                # someone else initialised it first: take theirs
                self._git("fetch", "-q", "origin", f"+refs/heads/{self.branch}:refs/remotes/origin/{self.branch}")
                self._git("reset", "-q", "--hard", f"origin/{self.branch}")

    def transact(self, fn: Callable[[Path], object], message: str):
        """Run ``fn(dir)`` on a fresh checkout and push; retry on non-fast-forward."""
        last = None
        for attempt in range(self.retries):
            self.sync()
            result = fn(self.dir)
            self._git("add", "-A")
            if not self._git("status", "--porcelain"):
                return result
            self._git("commit", "-q", "-m", message)
            try:
                self._git("push", "-q", "origin", f"HEAD:refs/heads/{self.branch}")
                return result
            except gitutil.GitError as e:  # lost the race; re-read and retry
                last = e
                time.sleep(min(4.0, 0.2 * (2 ** attempt)) + _secrets.randbelow(200) / 1000)
        raise QueueError(f"could not push to queue after {self.retries} attempts: {last}")

    # ---- read helpers -------------------------------------------------
    @staticmethod
    def _read_jobs(d: Path) -> list[dict]:
        jobs = []
        for p in sorted((d / "jobs").glob("*.json")):
            jobs.append(json.loads(p.read_text(encoding="utf-8")))
        return sorted(jobs, key=lambda j: j["created"] + j["id"])

    @staticmethod
    def _write_job(d: Path, job: dict) -> None:
        (d / "jobs").mkdir(exist_ok=True)
        (d / "jobs" / f"{job['id']}.json").write_text(json.dumps(job, indent=2, sort_keys=True) + "\n",
                                                     encoding="utf-8")

    @staticmethod
    def read_ledger(d: Path) -> dict:
        p = d / "ledger" / "usage.json"
        return json.loads(p.read_text(encoding="utf-8")) if p.is_file() else {"weeks": {}}

    @staticmethod
    def write_ledger(d: Path, ledger: dict) -> None:
        (d / "ledger").mkdir(exist_ok=True)
        (d / "ledger" / "usage.json").write_text(json.dumps(ledger, indent=2, sort_keys=True) + "\n",
                                                encoding="utf-8")

    def list_jobs(self, sync: bool = True) -> list[dict]:
        if sync:
            self.sync()
        return self._read_jobs(self.dir)

    def get(self, job_id: str, sync: bool = True) -> dict:
        for j in self.list_jobs(sync):
            if j["id"] == job_id or j["id"].startswith(job_id):
                return j
        raise QueueError(f"no job {job_id!r}")

    def ledger(self) -> dict:
        self.sync()
        return self.read_ledger(self.dir)

    # ---- mutations ----------------------------------------------------
    @staticmethod
    def _move(job: dict, state: str, by: str, note: str = "") -> None:
        if state not in TRANSITIONS[job["state"]]:
            raise Conflict(f"job {job['id']}: {job['state']} -> {state} not allowed")
        job["state"] = state
        job["updated"] = now()
        job.setdefault("history", []).append({"state": state, "at": job["updated"], "by": by, "note": note})

    def submit(self, job: dict, by: str) -> dict:
        job = {**job, "state": "queued", "created": job.get("created") or now(), "submitted_by": by,
               "history": [{"state": "queued", "at": now(), "by": by, "note": "submitted"}]}

        def fn(d: Path):
            if (d / "jobs" / f"{job['id']}.json").exists():
                raise Conflict(f"job {job['id']} exists")
            self._write_job(d, job)
            return job
        return self.transact(fn, f"submit {job['id']} ({job['target']})")

    def claim(self, worker: str, targets: list[str] | None = None, prepare: Callable | None = None) -> dict | None:
        """Claim the oldest queued job for ``targets``. ``prepare(job, dir)`` may edit the job / ledger
        inside the same atomic commit (used to reserve Kaggle quota) and may return False to skip."""
        def fn(d: Path):
            for job in self._read_jobs(d):
                if job["state"] != "queued" or (targets and job["target"] not in targets):
                    continue
                if prepare is not None and prepare(job, d) is False:
                    continue
                self._move(job, "claimed", worker)
                job["claimed_by"], job["heartbeat"] = worker, now()
                self._write_job(d, job)
                return job
            return None
        return self.transact(fn, f"claim by {worker}")

    def update(self, job_id: str, by: str, state: str | None = None, note: str = "",
               owner_check: bool = True, ledger_fn: Callable[[dict, dict], None] | None = None, **fields) -> dict:
        def fn(d: Path):
            p = d / "jobs" / f"{job_id}.json"
            if not p.is_file():
                raise Conflict(f"no job {job_id}")
            job = json.loads(p.read_text(encoding="utf-8"))
            if owner_check and job.get("claimed_by") not in (None, by) and job["state"] in ACTIVE:
                raise Conflict(f"job {job_id} is owned by {job['claimed_by']}")
            if state and state != job["state"]:
                self._move(job, state, by, note)
            for k, v in fields.items():
                if isinstance(v, dict) and isinstance(job.get(k), dict):
                    job[k] = {**job[k], **v}
                else:
                    job[k] = v
            if job["state"] in ACTIVE:
                job["heartbeat"] = now()
            if state == "queued":
                job["claimed_by"] = None
            if ledger_fn is not None:
                led = self.read_ledger(d)
                ledger_fn(led, job)
                self.write_ledger(d, led)
            self._write_job(d, job)
            return job
        return self.transact(fn, f"{job_id}: {state or 'update'} by {by}")

    def requeue_stale(self, by: str, minutes: float, only_claimed: bool = True) -> list[str]:
        """Return 'claimed' jobs whose worker stopped heart-beating before submitting."""
        cutoff = dt.datetime.now(dt.timezone.utc) - dt.timedelta(minutes=minutes)

        def fn(d: Path):
            moved = []
            for job in self._read_jobs(d):
                states = ("claimed",) if only_claimed else ACTIVE
                if job["state"] in states and parse_ts(job.get("heartbeat") or job["updated"]) < cutoff:
                    self._move(job, "queued", by, f"stale claim by {job.get('claimed_by')}")
                    job["claimed_by"] = None
                    k = job.get("kaggle") or {}
                    if k.get("account"):  # free the quota reserved at claim time; the next claim reserves again
                        from .scheduler import release
                        led = self.read_ledger(d)
                        release(led, k["week"], k["account"], job["id"])
                        self.write_ledger(d, led)
                    job["kaggle"] = None
                    job.pop("submit_attempts", None)
                    self._write_job(d, job)
                    moved.append(job["id"])
            return moved
        return self.transact(fn, f"requeue stale by {by}")
