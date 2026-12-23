from __future__ import annotations

import base64
import json
import shlex
import subprocess
from pathlib import Path

from ..config import Config, is_placeholder


class RunnerError(RuntimeError):
    pass


class TransientError(RunnerError):
    """A network / rate-limit / 5xx problem talking to the compute host: worth retrying later."""


TRANSIENT_RE = __import__("re").compile(
    r"timed? ?out|timeout|temporar|connection (reset|refused|aborted|error)|reset by peer|broken pipe|"
    r"name resolution|resolve host|network is unreachable|max retries exceeded|remote ?disconnected|"
    r"ssl|too many requests|rate.?limit|\b(429|500|502|503|504)\b|bad gateway|service unavailable|"
    r"internal server error|gateway time", __import__("re").IGNORECASE)


def is_transient(msg: str) -> bool:
    return bool(TRANSIENT_RE.search(msg or ""))


class AccountBusy(RunnerError):
    """The pool account already runs ``kaggle.max_running_kernels`` sessions: try another one."""

    def __init__(self, account: str, msg: str):
        super().__init__(msg)
        self.account = account


def run(argv: list[str], env: dict | None = None, check: bool = True, input: str | None = None,
        timeout: float | None = None) -> str:
    """Run a CLI; on a non-zero exit raise ``TransientError`` (network / 429 / 5xx) or ``RunnerError``."""
    try:
        p = subprocess.run(argv, env=env, text=True, capture_output=True, input=input, timeout=timeout, encoding="utf-8")
    except subprocess.TimeoutExpired as e:
        raise TransientError(f"{shlex.join(argv[:3])} ... timed out after {timeout:.0f}s") from e
    if check and p.returncode != 0:
        msg = (p.stderr or p.stdout or "").strip()[-800:]
        cls = TransientError if is_transient(msg) else RunnerError
        raise cls(f"{shlex.join(argv[:3])} ... failed ({p.returncode}): {msg}")
    return (p.stdout or "").strip()


def retry(fn, attempts: int = 3, base_s: float = 5.0, log=print, what: str = "call", sleep=None):
    """Call ``fn()``; retry ``TransientError`` with exponential backoff (5 s, 15 s, 45 s ...)."""
    import time as _time
    sleep = sleep or _time.sleep
    for i in range(attempts):
        try:
            return fn()
        except TransientError as e:
            if i == attempts - 1:
                raise
            wait = base_s * (3 ** i)
            log(f"[xfarm] {what}: transient error ({str(e)[-160:]}); retrying in {wait:.0f}s")
            sleep(wait)


def b64json(obj) -> str:
    return base64.b64encode(json.dumps(obj).encode()).decode()


def remote_env(cfg: Config) -> dict:
    """Settings a remote job needs that must NOT live in the repo / queue (task id, module, subdirs)."""
    t, r = cfg["train"], cfg.get("remote", {})
    env = {"XFARM_TASK_ID": t.get("task_id"), "XFARM_TRAIN__TASK_MODULE": t.get("task_module"),
           "XFARM_REMOTE_ASSETS_SUBDIR": r.get("assets_subdir")}
    return {k: str(v) for k, v in env.items() if not is_placeholder(v)}


class Runner:
    name = "base"

    def __init__(self, cfg: Config):
        self.cfg = cfg

    def submit(self, job: dict, dry_run: bool = False) -> dict:
        """Start the job; return a ``remote`` handle dict stored on the job."""
        raise NotImplementedError

    def poll(self, job: dict) -> str:
        """'running' | 'done' | 'failed'."""
        raise NotImplementedError

    def fetch(self, job: dict, dest: Path) -> Path:
        """Download outputs to ``dest``; return the dir holding job_result.json."""
        raise NotImplementedError

    def used_hours(self, job: dict) -> float:
        return 0.0

    def cancel(self, job: dict) -> dict:
        """Stop the remote run if the host allows it. Returns ``{"stopped": bool, "how": str}``."""
        return {"stopped": False, "how": f"{self.name}: no remote stop; the job is only marked cancelled"}


def marker_outcome(out_dir: Path | None) -> str:
    """'running' | 'done' | 'failed' from run-job's markers: ``DONE`` is written only on success,
    ``FAILED`` on failure (results from xfarm < 0.4 wrote ``DONE`` containing "failed")."""
    if out_dir is None:
        return "running"
    out_dir = Path(out_dir)
    if (out_dir / "FAILED").is_file():
        return "failed"
    done = out_dir / "DONE"
    if not done.is_file():
        return "running"
    return "done" if done.read_text(encoding="utf-8", errors="replace").strip() == "done" else "failed"


def find_result_dir(root: Path, job_id: str | None = None) -> Path:
    """The folder holding *this* run's ``job_result.json``.

    With ``job_id``, results written by another job (a stale copy, a run nested in the
    starter kit, a previous attempt left in the folder) are ignored; of the matches the
    shallowest wins. Without ``job_id`` the shallowest ``job_result.json`` wins."""
    hits = sorted(Path(root).rglob("job_result.json"), key=lambda p: (len(p.parts), str(p)))
    if job_id is not None:
        mine = []
        for p in hits:
            try:
                jid = json.loads(p.read_text(encoding="utf-8")).get("job_id")
            except (OSError, ValueError):
                continue
            if jid in (job_id, None):
                mine.append((jid is None, p))  # an exact id match beats an id-less fallback result
        if not mine:
            raise RunnerError(f"no job_result.json for job {job_id} under {root}"
                              + (f" (found {len(hits)} from other jobs)" if hits else ""))
        return min(mine, key=lambda t: (t[0], len(t[1].parts)))[1].parent
    if not hits:
        raise RunnerError(f"no job_result.json under {root}")
    return hits[0].parent
