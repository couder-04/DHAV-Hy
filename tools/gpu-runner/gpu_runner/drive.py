"""Copy a finished job's files, including what is too big for git, to the team's Drive folder.

Needs ~/.xterra/rclone.conf on the machine running the bridge, set up once by a person. Without it,
nothing is uploaded and the job still counts as done: its files stay on the server.
"""
import shutil
import subprocess
import tempfile
from pathlib import Path

from . import config

REMOTE = "xterra-drive"
FOLDER_ID = "12RRfmphcJAFuijHsim6JXFmRKhjVIeoG"
SKIP_FROM_DRIVE = ("code", "tmp")
REDACT_LIMIT = 2_000_000_000    # job logs can be large, and they name the account's folders


def conf_path() -> Path:
    return config.home() / "rclone.conf"


def rclone_args(local, dest, conf=None, folder_id=FOLDER_ID) -> list[str]:
    return ["rclone", "copy", str(local), f"{REMOTE}:{dest}", "--config", str(conf or conf_path()),
            "--drive-root-folder-id", folder_id, "--transfers", "4"]


def upload_job(svc, job, srv, run=subprocess.run) -> bool:
    """True when the job's files reached Drive. A failure is noted on the job and never fails it."""
    if not conf_path().exists() or not shutil.which("rclone"):
        svc.ledger.set(job, drive="not connected")
        return False
    with tempfile.TemporaryDirectory(prefix="xterra-drive-", dir=str(config.home())) as tmp:
        try:
            from .runner import workspace
            svc.t(job["server"]).download(workspace(srv, job["id"]), tmp, excludes=SKIP_FROM_DRIVE, max_size=None)
            svc.redact_tree(tmp, limit=REDACT_LIMIT)    # a shared folder gets the same clean files as git
            done = run(rclone_args(tmp, job["id"]), capture_output=True, text=True, timeout=3600)
        except (RuntimeError, OSError, subprocess.TimeoutExpired) as e:
            svc.ledger.set(job, drive=f"failed: {str(e)[:120]}")
            return False
    ok = done.returncode == 0
    svc.ledger.set(job, drive="uploaded" if ok else f"failed: {svc.redact(done.stderr)[-120:]}")
    return ok
