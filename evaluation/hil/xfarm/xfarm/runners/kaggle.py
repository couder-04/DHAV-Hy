"""Kaggle: one private GPU script kernel per job, pushed with the official ``kaggle`` CLI.

Credentials come from the encrypted pool and are passed as KAGGLE_USERNAME /
KAGGLE_KEY env vars to the CLI process only (never written to kaggle.json).
"""

from __future__ import annotations

import csv
import datetime as dt
import io
import json
import os
import re
import shutil
import string
import subprocess
import tempfile
import time
from importlib import resources
from pathlib import Path
from typing import ClassVar

from .. import codepack
from ..config import Config, is_placeholder
from ..queue import parse_ts
from .base import (
    AccountBusy,
    Runner,
    RunnerError,
    TransientError,
    b64json,
    find_result_dir,
    is_transient,
    remote_env,
    retry,
    run,
)

STATUS_RE = re.compile(r'status "?([A-Za-z_\.]+)"?')
ACTIVE_STATUSES = ("running", "queued")
# what `kaggle kernels push` says when the account is already at its concurrent GPU session limit
BUSY_RE = re.compile(r"(maximum|max|limit|concurrent|already).{0,60}(session|gpu|running)|"
                     r"(session|gpu).{0,60}(limit|maximum|quota)", re.IGNORECASE)


# what `kaggle kernels push` prints on success (kaggle CLI >= 1.5): "Kernel version 3 successfully pushed."
PUSH_OK_RE = re.compile(r"Kernel version\s*\d*\s*successfully (pushed|saved)", re.IGNORECASE)
PUSH_VERSION_RE = re.compile(r"Kernel version\s+(\d+)", re.IGNORECASE)
# printed with exit code 0 when the push "worked" but a source is missing: the run would fail later
PUSH_INVALID_RE = re.compile(r"not valid (dataset|kernel|competition|model) sources", re.IGNORECASE)
DATASET_OK_RE = re.compile(r"dataset is being created|already (exists|in use)", re.IGNORECASE)


def parse_push(out: str, acct_name: str) -> int | None:
    """Classify `kaggle kernels push` output (exit code 0). Returns the kernel version (or None);
    raises AccountBusy / RunnerError. The CLI prints "Kernel push error: ..." with exit code 0, so
    the success line is required rather than looking for the word "error" anywhere."""
    if PUSH_OK_RE.search(out) and not PUSH_INVALID_RE.search(out):
        m = PUSH_VERSION_RE.search(out)
        return int(m.group(1)) if m else None
    if BUSY_RE.search(out):
        raise AccountBusy(acct_name, f"kaggle account {acct_name} is at its session limit: {out[-300:]}")
    if PUSH_INVALID_RE.search(out):
        raise RunnerError(f"kaggle kernels push: a data source is not visible to {acct_name}: {out[-400:]}")
    cls = TransientError if is_transient(out) else RunnerError
    raise cls(f"kaggle kernels push: no success message: {out[-400:] or '(no output)'}")


def kernel_slug(job_id: str) -> str:
    s = re.sub(r"[^a-z0-9-]+", "-", f"xfarm-{job_id}".lower()).strip("-")
    return s[:50].rstrip("-")


def bootstrap_source(job: dict, settings: dict) -> str:
    tpl = resources.files("xfarm").joinpath("templates", "bootstrap.py").read_text(encoding="utf-8")
    return string.Template(tpl).safe_substitute(job_id=job["id"], commit=job.get("commit") or "HEAD",
                                                job_b64=b64json(job), settings_b64=b64json(settings))


class KaggleRunner(Runner):
    name = "kaggle"

    def __init__(self, cfg: Config, pool=None):
        super().__init__(cfg)
        self._pool = pool

    @property
    def pool(self):
        if self._pool is None:
            from ..pool import Pool
            self._pool = Pool(self.cfg.get_path("kaggle", "pool_file"))
        return self._pool

    # ---- generation (pure given a pack; unit-tested) -------------------
    def transport(self) -> str:
        t = str(self.cfg["kaggle"].get("code_transport") or "dataset")
        if t not in ("dataset", "inline"):
            raise RunnerError(f"kaggle.code_transport must be dataset|inline, got {t!r}")
        return t

    def settings(self, job: dict, pack: dict | None = None, username: str | None = None) -> dict:
        k = self.cfg["kaggle"]
        ds = k.get("starter_dataset")
        starter_src = f"/kaggle/input/{ds.split('/')[-1]}" if not is_placeholder(ds) else "/kaggle/input"
        if pack is None:
            code = codepack.git_block(self.cfg, job.get("commit") or "HEAD")
        else:  # dataset mounts under /kaggle/input/...; the bootstrap searches it by file name + sha256
            code = codepack.settings_block(pack, "/kaggle/input", inline=self.transport() == "inline")
        return {"work_dir": "/kaggle/temp/xfarm", "out_dir": "/kaggle/working/out", "code": code,
                "starter_src": starter_src, "device": "cuda:0", "env": remote_env(self.cfg),
                "starter_dataset": None if is_placeholder(ds) else ds, "kaggle_username": username,
                "input_root": "/kaggle/input",
                "session_hours": float(k.get("max_session_hours", 11.5))}

    def generate(self, job: dict, username: str, dest: Path, pack: dict | None = None) -> Path:
        dest.mkdir(parents=True, exist_ok=True)
        k = self.cfg["kaggle"]
        slug = kernel_slug(job["id"])
        datasets = []
        if not is_placeholder(k.get("starter_dataset")):
            datasets.append(k["starter_dataset"])
        if pack is not None and self.transport() == "dataset":
            datasets.append(f"{username}/{pack['key']}")  # private, per commit, reused by later jobs
        meta = {"id": f"{username}/{slug}", "title": slug, "code_file": "run.py", "language": "python",
                "kernel_type": "script", "is_private": True, "enable_gpu": k.get("accelerator", "gpu") != "none",
                "enable_internet": True, "dataset_sources": datasets, "competition_sources": [],
                "kernel_sources": []}
        if k.get("accelerator") not in (None, "gpu", "none"):
            meta["machine_shape"] = k["accelerator"]  # e.g. NvidiaTeslaT4
        (dest / "kernel-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        (dest / "run.py").write_text(bootstrap_source(job, self.settings(job, pack, username)), encoding="utf-8")
        return dest

    def pack(self, job: dict) -> dict | None:
        if codepack.code_source(self.cfg) != "archive":
            return None
        try:
            return codepack.build_pack(self.cfg, job.get("commit") or "HEAD")
        except codepack.PackError as e:
            raise RunnerError(str(e)) from e

    # ---- CLI calls ----------------------------------------------------
    def _env(self, account: dict) -> dict:
        if not shutil.which("kaggle"):
            raise RunnerError("kaggle CLI not found: `uv pip install kaggle`")
        env = dict(os.environ)
        for k in ("KAGGLE_CONFIG_DIR", "KAGGLE_API_TOKEN", "KAGGLE_USERNAME", "KAGGLE_KEY"):
            env.pop(k, None)  # never fall back to the laptop owner's own account
        env["KAGGLE_USERNAME"] = account["username"]
        if str(account["key"]).startswith("KGAT_"):  # new-style API token
            env["KAGGLE_API_TOKEN"] = account["key"]
        else:  # legacy kaggle.json key
            env["KAGGLE_KEY"] = account["key"]
        iso = tempfile.mkdtemp(prefix="xfarm-kaggle-")  # ignore ~/.kaggle/{kaggle.json,access_token}
        env["KAGGLE_CONFIG_DIR"] = env["HOME"] = env["USERPROFILE"] = iso
        return env

    def _dataset_status(self, ref: str, env: dict) -> str:
        p = subprocess.run(["kaggle", "datasets", "status", ref], env=env, text=True, capture_output=True, check=False, encoding="utf-8")
        return (p.stdout or "").strip().lower() if p.returncode == 0 else ""

    def ensure_code_dataset(self, pack: dict, account: dict, env: dict) -> str:
        """Private dataset ``<user>/<pack key>``: created once per (account, commit pair), then reused."""
        ref = f"{account['username']}/{pack['key']}"
        st = self._dataset_status(ref, env)
        if "ready" not in st:
            if not st:
                with tempfile.TemporaryDirectory(prefix="xfarm-ds-") as td:
                    d = Path(td)
                    for f in codepack.files(pack):
                        shutil.copy2(f, d / f.name)
                    (d / "dataset-metadata.json").write_text(json.dumps(
                        {"title": pack["key"], "id": ref, "licenses": [{"name": "other"}]}), encoding="utf-8")
                    def create():
                        p = subprocess.run(["kaggle", "datasets", "create", "-p", str(d)], env=env,
                                           text=True, capture_output=True, check=False, encoding="utf-8")
                        msg = (p.stdout + p.stderr).strip()
                        if p.returncode == 0 and DATASET_OK_RE.search(msg):
                            return
                        cls = TransientError if is_transient(msg) else RunnerError
                        raise cls(f"kaggle datasets create {ref} failed ({p.returncode}): {msg[-400:]}")
                    retry(create, attempts=self._attempts(), what=f"datasets create {ref}")
            deadline = time.time() + float(self.cfg["kaggle"].get("dataset_wait_s", 300))
            while True:
                st = self._dataset_status(ref, env)
                if "ready" in st:
                    break
                if time.time() > deadline:
                    raise RunnerError(f"kaggle dataset {ref} not ready after waiting (status {st!r})")
                time.sleep(10)
        return ref

    def submit(self, job: dict, dry_run: bool = False) -> dict:
        acct_name = (job.get("kaggle") or {}).get("account")
        pack = self.pack(job)
        if dry_run:
            d = self.generate(job, "<account>", self.cfg.runs_dir / "_kaggle" / job["id"], pack)
            h = {"dir": str(d), "dry_run": True, "code_source": "archive" if pack else "git"}
            if pack:
                h.update(code_pack=codepack.describe(pack), code_files=[str(f) for f in codepack.files(pack)],
                         code_transport=self.transport())
            return h
        if not acct_name:
            raise RunnerError("job has no kaggle account assigned (the worker reserves one at claim time)")
        account = self.pool.get(acct_name)
        env = self._env(account)
        if self.cfg["kaggle"].get("check_running", True):
            act = self.running_kernels(account)
            if len(act) >= self.max_running():
                raise AccountBusy(acct_name, f"kaggle account {acct_name} already has {len(act)} running/queued "
                                  f"sessions (limit {self.max_running()}): {', '.join(act)}")
        d = self.generate(job, account["username"], self.cfg.runs_dir / "_kaggle" / job["id"], pack)
        if pack is not None and self.transport() == "dataset":
            self.ensure_code_dataset(pack, account, env)
        def push():
            try:
                out = run(["kaggle", "kernels", "push", "-p", str(d)], env=env, timeout=300)
            except AccountBusy:
                raise
            except RunnerError as e:
                if BUSY_RE.search(str(e)):
                    raise AccountBusy(acct_name, f"kaggle account {acct_name} is at its session limit: {e}") from e
                raise
            return parse_push(out, acct_name)
        version = retry(push, attempts=self._attempts(), what=f"kernels push {job['id']}")
        h = {"kernel": f"{account['username']}/{kernel_slug(job['id'])}", "account": acct_name,
             "submitted_at": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")}
        if version is not None:
            h["version"] = version
        if pack:
            h["code_pack"] = pack["key"]
        return h

    # ---- starter dataset access (a private dataset must be shared with every pool account) ----
    _access_cache: ClassVar[dict] = {}  # {(username, dataset): (time, ok, message)}, shared by runner instances

    def starter_access(self, account: dict) -> tuple[bool | None, str]:
        """Can this account see ``kaggle.starter_dataset``? (True, msg) / (False, how to fix) /
        (None, why unknown: no dataset configured, CLI missing, network error)."""
        ds = self.cfg["kaggle"].get("starter_dataset")
        if is_placeholder(ds):
            return None, "kaggle.starter_dataset not set"
        try:
            env = self._env(account)
        except RunnerError as e:
            return None, str(e)
        # `datasets status` is owner-only (403 for Viewers), so list one file instead: that works for
        # anyone the private dataset is shared with.
        p = subprocess.run(["kaggle", "datasets", "files", ds, "--page-size", "1"], env=env, text=True,
                           capture_output=True, check=False, encoding="utf-8")
        msg = ((p.stdout or "") + (p.stderr or "")).strip()
        low = msg.lower()
        if p.returncode == 0 and re.search(r"^\s*name\s+size", low, re.M):
            return True, f"sees {ds}"
        if re.search(r"403|404|forbidden|not found|permission|unauthori[sz]ed|does not exist", low):
            return False, (f"cannot see starter dataset {ds}: share it with Kaggle user {account['username']} "
                           f"as Viewer (kaggle.com/datasets/{ds} -> Settings -> Sharing)")
        if p.returncode == 0:
            return None, f"{ds} status: {msg[-120:] or 'empty'}"
        return None, f"kaggle datasets files {ds} failed: {msg[-160:] or f'exit {p.returncode}'}"

    def starter_blocked(self, accounts: list[dict], log=print) -> dict[str, str]:
        """{account name: reason} for enabled accounts that cannot see the starter dataset.
        Results are cached for ``kaggle.starter_check_ttl_min`` (default 30) per account; unknown
        results (network/CLI errors) never block an account."""
        ttl = float(self.cfg["kaggle"].get("starter_check_ttl_min", 30)) * 60
        ds = self.cfg["kaggle"].get("starter_dataset")
        blocked: dict[str, str] = {}
        if is_placeholder(ds):
            return blocked
        for a in accounts:
            if not a.get("enabled", True):
                continue
            try:
                acct = self.pool.get(a["name"])
            except Exception as e:  # noqa: BLE001
                log(f"[worker] kaggle: cannot read pool account {a['name']} ({e}); not checking the starter dataset")
                continue
            key = (acct["username"], ds)
            hit = self._access_cache.get(key)
            if hit and time.time() - hit[0] < ttl:
                ok, msg = hit[1], hit[2]
            else:
                ok, msg = self.starter_access(acct)
                self._access_cache[key] = (time.time(), ok, msg)
                if ok is False:
                    log(f"[worker] kaggle: skipping {a['name']}: {msg}")
                elif ok is None:
                    log(f"[worker] kaggle: starter dataset check for {a['name']} inconclusive ({msg}); using it")
            if ok is False:
                blocked[a["name"]] = msg
        return blocked

    # ---- concurrent-session limit (Kaggle: 2 running GPU sessions per account) --------
    def max_running(self) -> int:
        return int(self.cfg["kaggle"].get("max_running_kernels", 2))

    def running_kernels(self, account: dict) -> list[str]:
        """Refs of this account's kernels that are running or queued right now (Kaggle API).

        ``kernels list --mine --sort-by dateRun`` gives the recent kernels; anything run within
        the session cap is asked for its status. Interactive notebook sessions opened by hand in
        the web UI are not visible to the API (a push then fails and is classified as busy)."""
        env = self._env(account)
        out = run(["kaggle", "kernels", "list", "--mine", "--sort-by", "dateRun", "--page-size", "20", "--csv"],
                  env=env)
        lines = out.splitlines()
        i = next((n for n, ln in enumerate(lines) if ln.startswith("ref,")), None)
        if i is None:
            return []
        cutoff = dt.datetime.now(dt.timezone.utc) - dt.timedelta(
            hours=float(self.cfg["kaggle"].get("max_session_hours", 12)) + 1)
        active, checked = [], 0
        for row in csv.DictReader(io.StringIO("\n".join(lines[i:]))):
            ref = (row.get("ref") or "").strip()
            if not ref:
                continue
            ts = (row.get("lastRunTime") or "").strip()
            try:
                t = dt.datetime.fromisoformat(ts.replace("Z", "+00:00"))
                t = t if t.tzinfo else t.replace(tzinfo=dt.timezone.utc)
                if t < cutoff:
                    break  # sorted by last run: everything after this is older
            except ValueError:
                pass
            checked += 1
            if checked > 10:
                break
            st = run(["kaggle", "kernels", "status", ref], env=env, check=False)
            m = STATUS_RE.search(st)
            if m and m.group(1).lower().split(".")[-1] in ACTIVE_STATUSES:
                active.append(ref)
        return active

    def busy_accounts(self, accounts: list[dict], log=print) -> dict[str, int]:
        """{account name: running+queued sessions} for enabled accounts; unknown (API error) -> 0."""
        counts = {}
        for a in accounts:
            if not a.get("enabled", True):
                continue
            try:
                counts[a["name"]] = len(self.running_kernels(self.pool.get(a["name"])))
            except Exception as e:  # noqa: BLE001
                log(f"[worker] kaggle: cannot list running kernels of {a['name']} ({str(e)[-160:]}); assuming free")
                counts[a["name"]] = 0
        return counts

    def _account_env(self, job: dict) -> dict:
        return self._env(self.pool.get(job["remote"]["account"]))

    def status(self, job: dict) -> str:
        out = run(["kaggle", "kernels", "status", job["remote"]["kernel"]], env=self._account_env(job),
                  timeout=float((self.cfg.get("kaggle") or {}).get("cli_timeout_s", 120)))
        m = STATUS_RE.search(out)
        return (m.group(1) if m else out).lower().split(".")[-1]

    def poll(self, job: dict) -> str:
        s = self.status(job)
        if s in ("complete",):
            return "done"
        if s in ("error", "cancelacknowledged", "cancelrequested", "cancelled"):
            return "failed"
        return "running"

    _pattern_ok: ClassVar[bool | None] = None  # does this kaggle CLI have `kernels output --file-pattern`?

    def _has_file_pattern(self) -> bool:
        if KaggleRunner._pattern_ok is None:
            p = subprocess.run(["kaggle", "kernels", "output", "-h"], text=True, capture_output=True, check=False, encoding="utf-8")
            KaggleRunner._pattern_ok = "--file-pattern" in (p.stdout + p.stderr)
        return KaggleRunner._pattern_ok

    def fetch(self, job: dict, dest: Path) -> Path:
        """Download the kernel's ``out/`` folder (not the whole /kaggle/working) into ``dest/.fetch``
        and return the folder holding this job's job_result.json. The worker moves it into ``dest``.

        A previous complete download for this job is reused (no second multi-GB download after a
        crash between fetch and settle)."""
        dl = dest / ".fetch"
        try:
            return find_result_dir(dl, job["id"])
        except RunnerError:
            pass
        if dl.exists():
            shutil.rmtree(dl)
        dl.mkdir(parents=True)
        env = self._account_env(job)
        base = ["kaggle", "kernels", "output", job["remote"]["kernel"], "-p", str(dl), "-o"]
        if self._has_file_pattern():
            retry(lambda: run([*base, "--file-pattern", r"^out/"], env=env, timeout=3600),
                  attempts=self._attempts(), what=f"kernels output {job['id']}")
            try:
                return find_result_dir(dl, job["id"])
            except RunnerError:
                pass  # older bootstrap layout (no out/ prefix): fall back to everything
        retry(lambda: run(base, env=env, timeout=3600), attempts=self._attempts(), what=f"kernels output {job['id']}")
        return find_result_dir(dl, job["id"])

    def _attempts(self) -> int:
        return max(1, int(self.cfg["kaggle"].get("cli_retries", 3)))

    def cancel(self, job: dict) -> dict:
        """Kaggle's public API has no way to stop a running *script* kernel: the cancel call
        (``CancelKernelSession``) needs a session id that neither ``kernels push`` nor
        ``kernels status`` returns. So xfarm only marks the job cancelled; stop the run by hand
        (kernel page -> "Cancel run") or let it hit its time limit."""
        ref = (job.get("remote") or {}).get("kernel")
        url = f"https://www.kaggle.com/code/{ref}" if ref else "the kernel page"
        try:
            st = self.status(job) if ref else "unknown"
        except RunnerError:
            st = "unknown"
        if st in ("complete", "error", "cancelacknowledged", "cancelled"):
            return {"stopped": True, "how": f"kaggle: kernel already finished ({st})"}
        return {"stopped": False, "status": st, "url": url,
                "how": f"kaggle: no API to stop a running kernel; open {url} and click 'Cancel run' "
                       f"(account {(job.get('remote') or {}).get('account')}), or it stops at its time limit"}

    def used_hours(self, job: dict) -> float:
        start = job.get("remote", {}).get("submitted_at")
        if not start:
            return 0.0
        hrs = (dt.datetime.now(dt.timezone.utc) - parse_ts(start)).total_seconds() / 3600
        return round(min(hrs, float(self.cfg["kaggle"].get("max_session_hours", 12))), 3)
