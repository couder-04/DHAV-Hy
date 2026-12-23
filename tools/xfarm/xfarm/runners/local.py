"""Local: run the job on this machine in a background process (CPU or local GPU)."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from .. import osutil
from .base import Runner, RunnerError, find_result_dir, marker_outcome


class LocalRunner(Runner):
    name = "local"

    def job_dir(self, job: dict) -> Path:
        return self.cfg.runs_dir / "_local" / job["id"]

    def submit(self, job: dict, dry_run: bool = False) -> dict:
        if not dry_run and job.get("kind") not in ("render", "eval"):  # train gate only
            job = self.spec_gate(job)
        d = self.job_dir(job)
        d.mkdir(parents=True, exist_ok=True)
        (d / "job.json").write_text(json.dumps(job), encoding="utf-8")
        cmd = [sys.executable, "-m", "xfarm", "run-job", str(d / "job.json"), "--out", str(d / "out")]
        if dry_run:
            return {"cmd": cmd, "dry_run": True}
        with open(d / "log.txt", "w", encoding="utf-8") as log:
            p = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, cwd=self.cfg.root,
                                 **osutil.group_kwargs())
        return {"pid": p.pid, "dir": str(d)}

    def spec_gate(self, job: dict, specs: dict | None = None) -> dict:
        """Train only where mjlab can (Linux + CUDA GPU, VRAM-scaled num_envs); see xfarm/specs.py.
        Raises RuntimeError with the reason (and a Kaggle hint) unless the job has ``force_specs``."""
        from ..experiment import apply_profile, parse
        from ..specs import gate
        n = int(apply_profile(parse(job["files"]), job.get("profile", "default"))["task"]["num_envs"])
        try:
            v = gate("train", force=bool(job.get("force_specs")), num_envs=n, specs=specs,
                     disk_path=self.cfg.runs_dir)
        except RuntimeError as e:  # the worker marks the job failed with this reason
            raise RunnerError(str(e)) from None
        job = dict(job)
        job["local_specs"] = {k: v.get(k) for k in ("ok", "forced", "reasons", "warnings", "vram_gb", "num_envs")}
        job["local_specs"].update(gpus=v["specs"].get("gpus"), os=v["specs"].get("os"))
        if v.get("num_envs") and v["num_envs"] != n:
            job["num_envs"] = v["num_envs"]
        return job

    def poll(self, job: dict) -> str:
        st = marker_outcome(self.job_dir(job) / "out")
        if st == "running" and not _alive((job.get("remote") or {}).get("pid")):
            return "failed"  # run-job died without writing DONE / FAILED (killed, OOM)
        return st

    def fetch(self, job: dict, dest: Path) -> Path:
        return find_result_dir(self.job_dir(job) / "out", job["id"])

    def cancel(self, job: dict) -> dict:
        pid = (job.get("remote") or {}).get("pid")
        if not _alive(pid):
            return {"stopped": True, "how": "local: process already gone"}
        how = osutil.kill_tree(int(pid), hard=False)  # run-job + its eval workers
        return {"stopped": True, "how": f"local: {how} (pid {pid})"}


def _alive(pid) -> bool:
    """True if ``pid`` runs (or is unknown, e.g. a job handle from another machine)."""
    return True if not pid else osutil.pid_alive(pid)
