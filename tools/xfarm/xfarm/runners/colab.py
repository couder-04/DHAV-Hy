"""Colab: generate a notebook per job; a teammate opens it and presses *Run all*.

Outputs land in the shared Drive folder (``drive.colab_root``/jobs/<id>/out).
xfarm collects them from ``drive.local_path`` (Google Drive for desktop) or from a
folder you downloaded: ``xfarm collect <job> --from <dir>``.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

from .. import codepack
from ..config import is_placeholder
from .base import Runner, RunnerError, find_result_dir, marker_outcome, remote_env
from .kaggle import bootstrap_source


def _cell(kind: str, src: str) -> dict:
    c = {"cell_type": kind, "metadata": {}, "source": src.strip("\n").splitlines(keepends=True)}
    if kind == "code":
        c.update(execution_count=None, outputs=[])
    return c


class ColabRunner(Runner):
    name = "colab"

    def job_drive_dir(self, job: dict) -> str:
        return f"{self.cfg['drive']['colab_root'].rstrip('/')}/jobs/{job['id']}"

    def local_job_dir(self, job: dict) -> Path | None:
        lp = self.cfg["drive"].get("local_path")
        return None if not lp or is_placeholder(lp) else Path(lp).expanduser() / "jobs" / job["id"]

    def pack(self, job: dict) -> dict | None:
        if codepack.code_source(self.cfg) != "archive":
            return None
        try:
            return codepack.build_pack(self.cfg, job.get("commit") or "HEAD")
        except codepack.PackError as e:
            raise RunnerError(str(e)) from e

    def settings(self, job: dict, pack: dict | None = None) -> dict:
        d = self.cfg["drive"]
        if pack is None:
            code = codepack.git_block(self.cfg, job.get("commit") or "HEAD")
        else:  # files sit next to run.ipynb in the Drive job folder; no Drive sync -> embed them
            code = codepack.settings_block(pack, f"{self.job_drive_dir(job)}/code",
                                           inline=self.local_job_dir(job) is None)
        return {"work_dir": "/content/xfarm", "out_dir": f"{self.job_drive_dir(job)}/out", "code": code,
                "starter_src": f"{d['colab_root'].rstrip('/')}/{d.get('starter_zip', 'starter.zip')}",
                "device": "cuda:0", "env": remote_env(self.cfg)}

    def notebook(self, job: dict, pack: dict | None = None) -> dict:
        how = ("Code is shipped in this job folder (no GitHub access needed)." if pack else
               "remote.code_source=git: private repos need a `GITHUB_TOKEN` Colab secret (key icon).")
        cells = [
            _cell("markdown", f"# xfarm job `{job['id']}`\nRuntime -> Change runtime type -> **GPU**, then "
                              f"**Runtime -> Run all**. Outputs go to your shared Drive folder. {how}"),
            _cell("code", "from google.colab import drive\ndrive.mount('/content/drive')\n!nvidia-smi -L"),
            _cell("code", bootstrap_source(job, self.settings(job, pack))),
        ]
        return {"nbformat": 4, "nbformat_minor": 5, "cells": cells,
                "metadata": {"accelerator": "GPU", "colab": {"provenance": []},
                             "kernelspec": {"name": "python3", "display_name": "Python 3"}}}

    def submit(self, job: dict, dry_run: bool = False) -> dict:
        pack = self.pack(job)
        nb = json.dumps(self.notebook(job, pack), indent=1)
        local = self.cfg.runs_dir / "_colab" / f"{job['id']}.ipynb"
        local.parent.mkdir(parents=True, exist_ok=True)
        local.write_text(nb, encoding="utf-8")
        handle = {"notebook": str(local), "drive_dir": self.job_drive_dir(job), "manual": True,
                  "drive_dir_rel": f"jobs/{job['id']}/out"}
        if pack:
            handle["code_pack"] = pack["key"]
        ld = self.local_job_dir(job)
        if ld and not dry_run:
            ld.mkdir(parents=True, exist_ok=True)
            if pack:
                (ld / "code").mkdir(exist_ok=True)
                for f in codepack.files(pack):
                    shutil.copy2(f, ld / "code" / f.name)
                handle["drive_code"] = f"jobs/{job['id']}/code"
            shutil.copy2(local, ld / "run.ipynb")
            handle["drive_notebook"] = f"jobs/{job['id']}/run.ipynb"
        return handle

    def poll(self, job: dict) -> str:
        ld = self.local_job_dir(job)
        return marker_outcome(ld / "out" if ld is not None else None)

    def fetch(self, job: dict, dest: Path) -> Path:
        ld = self.local_job_dir(job)
        src = Path(job.get("remote", {}).get("collect_from") or (ld / "out" if ld else ""))
        if not src or not src.exists():
            raise FileNotFoundError("Colab outputs not found; set drive.local_path or `xfarm collect --from`")
        res = find_result_dir(src, job["id"])
        dest.mkdir(parents=True, exist_ok=True)
        for n in ("job_result.json", "train_summary.json"):
            if (res / n).is_file():
                shutil.copy2(res / n, dest / n)
        for sub in ("eval", "policy", "experiment"):
            if (res / sub).is_dir():
                shutil.copytree(res / sub, dest / sub, dirs_exist_ok=True)
        return dest

    def used_hours(self, job: dict) -> float:
        return 0.0  # Colab quota is per-person, not pooled
