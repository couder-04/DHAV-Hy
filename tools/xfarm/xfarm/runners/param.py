"""PARAM (SLURM) over ssh. Compute nodes are offline, so the login node is the staging area:

1. ``mkdir`` the remote job dir;  2. upload the code pack (envsuite + xfarm wheels built on the
laptop, see ``xfarm.codepack``; once per commit), job.json, run.sbatch;  3. (once per pack)
create a venv on the login node and install both from the pack (dependencies from PyPI if the
login node has internet, else from an uploaded wheelhouse; never from GitHub);  4. upload the starter kit once;  5. ``sbatch``; poll ``squeue``/``sacct``;
fetch ``out/`` with rsync (scp fallback). ``xfarm submit ... --dry-run`` prints all of it.
"""

from __future__ import annotations

import re
import shlex
import shutil
import string
import subprocess
from importlib import resources
from pathlib import Path

import yaml

from .. import codepack
from ..config import PLACEHOLDER, Config, is_placeholder
from .base import Runner, RunnerError, find_result_dir, remote_env, run

REQUIRED = ("host", "user", "ssh_key", "partition", "account", "qos", "gres", "max_cores", "remote_workdir")


PARAM_DEFAULTS = {**{k: PLACEHOLDER for k in REQUIRED}, "port": 22, "time_limit": "24:00:00",
                  "module_loads": [], "python": "python3", "login_node_internet": True, "mujoco_gl": "egl"}


def load_param_config(cfg: Config, path: Path | None = None) -> dict:
    p = path or cfg.get_path("param", "config_file")
    ex = cfg.root / "config" / "param.example.yaml"
    src = p if p and p.is_file() else ex
    data = yaml.safe_load(src.read_text(encoding="utf-8")) if src.is_file() else {}
    data = {**PARAM_DEFAULTS, **(data or {})}
    data["_source"] = str(src) if src.is_file() else "built-in placeholders"
    return data


def missing(pc: dict) -> list[str]:
    bad = [k for k in REQUIRED if is_placeholder(pc.get(k))]
    if any(is_placeholder(m) for m in pc.get("module_loads") or []):
        bad.append("module_loads")
    return bad


class ParamRunner(Runner):
    name = "param"

    def __init__(self, cfg: Config, pc: dict | None = None):
        super().__init__(cfg)
        self.pc = pc or load_param_config(cfg)

    # ---- paths ----------------------------------------------------------
    @property
    def wd(self) -> str:
        return str(self.pc["remote_workdir"]).rstrip("/")

    def remote_job_dir(self, job: dict) -> str:
        return f"{self.wd}/jobs/{job['id']}"

    def venv(self, job: dict, pack: dict | None = None) -> str:
        return f"{self.wd}/venvs/{pack['key'] if pack else (job.get('commit') or 'head')[:12]}"

    def pack(self, job: dict) -> dict | None:
        if codepack.code_source(self.cfg) != "archive":
            return None
        try:
            return codepack.build_pack(self.cfg, job.get("commit") or "HEAD")
        except codepack.PackError as e:
            raise RunnerError(str(e)) from e

    def ssh_base(self) -> list[str]:
        pc = self.pc
        return ["ssh", "-i", str(Path(str(pc["ssh_key"])).expanduser()), "-p", str(pc.get("port", 22)),
                "-o", "BatchMode=yes", "-o", "ConnectTimeout=20", f"{pc['user']}@{pc['host']}"]

    def ssh(self, remote_cmd: str) -> list[str]:
        return [*self.ssh_base(), remote_cmd]

    def copy_up(self, local: str, remote: str, recursive: bool = False) -> list[str]:
        pc = self.pc
        key = str(Path(str(pc["ssh_key"])).expanduser())
        if shutil.which("rsync"):
            return ["rsync", "-az", "--partial", "-e", f"ssh -i {shlex.quote(key)} -p {pc.get('port', 22)}",
                    local + ("/" if recursive else ""), f"{pc['user']}@{pc['host']}:{remote}"]
        return ["scp", "-i", key, "-P", str(pc.get("port", 22)), *(["-r"] if recursive else []),
                local, f"{pc['user']}@{pc['host']}:{remote}"]

    def copy_down(self, remote: str, local: str) -> list[str]:
        pc = self.pc
        key = str(Path(str(pc["ssh_key"])).expanduser())
        if shutil.which("rsync"):
            return ["rsync", "-az", "-e", f"ssh -i {shlex.quote(key)} -p {pc.get('port', 22)}",
                    f"{pc['user']}@{pc['host']}:{remote}/", local + "/"]
        return ["scp", "-i", key, "-P", str(pc.get("port", 22)), "-r", f"{pc['user']}@{pc['host']}:{remote}", local]

    # ---- rendering --------------------------------------------------------
    def sbatch(self, job: dict, pack: dict | None = None) -> str:
        pc, jd = self.pc, self.remote_job_dir(job)
        exp_cpus = 8
        cpus = min(exp_cpus, int(pc["max_cores"])) if str(pc.get("max_cores", "")).isdigit() else exp_cpus
        env = remote_env(self.cfg)
        sub = env.pop("XFARM_REMOTE_ASSETS_SUBDIR", None)
        exports = "\n".join(f"export {k}={shlex.quote(v)}" for k, v in sorted(env.items()))
        tpl = resources.files("xfarm").joinpath("templates", "param.sbatch").read_text(encoding="utf-8")
        return string.Template(tpl).substitute(
            job_name=f"xfarm-{job['experiment']}"[:40], job_id=job["id"], partition=pc["partition"],
            account=pc["account"], qos=pc["qos"], gres=pc["gres"], cpus=cpus,
            time_limit=pc.get("time_limit", "24:00:00"), job_dir=jd,
            module_loads="\n".join(pc.get("module_loads") or []), mujoco_gl=pc.get("mujoco_gl", "egl"),
            starter_dir=f"{self.wd}/starter", assets_dir=f"{self.wd}/starter/{sub}" if sub else f"{self.wd}/assets",
            env_exports=exports, venv=self.venv(job, pack))

    def plan(self, job: dict, stage: Path, pack: dict | None = None) -> list[tuple[str, list[str]]]:
        """Ordered (description, argv) steps; ``stage`` holds the local files to upload."""
        pc, jd, venv = self.pc, self.remote_job_dir(job), self.venv(job, pack)
        es = self.cfg["envsuite"]
        mods = "; ".join(pc.get("module_loads") or []) or "true"
        q = shlex.quote
        online = pc.get("login_node_internet", True)
        pip = f"{venv}/bin/pip install --progress-bar off"
        if not online:
            pip += f" --no-index --find-links {self.wd}/wheelhouse"
        if pack:
            cd = f"{self.wd}/code/{pack['key']}"
            e, x = pack["envsuite"], pack["xfarm"]
            reqs = (f"{q(e['dist'] + '[' + e['extras'] + '] @ file://' + cd + '/' + e['file'])} "
                    f"{q(x['dist'] + '[' + x['extras'] + '] @ file://' + cd + '/' + x['file'])}")
            code_steps = [("upload code pack (once per commit; rsync skips it after)",
                           self.copy_up(pack["dir"], cd, recursive=True))]
            mk = f"mkdir -p {jd} {self.wd}/venvs {self.wd}/starter {cd}"
        else:  # remote.code_source: git
            env_req = ("dhav-envsuite[onnx,torch] @ git+" + es["git"] + "@" + es["tag"]) if online \
                else "dhav-envsuite[onnx,torch]"
            reqs = f"{q(env_req)} {q(jd + '/xfarm-src.tar.gz[train]')}"
            code_steps = [("upload code archive", self.copy_up(str(stage / "xfarm-src.tar.gz"),
                                                               f"{jd}/xfarm-src.tar.gz"))]
            mk = f"mkdir -p {jd} {self.wd}/venvs {self.wd}/starter"
        upgrade = f"{venv}/bin/pip install --progress-bar off -U pip && " if online else ""
        install = (f"{mods}; test -x {venv}/bin/python || ({pc.get('python', 'python3')} -m venv {venv} && "
                   f"{upgrade}{pip} {reqs} || (rm -rf {venv}; exit 1))")
        wheel_steps = [] if online else [
            ("upload linux wheelhouse (build: xfarm param wheelhouse)",
             self.copy_up(str(self.wheelhouse_dir()), f"{self.wd}/wheelhouse", recursive=True))]
        starter = self.cfg.get_path("paths", "starter_dir")
        steps = [
            ("create remote dirs", self.ssh(mk)),
            *code_steps,
            ("upload job.json + run.sbatch", self.copy_up(str(stage / "job"), jd, recursive=True)),
            *wheel_steps,
            ("upload starter kit (skipped by rsync if unchanged)",
             self.copy_up(str(starter or "<paths.starter_dir>"), f"{self.wd}/starter", recursive=True)),
            ("create venv on login node (once per code pack)", self.ssh(install)),
            ("submit", self.ssh(f"cd {jd} && sbatch run.sbatch")),
        ]
        return steps

    def wheelhouse_dir(self) -> Path:
        return self.cfg.runs_dir / "_param" / "wheelhouse"

    def build_wheelhouse(self, python_version: str = "3.12") -> list[list[str]]:
        """Commands that fill a linux wheelhouse for an offline login node (run on any OS)."""
        es, wh = self.cfg["envsuite"], str(self.wheelhouse_dir())
        git = codepack.code_source(self.cfg) == "git"  # archive: envsuite ships in the code pack
        return [
            *([["python", "-m", "pip", "wheel", "--no-deps", "-w", wh, f"git+{es['git']}@{es['tag']}"]] if git else []),
            ["python", "-m", "pip", "download", "-d", wh, "--platform", "manylinux_2_28_x86_64",
             "--platform", "manylinux2014_x86_64", "--python-version", python_version, "--only-binary=:all:",
             "mjlab==1.5.3", "torch", "onnx", "onnxruntime", "tensorboard", "pyyaml", "cryptography",
             "setuptools", "wheel", "pillow", "mujoco", "numpy", "imageio", "imageio-ffmpeg"],
        ]

    def stage(self, job: dict, dest: Path, pack: dict | None = None) -> Path:
        import json
        (dest / "job").mkdir(parents=True, exist_ok=True)
        (dest / "job" / "job.json").write_text(json.dumps(job), encoding="utf-8")
        (dest / "job" / "run.sbatch").write_text(self.sbatch(job, pack), encoding="utf-8", newline="\n")
        return dest

    def submit(self, job: dict, dry_run: bool = False) -> dict:
        pack = self.pack(job)
        stage = self.stage(job, self.cfg.runs_dir / "_param" / job["id"], pack)
        steps = self.plan(job, stage, pack)
        if dry_run:
            print(f"# PARAM dry run for {job['id']}  (settings: {self.pc.get('_source')})")
            print(f"# code: {codepack.describe(pack) if pack else 'remote.code_source=git'}")
            gaps = missing(self.pc)
            if gaps:
                print(f"# NOTE placeholders still to fill: {', '.join(gaps)}")
            print("# ---- run.sbatch ----")
            print((stage / "job" / "run.sbatch").read_text(encoding="utf-8"))
            print("# ---- transfer / submit plan ----")
            for i, (desc, argv) in enumerate(steps, 1):
                print(f"{i}. {desc}\n   {shlex.join(argv)}")
            return {"dry_run": True, "stage": str(stage), **({"code_pack": pack["key"]} if pack else {})}
        gaps = missing(self.pc)
        if gaps:
            raise RunnerError(f"config/param.yaml has placeholders: {', '.join(gaps)}")
        if pack is None:
            subprocess.run(["git", "archive", "--format=tar.gz", "--prefix=xfarm/", "-o",
                            str(stage / "xfarm-src.tar.gz"), job.get("commit") or "HEAD"], cwd=self.cfg.root,
                           check=True)
        out = ""
        for desc, argv in steps:
            print(f"[param] {desc}")
            out = run(argv)
        m = re.search(r"Submitted batch job (\d+)", out)
        if not m:
            raise RunnerError(f"sbatch: unexpected output {out!r}")
        return {"slurm_job": m.group(1), "remote_dir": self.remote_job_dir(job),
                **({"code_pack": pack["key"]} if pack else {})}

    def poll(self, job: dict) -> str:
        jid = job["remote"]["slurm_job"]
        st = run(self.ssh(f"squeue -h -j {jid} -o %T"), check=False).strip()
        if st:
            return "running"
        st = run(self.ssh(f"sacct -j {jid} -n -X -o State"), check=False).strip().split()
        s = st[0] if st else "UNKNOWN"
        if s.startswith("COMPLETED"):
            return "done"
        if s in ("PENDING", "RUNNING", "CONFIGURING", "COMPLETING", "UNKNOWN"):
            return "running"
        return "failed"

    def fetch(self, job: dict, dest: Path) -> Path:
        dest.mkdir(parents=True, exist_ok=True)
        run(self.copy_down(f"{job['remote']['remote_dir']}/out", str(dest)))
        return find_result_dir(dest, job["id"])

    def cancel(self, job: dict) -> dict:
        if job.get("remote", {}).get("slurm_job"):
            run(self.ssh(f"scancel {job['remote']['slurm_job']}"), check=False)
            return {"stopped": True, "how": f"param: scancel {job['remote']['slurm_job']}"}
        return {"stopped": False, "how": "param: no slurm job id on the handle"}
