"""Config: built-in defaults < config/xfarm.yaml (user-local) < env vars.

Env overrides use ``XFARM_<SECTION>__<KEY>`` (e.g. ``XFARM_QUEUE__REMOTE``).
A few common ones have short names: ``DHAV_ASSETS_DIR``, ``XFARM_BENCHMARKS``.
"""

from __future__ import annotations

import copy
import hashlib
import getpass
import os
import platform
from pathlib import Path
from typing import Any

import yaml

PLACEHOLDER = "<FILL_ME>"

DEFAULTS: dict[str, Any] = {
    "github": {
        "org": "energy-dust",
        "xfarm_repo": "xfarm",
        "environments_repo": "environments",
        "benchmarks_repo": "benchmarks",
    },
    "envsuite": {
        "git": "https://github.com/energy-dust/environments",
        "tag": "v1.2.2",
        "suite_version": "v1.2.2",   # leaderboard section + gate key; "v1" still evaluates
    },
    "queue": {
        "mode": "branch",
        "remote": None,          # None -> origin of this repo, else github org/xfarm_repo
        "branch": "queue",
        "stale_claim_min": 45,
    },
    "worker": {
        "name": None,            # None -> anonymous hash of user@host
        "targets": ["kaggle", "colab"],
        "poll_s": 120,
        "max_active": 4,
        "auto_publish": True,
        "auto_push": False,
    },
    "paths": {
        "assets_dir": PLACEHOLDER,
        "starter_dir": PLACEHOLDER,
        "benchmarks_clone": "../benchmarks",
        "envsuite_repo": "../environments",  # local environments clone the code pack is built from
        "runs_dir": "runs",
    },
    "train": {
        "task_id": PLACEHOLDER,
        "task_module": PLACEHOLDER,
        "device": "auto",
        "keep_checkpoints": 1,   # newest model_<it>.pt kept besides the exported one; "all" keeps every one
        "nan_guard": True,       # sanitise + reset envs with NaN/Inf obs/reward/done; guard actions
        "nan_guard_max_frac": 0.05,  # stop early when > this fraction of env-steps is non-finite ...
        "nan_guard_patience": 3,     # ... for this many iterations in a row (then export the last good policy)
        "mode": "split",             # split: train job exports + exits, a separate eval job scores it
                                     # combined: train + eval in one job (env.close bounded by the timeout)
        "env_close_timeout_s": 60,   # combined mode: give up on a hung env.close() after this many seconds
    },
    "eval_job": {                # split mode: the queued eval job of a train job
        "budget_h": 2.0,         # GPU hours reserved for it (frozen suite, 3 seeds)
    },
    "render": {                  # `xfarm render`: on-demand videos for a finished run
        "budget_h": 0.5,         # Kaggle GPU hours reserved for a queued render job
        "timeout_min": 60,
    },
    "drive": {
        "folder_link": PLACEHOLDER,
        "folder_id": PLACEHOLDER,
        "local_path": None,
        "colab_root": "/content/drive/MyDrive/xfarm",
        "starter_zip": "starter.zip",
    },
    "kaggle": {
        "pool_file": "secrets/pool.enc",
        "weekly_gpu_hours": 30.0,
        "max_session_hours": 11.5,
        "accelerator": "gpu",
        "starter_dataset": PLACEHOLDER,
        "code_transport": "dataset",  # dataset (private, per commit, reused) | inline (embedded in run.py)
        "dataset_wait_s": 300,
        "max_running_kernels": 2,     # Kaggle's concurrent GPU session limit per account
        "check_running": True,        # ask the Kaggle API before claiming / pushing
        "check_starter_access": True,  # skip pool accounts that cannot see starter_dataset
        "starter_check_ttl_min": 30,  # re-check each account at most this often
        "eval_reserve_min": 90,       # session minutes kept from training for checks + eval + orgcheck
        "cli_retries": 3,             # kaggle CLI calls retried on network / 429 / 5xx errors (5 s, 15 s, ...)
        "fetch_retries": 6,           # output downloads retried with backoff (2, 4, 8 ... 60 min) before failing
    },
    "remote": {
        "assets_subdir": PLACEHOLDER,  # robot assets folder inside the starter kit
        "code_source": "archive",      # archive: ship envsuite + xfarm built on the laptop (no GitHub
                                       # access remotely) | git: pip from GitHub (needs GITHUB_TOKEN secret)
    },
    "param": {
        "config_file": "config/param.yaml",
    },
    "gate": {
        "metric": "score",
        "margin_abs": 0.0,
        "margin_rel": 0.02,
        "allow_extra_falls": 0,
        "require_suite_gate": True,  # suite v1.2: safety gate + rank above the baseline
        "baseline": "leaderboard",  # or a path to a results.json
    },
    "orgcheck": {                    # organiser's starter-kit sweep after eval: reported, never scored
        "enabled": True,             # run it at the end of run-job and `xfarm eval` (needs paths.starter_dir)
        "terrain": False,            # also run their all-terrain pass (slow)
        "timeout_min": 30,           # whole check; a timeout is a warning, never a failed job
        "vx_max": None,              # forward sweep top; None -> deploy.yaml commands.vx_max -> 5.0
        "script": "scripts/eval_hs_dhav1w.sh",          # relative to paths.starter_dir
        "eval_script": "scripts/eval_policy_dhav1w.py",  # terrain pass
    },
    "checks": {                      # `xfarm smoke` / `xfarm check` deployability checks
        "act_dim": 16,               # one network, 16 outputs (12 leg position + 4 wheel velocity)
        "policy_hz": 50.0,           # organiser policy rate (deploy.yaml policy_dt = 0.02)
        "target_budget_ms": 20.0,    # one 50 Hz tick on the onboard computer (Raspberry Pi 4B)
        "laptop_budget_ms": 5.0,     # assumed ~4x slower target: <= 5 ms on one laptop CPU thread
        "max_action_std": 0.5,       # warn above this mean PPO action std (policy still exploring)
        "latency_iters": 300,
    },
}

ENV_SHORTCUTS = {
    "DHAV_ASSETS_DIR": ("paths", "assets_dir"),
    "XFARM_BENCHMARKS": ("paths", "benchmarks_clone"),
    "XFARM_STARTER_DIR": ("paths", "starter_dir"),
    "XFARM_TASK_ID": ("train", "task_id"),
    "XFARM_WORKER": ("worker", "name"),
}


def is_placeholder(v: Any) -> bool:
    return v is None or (isinstance(v, str) and "<FILL_ME" in v)


def find_root(start: Path | None = None) -> Path:
    """Repo root: $XFARM_ROOT, else the nearest parent with config/ + experiments/ or pyproject."""
    env = os.environ.get("XFARM_ROOT")
    if env:
        return Path(env).expanduser().resolve()
    p = (start or Path.cwd()).resolve()
    for cand in (p, *p.parents):
        if (cand / "experiments").is_dir() and (cand / "config").is_dir():
            return cand
        pp = cand / "pyproject.toml"
        if pp.is_file() and 'name = "xfarm"' in pp.read_text(encoding="utf-8", errors="ignore"):
            return cand
    return p


def deep_merge(base: dict, extra: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in (extra or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def _coerce(s: str) -> Any:
    try:
        return yaml.safe_load(s)
    except yaml.YAMLError:
        return s


class Config(dict):
    """dict with helpers; ``cfg.root`` is the repo root."""

    root: Path

    def get_path(self, section: str, key: str) -> Path | None:
        v = self[section].get(key)
        if is_placeholder(v):
            return None
        p = Path(str(v)).expanduser()
        return p if p.is_absolute() else (self.root / p).resolve()

    @property
    def runs_dir(self) -> Path:
        return self.get_path("paths", "runs_dir") or (self.root / "runs")

    @property
    def worker_name(self) -> str:
        """Handle shown in the queue. Set worker.name to a nickname; default is an anonymous hash."""
        if self["worker"].get("name"):
            return str(self["worker"]["name"])
        raw = f"{getpass.getuser()}@{platform.node() or 'host'}"
        return "w-" + hashlib.sha1(raw.encode()).hexdigest()[:8]


def load_config(root: Path | None = None, path: Path | None = None, env: dict | None = None) -> Config:
    root = root or find_root()
    env = os.environ if env is None else env
    data = copy.deepcopy(DEFAULTS)
    user = path or Path(env.get("XFARM_CONFIG", root / "config" / "xfarm.yaml"))
    if user.is_file():
        data = deep_merge(data, yaml.safe_load(user.read_text(encoding="utf-8")) or {})
    for var, (sec, key) in ENV_SHORTCUTS.items():
        if env.get(var):
            data.setdefault(sec, {})[key] = env[var]
    for var, val in env.items():
        if var.startswith("XFARM_") and "__" in var:
            sec, key = var[len("XFARM_"):].lower().split("__", 1)
            data.setdefault(sec, {})[key] = _coerce(val)
    cfg = Config(data)
    cfg.root = root
    return cfg
