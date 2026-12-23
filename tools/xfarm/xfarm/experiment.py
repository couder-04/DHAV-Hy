"""Experiment folders: experiments/<name>/{config.yaml, policy.py}."""

from __future__ import annotations

import importlib.util
import re
import string
from importlib import resources
from pathlib import Path
from types import ModuleType
from typing import Any

import yaml

from .config import Config, deep_merge
from .history_init import DEFAULT_HISTORY_INIT, HISTORY_INIT_MODES

NAME_RE = re.compile(r"^[a-z0-9][a-z0-9_\-]{0,39}$")
FILES = ("config.yaml", "policy.py", "train_card.yaml")
TARGETS = ("kaggle", "colab", "param", "local")


def history_init_mode(exp: dict | None) -> str:
    """``obs.history_init`` of an experiment; ``standing`` when unset (xfarm >= 0.3.1)."""
    hi = (((exp or {}).get("obs") or {}).get("history_init")) or DEFAULT_HISTORY_INIT
    if hi not in HISTORY_INIT_MODES:
        raise ValueError(f"obs.history_init must be one of {HISTORY_INIT_MODES}, got {hi!r}")
    return hi


def template(name: str) -> str:
    return resources.files("xfarm").joinpath("templates", name).read_text(encoding="utf-8")


def exp_dir(cfg: Config, name: str) -> Path:
    return cfg.root / "experiments" / name


def scaffold(cfg: Config, name: str, from_exp: str | None = None, force: bool = False) -> Path:
    if not NAME_RE.match(name):
        raise ValueError(f"bad experiment name {name!r}: use a-z, 0-9, '-', '_' (max 40)")
    d = exp_dir(cfg, name)
    if d.exists() and not force:
        raise FileExistsError(f"{d} already exists")
    if from_exp and not (exp_dir(cfg, from_exp) / "config.yaml").is_file():
        raise FileNotFoundError(f"no experiment called {from_exp!r} to copy from")      # before anything is created
    d.mkdir(parents=True, exist_ok=True)
    if from_exp:
        src = exp_dir(cfg, from_exp)
        data = yaml.safe_load((src / "config.yaml").read_text(encoding="utf-8"))
        data["name"] = name
        (d / "config.yaml").write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
        (d / "policy.py").write_text((src / "policy.py").read_text(encoding="utf-8"), encoding="utf-8")
        # A new run needs its own description, so the card always starts empty.
        (d / "train_card.yaml").write_text(string.Template(template("train_card.yaml")).safe_substitute(name=name),
                                           encoding="utf-8")
    else:
        for f in FILES:
            (d / f).write_text(string.Template(template(f)).safe_substitute(name=name), encoding="utf-8")
    return d


def default_exp() -> dict:
    return yaml.safe_load(string.Template(template("config.yaml")).safe_substitute(name="x"))


def validate(exp: dict) -> list[str]:
    errs = []
    if not NAME_RE.match(str(exp.get("name", ""))):
        errs.append("name: invalid")
    tgt = (exp.get("compute") or {}).get("target")
    if tgt not in TARGETS:
        errs.append(f"compute.target must be one of {TARGETS}, got {tgt!r}")
    a = exp.get("algo") or {}
    for k in ("max_iterations", "num_steps_per_env"):
        if not isinstance(a.get(k), int) or a[k] <= 0:
            errs.append(f"algo.{k} must be a positive int")
    if not isinstance((exp.get("task") or {}).get("num_envs"), int):
        errs.append("task.num_envs must be an int")
    pd = exp.get("pd_gains", "unchanged")
    if pd not in (None, "unchanged"):
        errs.append("pd_gains: the robot's PD gains are fixed by the rules; leave it 'unchanged'")
    for k in ((exp.get("overrides") or {}).get("env") or {}):
        if any(w in str(k).lower() for w in ("stiffness", "damping", "actuator")):
            errs.append(f"overrides.env.{k}: PD gains / actuators are fixed by the rules")
    sl = (exp.get("terrain") or {}).get("max_slope_deg")
    if sl is not None and not (isinstance(sl, (int, float)) and 0 < sl < 60):
        errs.append("terrain.max_slope_deg must be a number of degrees in (0, 60)")
    com = (exp.get("domain_rand") or {}).get("com_offset_m")
    vals = com if isinstance(com, list) else [com]
    if com is not None and not all(isinstance(v, (int, float)) and 0 <= v <= 0.05 for v in vals):
        errs.append("domain_rand.com_offset_m must be metres in [0, 0.05] (a few mm per the rules)")
    hi = (exp.get("obs") or {}).get("history_init", DEFAULT_HISTORY_INIT)
    if hi not in HISTORY_INIT_MODES:
        errs.append("obs.history_init must be 'standing', 'current' or 'zeros'")
    req = exp.get("requirements")
    if req is not None and not (isinstance(req, list) and all(isinstance(r, str) and r.strip() for r in req)):
        errs.append("requirements must be a list of pip requirement strings")
    b = (exp.get("budget") or {}).get("gpu_hours")
    if not isinstance(b, (int, float)) or b <= 0:
        errs.append("budget.gpu_hours must be > 0")
    return errs


def load_files(d: Path) -> dict[str, str]:
    return {f: (d / f).read_text(encoding="utf-8") for f in FILES if (d / f).is_file()}


def parse(files: dict[str, str]) -> dict:
    exp = deep_merge(default_exp(), yaml.safe_load(files["config.yaml"]) or {})
    errs = validate(exp)
    if errs:
        raise ValueError("config.yaml: " + "; ".join(errs))
    return exp


def load(cfg: Config, name: str) -> tuple[dict, dict[str, str]]:
    d = exp_dir(cfg, name)
    if not (d / "config.yaml").is_file():
        raise FileNotFoundError(f"no experiment {name!r} (expected {d / 'config.yaml'}); run `xfarm new {name}`")
    files = load_files(d)
    return parse(files), files


def load_hooks(path: Path) -> ModuleType | None:
    if not path.is_file():
        return None
    spec = importlib.util.spec_from_file_location(f"xfarm_hooks_{abs(hash(str(path)))}", path)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader
    spec.loader.exec_module(mod)
    return mod


def materialize(files: dict[str, str], dest: Path) -> Path:
    dest.mkdir(parents=True, exist_ok=True)
    for f, text in files.items():
        (dest / f).write_text(text, encoding="utf-8")
    return dest


def apply_profile(exp: dict, profile: str) -> dict:
    """Return a copy with the smoke / full_run section applied."""
    exp = deep_merge(exp, {})
    if profile == "smoke":
        s = exp["smoke"]
        exp["task"]["num_envs"] = int(s["num_envs"])
        exp["algo"]["max_iterations"] = int(s["iterations"])
        exp["algo"]["num_steps_per_env"] = int(s["num_steps_per_env"])
        exp["eval"]["scenarios"] = list(s["scenarios"])
        exp["eval"]["video"] = False
    elif profile == "full":
        f = exp["full_run"]
        exp["task"]["num_envs"] = int(f["num_envs"])
        exp["algo"]["max_iterations"] = int(f["max_iterations"])
        exp["budget"]["gpu_hours"] = float(f["gpu_hours"])
        exp["compute"]["target"] = "param"
    return exp


def set_dotted(obj: Any, path: str, value: Any) -> None:
    """Set ``a.b.c`` on nested dicts / attributes (dict keys first)."""
    parts = path.split(".")
    for p in parts[:-1]:
        obj = obj[p] if isinstance(obj, dict) else getattr(obj, p)
    last = parts[-1]
    if isinstance(obj, dict):
        obj[last] = value
    else:
        if not hasattr(obj, last):
            raise AttributeError(f"{path}: no attribute {last!r} on {type(obj).__name__}")
        cur = getattr(obj, last)
        if isinstance(cur, tuple) and isinstance(value, list):
            value = tuple(value)
        setattr(obj, last, value)
