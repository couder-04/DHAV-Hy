"""Farms: named sets of environments, each with its own scoring and locked releases.

A farm is a folder of data, envsuite/farms/<farm>/:

    farm.yaml                   name, suite (physics rules), release, active scoring file
    environments/<name>/env.yaml
    scoring/scoring_vN.md
    releases/<N>.yaml           locked digests, written by `xterra farm release`

An env.yaml is one of:

    uses: dash_standing         an existing scenario, unchanged
    uses: dash_100m_grass       with a different folder name, it runs under that name
    course: {bumps_m: 0.05}     a 100 m run at full stick; see COURSE_FIELDS

Add `driver: true` for a simulated driver who steers to hold the lane. `course` always has one.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent / "farms"
COURSE_FIELDS = {"title", "friction", "bumps_m", "cell_m", "seed"}


@dataclass
class Farm:
    name: str
    suite: str
    release: int
    scoring_path: Path
    lower_is_better: bool = False
    envs: dict = field(default_factory=dict)
    digests: dict = field(default_factory=dict)


def list_farms(root=ROOT) -> list[str]:
    return sorted(p.name for p in Path(root).iterdir() if (p / "farm.yaml").is_file())


def _course(name: str, spec: dict, where: str):
    from .scenarios import _dash
    from .scenarios_v12 import NOMINAL_GROUND
    from .terrain import Terrain, rough_patch

    unknown = set(spec) - COURSE_FIELDS
    if unknown:
        raise ValueError(f"{where}: unknown field {sorted(unknown)}; allowed: {sorted(COURSE_FIELDS)}")
    from .scenarios import DASH_END, DASH_LANE_HW
    env = _dash(name, "default")
    friction = spec.get("friction", NOMINAL_GROUND)
    terrain = Terrain(boxes=env.terrain.boxes, plane_friction=friction)
    what = "flat ground"
    if spec.get("bumps_m"):
        height = float(spec["bumps_m"])
        hf = rough_patch(int(spec.get("seed", 3100)), 1.0, DASH_END, DASH_LANE_HW + 1.0, height,
                         cell=float(spec.get("cell_m", 0.2)), step=0.005)
        hf.friction = friction
        terrain = Terrain(boxes=env.terrain.boxes, hfields=[hf], plane_z=-0.003, plane_friction=friction)
        what = f"random bumps up to {height * 100:g} cm along the full 100 m"
    return replace(env, title=spec.get("title", f"100 m, {what}"), terrain=terrain, extra={"driver": True},
                   summary=f"From standing, full forward command for 100 m on {what}, with a simulated driver "
                           "holding the lane, then stop.", since="farm")


def load_env(name: str, path: Path):
    from .scenarios import builtin_env
    where = f"{name}/{path.name}"
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(data, dict) or len(data.keys() & {"uses", "course"}) != 1:
        raise ValueError(f"{where}: needs exactly one of `uses` or `course`")
    unknown = set(data) - {"uses", "course", "driver"}
    if unknown:
        raise ValueError(f"{where}: unknown field {sorted(unknown)}")
    if "course" in data:
        return _course(name, data["course"] or {}, where)
    env = builtin_env(data["uses"])
    if data["uses"] != name:
        env = replace(env, id=name)
    return replace(env, extra={**env.extra, "driver": True}) if data.get("driver") else env


def load_farm(name: str, release: int | None = None, root=ROOT) -> Farm:
    root = Path(root)
    folder = root / name
    if not (folder / "farm.yaml").is_file():
        raise ValueError(f"unknown farm {name!r}; choose from {list_farms(root)}")
    meta = yaml.safe_load((folder / "farm.yaml").read_text(encoding="utf-8"))
    farm = Farm(name, meta["suite"], int(meta.get("release", 1) if release is None else release), folder / "scoring" / meta["scoring"],
                bool(meta.get("lower_is_better")))
    env_root = folder / "environments"
    for path in sorted(env_root.glob("*/env.yaml")) if env_root.is_dir() else []:
        env = load_env(path.parent.name, path)
        farm.envs[env.id] = env
        farm.digests[env.id] = env.digest()
    return farm


def find_env(env_id: str, root=ROOT):
    """An environment that only exists in a farm. Worker processes find them this way too."""
    for name in list_farms(root):
        path = Path(root) / name / "environments" / env_id / "env.yaml"
        if path.is_file():
            return load_env(env_id, path)
    return None
