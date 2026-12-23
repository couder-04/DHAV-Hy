#!/usr/bin/env python3
"""Builds assets/usd/field.usd from configs/field.yaml. Needs `pxr` only (Isaac Sim's, or `pip install usd-core`).

    python scripts/build_field.py [--seed 0] [--out assets/usd/field.usd] [--no-mdl]
    /isaac-sim/python.sh scripts/build_field.py            # on the instance (uses MDL grass / HDRI if the container has them)
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
try:
    import pxr  # noqa: F401  (laptop: usd-core)
    _app = None
except ModuleNotFoundError:   # Isaac Sim's python: pxr only exists once the SimulationApp has started (found on the instance)
    from isaacsim import SimulationApp
    _app = SimulationApp({"headless": True})
from core import field_usd  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=str(ROOT / "assets/usd/field.usd"))
    ap.add_argument("--no-mdl", action="store_true", help="always use the procedural grass textures")
    ap.add_argument("--env", default=None, help="environment preset (configs/environment.yaml): with terrain.enabled the ground is the uneven terrain mesh; written to assets/usd/field_<preset>.usd")
    ap.add_argument("--env-set", action="append", default=[], metavar="KEY=VALUE")
    a = ap.parse_args()
    field = yaml.safe_load((ROOT / "configs/field.yaml").read_text())
    envir = None
    out = a.out
    if a.env or a.env_set:
        from core import environment
        sets = {kv.partition("=")[0].strip(): yaml.safe_load(kv.partition("=")[2]) for kv in a.env_set}
        envir = environment.Environment(environment.load_config(ROOT / "configs/environment.yaml", a.env, sets), field)
        if a.out == str(ROOT / "assets/usd/field.usd"):
            out = str(ROOT / f"assets/usd/field_{a.env or 'custom'}.usd")
    rep = field_usd.build_field(field, out, seed=a.seed, texture_dir=ROOT / "assets/textures", use_mdl=not a.no_mdl, env=envir)
    print(json.dumps(rep, indent=2), flush=True)
    if _app is not None:
        _app.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
