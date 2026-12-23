#!/usr/bin/env python3
"""Run the full evaluation pipeline in MuJoCo on the laptop (no Isaac Sim): the same episode code, observation
builder, policy, torque law and P50 envelope that run_policy.py uses on the instance.

    python scripts/mujoco_selfcheck.py [--scenario flat_speed_sweep] [--label vx=2] [--profile ideal] [--seed 0]

This verifies the Python side of the port. It does NOT verify anything about Isaac Sim / PhysX.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from core import actuator, episode, metrics, obs, scenarios  # noqa: E402
from core.mujoco_backend import MujocoBackend  # noqa: E402
from core.policy import TorchPolicy  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenario", default="flat_speed_sweep")
    ap.add_argument("--label", default=None, help="substring of the episode label, e.g. vx=2")
    ap.add_argument("--profile", default="ideal", choices=["ideal", "nominal"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-episodes", type=int, default=1)
    ap.add_argument("--out", default=None, help="write metrics JSON here")
    ap.add_argument("--run", default=str(ROOT / "configs/run.yaml"), help="run.yaml (e.g. one with dt 0.0005 / decimation 40)")
    ap.add_argument("--contact", default="training", choices=["training", "xml"])
    ap.add_argument("--robot", default=str(ROOT / "configs/robot.yaml"), help="robot.yaml to use (e.g. one made with --gains-from deploy)")
    a = ap.parse_args()
    robot = yaml.safe_load(Path(a.robot).read_text())
    run = yaml.safe_load(Path(a.run).read_text())
    field = yaml.safe_load((ROOT / "configs/field.yaml").read_text())
    c = obs.Contract(robot)
    j = robot["joints"]
    limits = actuator.ActuatorLimits(c.kind, c.effort, j["saturation"], j["velocity_limit"])
    eps = [e for e in scenarios.expand(run, field, {a.scenario}) if a.label is None or a.label in e["label"]]
    if not eps:
        print("no matching episode"); return 2
    be = MujocoBackend(str(ROOT / "assets/xmls/scene_flat.xml"), c.names, dt=run["physics"]["dt"], default_pos=c.default,
                       init_z=robot["body"]["init_pos_z"], contact=a.contact)
    pol = TorchPolicy(str(ROOT / run["policy"]["path"]))
    out = []
    for e in eps[: a.max_episodes]:
        r = episode.run_episode(be, pol, c, limits, e, a.profile, a.seed, run, field)
        m = r["metrics"]
        out.append(m)
        print(f"{e['scenario']}/{e['label']} [{a.profile}] fell={m['fell']} peak_vx={m['peak_vx']:.2f} mean_vx={m['mean_vx']:.2f} "
              f"rmse_vx={m['rmse_vx']:.2f} peak_tilt={m['peak_tilt_deg']:.1f} CoT={m['cost_of_transport']} t={m['duration_s']:.1f}s")
    if a.out:
        Path(a.out).write_text(json.dumps(out, indent=2, default=float))
    return 0


if __name__ == "__main__":
    sys.exit(main())
