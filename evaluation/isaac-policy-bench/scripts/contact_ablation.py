#!/usr/bin/env python3
"""MuJoCo-only ablation: how does a policy's top speed depend on the wheel contact model?

    python scripts/contact_ablation.py [--vx 5] [--seed 0] [--profile ideal]

Runs flat_speed_sweep at the given command with the real policy and robot model through the same episode code as
run_policy.py, varying only the wheel contact / rolling-resistance model. Writes results/contact_ablation.json.
This does not involve Isaac Sim; it is here to show how sensitive the policy is to something PhysX does not have.
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from core import actuator, episode, obs, scenarios  # noqa: E402
from core.mujoco_backend import MujocoBackend  # noqa: E402
from core.policy import TorchPolicy  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vx", type=float, default=5.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--profile", default="ideal")
    a = ap.parse_args()
    robot = yaml.safe_load((ROOT / "configs/robot.yaml").read_text())
    run = yaml.safe_load((ROOT / "configs/run.yaml").read_text())
    field = yaml.safe_load((ROOT / "configs/field.yaml").read_text())
    c = obs.Contract(robot)
    j = robot["joints"]
    lim = actuator.ActuatorLimits(c.kind, c.effort, j["saturation"], j["velocity_limit"])
    ep0 = [e for e in scenarios.expand(run, field, {"flat_speed_sweep"}) if e["label"] == f"vx={a.vx:g}"][0]
    pol = TorchPolicy(str(ROOT / run["policy"]["path"]))
    cases = [("condim 3, no rolling (training contact)", dict(contact="training"), 0.0)]
    cases += [(f"condim 3 + explicit wheel torque {rr:g} m", dict(contact="training"), rr) for rr in (0.01, 0.03)]
    cases += [(f"condim 6, contact rolling friction {rr:g} m", dict(contact="xml", contact_override=(6, 0.0, rr)), 0.0)
              for rr in (0.0005, 0.002, 0.005, 0.01, 0.02, 0.05)]
    cases += [("condim 6, tors 0.02 + rolling 0.01 m (the MJCF wheel)", dict(contact="xml", contact_override=(6, 0.02, 0.01)), 0.0)]
    rows = []
    print(f"command vx = {a.vx:g} m/s, profile {a.profile}, seed {a.seed}; one episode each (not a statistic)")
    for name, kw, rr in cases:
        ep = copy.deepcopy(ep0)
        ep["overrides"] = {"rolling_resistance_m": rr}
        be = MujocoBackend(str(ROOT / "assets/xmls/scene_flat.xml"), c.names, dt=run["physics"]["dt"], default_pos=c.default,
                           init_z=robot["body"]["init_pos_z"], **kw)
        m = episode.run_episode(be, pol, c, lim, ep, a.profile, a.seed, run, field)["metrics"]
        rows.append({"case": name, "peak_vx": m["peak_vx"], "mean_vx": m["mean_vx"], "fell": m["fell"]})
        print(f"{name:58s} peak {m['peak_vx']:5.2f}  mean {m['mean_vx']:5.2f}  fell {m['fell']}")
    out = ROOT / "results" / "contact_ablation.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps({"vx_cmd": a.vx, "profile": a.profile, "seed": a.seed, "rows": rows}, indent=2))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
