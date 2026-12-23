#!/usr/bin/env python3
"""Backend sanity check with NO policy: hold the default pose with the real torque law (zero action) and print what happens.

    /isaac-sim/python.sh scripts/pd_hold_test.py --backend isaac      # on the instance
    python scripts/pd_hold_test.py --backend mujoco                    # laptop reference

A correct backend settles the robot on its wheels at roughly the same base height, with tilt near 0 and wheels near rest, in both
simulators. A large difference localises a simulator-setup bug (joint axis/sign, colliders, mass, gains) before any policy runs.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from core import actuator, metrics, obs  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", choices=("isaac", "mujoco"), default="isaac")
    ap.add_argument("--seconds", type=float, default=3.0)
    ap.add_argument("--variant", default="baseline", help="isaac only: baseline | noccd | noexpl | iters | noccd_iters  (A/B of PhysX settings)")
    ap.add_argument("--mj-contact", default="xml", help="mujoco only: xml (MJCF wheel, condim 6, rolling 0.01 m) | training (condim 3, no rolling)")
    a = ap.parse_args()
    robot = yaml.safe_load((ROOT / "configs/robot.yaml").read_text())
    run = yaml.safe_load((ROOT / "configs/run.yaml").read_text())
    field = yaml.safe_load((ROOT / "configs/field.yaml").read_text())
    c = obs.Contract(robot)
    j = robot["joints"]
    limits = actuator.ActuatorLimits(c.kind, c.effort, j["saturation"], j["velocity_limit"])
    app = None
    if a.backend == "isaac":
        from isaacsim import SimulationApp
        app = SimulationApp({"headless": True})
        from isaac_backend import IsaacBackend
        be = IsaacBackend(str(ROOT / "assets/usd/dhav1w.usd"), str(ROOT / "assets/usd/field.usd"), c, robot, run,
                          robot["body"]["init_pos_z"])
    else:
        from core.mujoco_backend import MujocoBackend
        be = MujocoBackend(str(ROOT / "assets/xmls/scene_flat.xml"), c.names, dt=run["physics"]["dt"], default_pos=c.default,
                           init_z=robot["body"]["init_pos_z"], contact=a.mj_contact)
    if a.backend == "isaac":
        from pxr import Usd
        v = a.variant
        scene = [p for p in be.stage.Traverse() if p.GetTypeName() == "PhysicsScene"][0]
        base = be.stage.GetPrimAtPath(be.base_path)
        if "noccd" in v:
            scene.GetAttribute("physxScene:enableCCD").Set(False)
        if "noexpl" in v:
            be.explicit_passive = False
        if "iters" in v:
            base.GetAttribute("physxArticulation:solverPositionIterationCount").Set(64)
            base.GetAttribute("physxArticulation:solverVelocityIterationCount").Set(4)
    mu = 0.6
    be.reset((-50.6, 0.0), 0.0, mu, mu, 0.0, 0.0, np.zeros(3))
    targets = np.where(c.is_wheel, 0.0, c.default)
    dt = float(run["physics"]["dt"])
    n = int(a.seconds / dt)
    out = []
    for k in range(n):
        s = be.state()
        tau = actuator.torque_law(s["q"], s["dq"], targets, c.kp, c.kd, c.is_wheel)
        if getattr(be, "explicit_passive", False):
            tau = tau - c.passive_damping * s["dq"] - c.passive_friction * np.tanh(s["dq"] / 0.05)
        tau = limits.clip(tau, s["dq"], 1.0)
        be.apply_torque(tau)
        be.step()
        if k % int(0.25 / dt) == 0 or k == n - 1:
            tilt = metrics.tilt_deg_from_gravity(obs.projected_gravity(s["quat_wxyz"]))
            out.append((k * dt, float(s["pos"][2]), tilt, float(s["pos"][0] - (-50.6)), np.abs(s["dq"][c.is_wheel]).max(),
                        np.abs(s["q"][~c.is_wheel] - c.default[~c.is_wheel]).max()))
    late = np.array([r for r in out if r[0] >= 1.5])
    print(f"PD_SUMMARY backend={a.backend} variant={a.variant} height_mean={late[:,1].mean():.3f} tilt_mean={late[:,2].mean():.2f} "
          f"tilt_max={late[:,2].max():.2f} wheel_dq_mean={late[:,4].mean():.3f}", flush=True)
    print(f"PD_HOLD backend={a.backend}  t[s]  height[m]  tilt[deg]  drift_x[m]  max|wheel dq|  max|leg q-default|", flush=True)
    for r in out:
        print("PD_HOLD  %5.2f  %7.3f  %6.2f  %7.3f  %8.3f  %8.4f" % r, flush=True)
    if app is not None:
        app.close()


if __name__ == "__main__":
    main()
