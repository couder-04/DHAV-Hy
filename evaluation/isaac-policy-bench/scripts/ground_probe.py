#!/usr/bin/env python3
"""ISAAC SIM ONLY. Is the robot sinking into the ground? Runs the policy-free PD hold and logs, every 0.25 s, the lowest point of each wheel
(centre z - radius) and every body's z, plus the ground collider's world bounds and a PhysX raycast to the ground."""
import sys
from pathlib import Path
import numpy as np, yaml
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
from isaacsim import SimulationApp
app = SimulationApp({"headless": True})
from pxr import Usd, UsdGeom, Gf
from core import actuator, obs
from isaac_backend import IsaacBackend
robot = yaml.safe_load((ROOT / "configs/robot.yaml").read_text()); run = yaml.safe_load((ROOT / "configs/run.yaml").read_text())
c = obs.Contract(robot); j = robot["joints"]
limits = actuator.ActuatorLimits(c.kind, c.effort, j["saturation"], j["velocity_limit"])
be = IsaacBackend(str(ROOT / "assets/usd/dhav1w.usd"), str(ROOT / "assets/usd/field.usd"), c, robot, run, robot["body"]["init_pos_z"])
cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_])
for p in be.stage.Traverse():
    if str(p.GetPath()).startswith("/World/Field/Physics/Ground/rect_"):
        r = cache.ComputeWorldBound(p).ComputeAlignedRange()
        print("G ground", p.GetPath(), "min", tuple(round(v, 3) for v in r.GetMin()), "max", tuple(round(v, 3) for v in r.GetMax()), flush=True)
import os
be.init_z = float(os.environ.get("INIT_Z", be.init_z))
mu = 0.6
be.reset((-50.6, 0.0), 0.0, mu, mu, 0.0, 0.0, np.zeros(3))
from omni.physx import get_physx_scene_query_interface
sq = get_physx_scene_query_interface()
def ray(x, y):
    h = sq.raycast_closest((x, y, 2.0), (0.0, 0.0, -1.0), 5.0)
    return (round(2.0 - h["distance"], 4), h["collision"]) if h and h.get("hit") else None
print("G ray down at spawn:", ray(-50.6, 0.0), flush=True)
targets = np.where(c.is_wheel, 0.0, c.default); dt = float(run["physics"]["dt"])
print("G   t    base_z  wheel centre z (FL FR RL RR)       lowest wheel pt   min body z   ray@base", flush=True)
for k in range(int(float(os.environ.get("SECONDS", 3.0)) / dt)):
    s = be.state()
    tau = actuator.torque_law(s["q"], s["dq"], targets, c.kp, c.kd, c.is_wheel)
    if getattr(be, "explicit_passive", False):
        tau = tau - c.passive_damping * s["dq"] - c.passive_friction * np.tanh(s["dq"] / 0.05)
    be.apply_torque(limits.clip(tau, s["dq"], 1.0)); be.step()
    if k % int(float(os.environ.get('EVERY', 0.25)) / dt) == 0 or False:
        wz = s["wheel_pos"][:, 2]
        allz = [float(w.get_world_poses()[0][0][2]) for w in [__import__("isaacsim.core.prims", fromlist=["RigidPrim"]).RigidPrim(p) for p in []]] if False else []
        print("G %5.2f  %6.3f  %s   %7.3f   %s" % (k * dt, s["pos"][2], np.round(wz, 3), wz.min() - 0.086, ray(float(s["pos"][0]), float(s["pos"][1]))), flush=True)
sys.stdout.flush(); app.close()
