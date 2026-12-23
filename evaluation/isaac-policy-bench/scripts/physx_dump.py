#!/usr/bin/env python3
"""ISAAC SIM ONLY. Prints the PhysX settings that matter for contact fidelity (scene solver, articulation iterations, joint passive
parameters, collider offsets, materials). Diagnostic; run on the instance."""
import sys
from pathlib import Path
import yaml, numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
from isaacsim import SimulationApp
app = SimulationApp({"headless": True})
from pxr import Usd, UsdPhysics, PhysxSchema
from core import obs
from isaac_backend import IsaacBackend
robot = yaml.safe_load((ROOT / "configs/robot.yaml").read_text()); run = yaml.safe_load((ROOT / "configs/run.yaml").read_text())
c = obs.Contract(robot)
be = IsaacBackend(str(ROOT / "assets/usd/dhav1w.usd"), str(ROOT / "assets/usd/field.usd"), c, robot, run, 0.45)
st = be.stage
def show(p, names=None):
    for a in p.GetAttributes():
        n = a.GetName()
        if a.HasValue() and (n.startswith("physx") or n.startswith("physics")) and (names is None or any(k in n for k in names)):
            print("D", p.GetPath(), n, a.Get(), flush=True)
for p in Usd.PrimRange(st.GetPseudoRoot(), Usd.TraverseInstanceProxies()):
    t = p.GetTypeName(); s = str(p.GetPath())
    if t == "PhysicsScene": show(p)
    if s == be.root_path or s.endswith("/base"): show(p, ("Articulation", "solver", "sleep", "stabil", "Iteration", "RigidBody", "linearDamping", "angularDamping", "maxDepen", "maxLinear", "maxAngular"))
    if s.endswith("FL_wheel_joint") or s.endswith("FL_calf_joint"): show(p)
    if s.endswith("FL_wheel/collisions/mesh_0/cylinder"): show(p)
    if s.startswith("/World/Field/Looks") and p.GetName() in ("phys_base",): show(p)
sys.stdout.flush(); app.close()
