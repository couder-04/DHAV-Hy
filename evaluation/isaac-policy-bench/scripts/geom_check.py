#!/usr/bin/env python3
"""ISAAC SIM ONLY. Checks the imported collider geometry against the URDF: the wheel cylinder axis must be the wheel joint axis."""
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
from isaacsim import SimulationApp
app = SimulationApp({"headless": True})
from pxr import Usd, UsdGeom, UsdPhysics, Gf
st = Usd.Stage.Open(str(ROOT / "assets/usd/dhav1w.usd"))
for w in ("FL", "RR"):
    cyl = [p for p in Usd.PrimRange(st.GetPseudoRoot(), Usd.TraverseInstanceProxies()) if str(p.GetPath()).endswith(f"{w}_wheel/collisions/mesh_0/cylinder")][0]
    wheel = cyl.GetParent().GetParent().GetParent()
    m = UsdGeom.Xformable(cyl).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
    mw = UsdGeom.Xformable(wheel).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
    ax = {"X": (1,0,0), "Y": (0,1,0), "Z": (0,0,1)}[str(UsdGeom.Cylinder(cyl).GetAxisAttr().Get())]
    d_world = m.TransformDir(Gf.Vec3d(*ax)); d_wheel = mw.GetInverse().TransformDir(d_world)
    j = UsdPhysics.RevoluteJoint(st.GetPrimAtPath(f"/dhav1w/joints/{w}_wheel_joint"))
    print("G", w, "cylinder axis in wheel-link frame:", tuple(round(x, 3) for x in d_wheel.GetNormalized()), "joint axis:", j.GetAxisAttr().Get(),
          "radius", UsdGeom.Cylinder(cyl).GetRadiusAttr().Get(), "height", UsdGeom.Cylinder(cyl).GetHeightAttr().Get(),
          "scale-in-xf", tuple(round(x, 3) for x in (m.ExtractRotationMatrix().GetRow(0).GetLength(), m.ExtractRotationMatrix().GetRow(1).GetLength(), m.ExtractRotationMatrix().GetRow(2).GetLength())), flush=True)
sys.stdout.flush(); app.close()
