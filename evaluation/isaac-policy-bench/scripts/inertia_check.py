#!/usr/bin/env python3
"""ISAAC SIM ONLY. Compares mass, COM and principal inertia of every body in the converted USD with the training MJCF (via MuJoCo)."""
import sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
from isaacsim import SimulationApp
app = SimulationApp({"headless": True})
import mujoco
from pxr import Usd, UsdPhysics
st = Usd.Stage.Open(str(ROOT / "assets/usd/dhav1w.usd"))
m = mujoco.MjModel.from_xml_path(str(ROOT / "assets/xmls/scene_flat.xml"))
worst = 0.0
for p in st.Traverse():
    if not p.HasAPI(UsdPhysics.MassAPI) or p.GetName() == "dhav1w":
        continue
    name = p.GetName()
    bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, name)
    if bid < 0:
        print("I no MJCF body for", name, flush=True); continue
    api = UsdPhysics.MassAPI(p)
    mass = api.GetMassAttr().Get(); com = np.array(api.GetCenterOfMassAttr().Get()); di = np.array(api.GetDiagonalInertiaAttr().Get())
    mj_m, mj_c, mj_i = m.body_mass[bid], m.body_ipos[bid], np.sort(m.body_inertia[bid])
    e_i = np.max(np.abs(np.sort(di) - mj_i) / np.maximum(mj_i, 1e-9))
    e_c = np.linalg.norm(com - mj_c)
    worst = max(worst, e_i)
    if name in ("base", "FL_hip_link", "FL_thigh_link", "FL_calf_link", "FL_wheel") or e_i > 0.05 or e_c > 1e-3:
        print(f"I {name:14s} mass usd {mass:.4f} mjcf {mj_m:.4f} | com err {e_c*1000:.2f} mm | inertia(sorted) usd {np.round(np.sort(di),6)} mjcf {np.round(mj_i,6)} rel.err {e_i:.3f}", flush=True)
print("I worst principal-inertia relative error:", round(worst, 4), flush=True)
sys.stdout.flush(); app.close()
