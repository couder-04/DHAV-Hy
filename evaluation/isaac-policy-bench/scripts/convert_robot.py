#!/usr/bin/env python3
"""ISAAC SIM ONLY. URDF -> USD with the training model's masses and joint limits, then a post-check report.

    /isaac-sim/python.sh scripts/convert_robot.py          # writes assets/usd/dhav1w.usd and assets/usd/convert_report.json

Why overrides: the URDF (assets/urdf/dhav1w_rl.urdf) is not the model the policy was trained on. Measured here on the
laptop: URDF total mass 20.746 kg vs 22.914 kg in the MJCF (wheels 0.370 kg vs 0.562 kg each), and the calf upper joint
limit is -0.212 rad in the URDF vs -0.86 rad in the MJCF. This script imports the URDF, then overwrites masses (inertia
scaled by the same ratio) and joint limits from configs/robot.yaml, which is generated from deploy.yaml and the MJCF.

PhysX joint drives are switched OFF (stiffness = damping = 0): the PD law and the P50 torque envelope run in Python
(core/actuator.py) and are applied as joint efforts, as in training (explicit DC-motor torque). Joint damping and
Coulomb friction from the MJCF are also applied in Python (backend.explicit_passive), so the PhysX values are zero.

Every Isaac Sim call is marked VERIFY ON INSTANCE: this file has never been run. The post-check prints what was
actually produced so wrong assumptions show up immediately.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from core import actuator  # noqa: E402
from isaacsim import SimulationApp  # VERIFY ON INSTANCE

app = SimulationApp({"headless": True})

import omni.kit.commands  # noqa: E402  VERIFY ON INSTANCE
import omni.usd  # noqa: E402
import yaml  # noqa: E402
from isaacsim.core.utils.extensions import enable_extension  # noqa: E402  VERIFY ON INSTANCE
from pxr import PhysxSchema, Usd, UsdGeom, UsdPhysics  # noqa: E402

URDF = ROOT / "assets/urdf/dhav1w_rl.urdf"
OUT_DIR = ROOT / "assets/usd"
ROBOT = yaml.safe_load((ROOT / "configs/robot.yaml").read_text())
REPORT: dict = {"notes": [], "errors": []}


def note(msg):
    print(msg)
    REPORT["notes"].append(msg)


def import_urdf() -> str:
    enable_extension("isaacsim.asset.importer.urdf")          # VERIFY ON INSTANCE: extension name in 5.1.0
    app.update()
    ok, cfg = omni.kit.commands.execute("URDFCreateImportConfig")   # VERIFY ON INSTANCE: command name
    cfg.merge_fixed_joints = False
    cfg.fix_base = False
    cfg.import_inertia_tensor = True
    cfg.convex_decomp = False
    cfg.self_collision = False
    cfg.make_default_prim = True
    cfg.create_physics_scene = False
    cfg.distance_scale = 1.0
    for attr, val in (("default_drive_strength", 0.0), ("default_position_drive_damping", 0.0)):
        try:
            setattr(cfg, attr, val)                             # VERIFY ON INSTANCE: attribute names
        except Exception as e:  # noqa: BLE001
            REPORT["errors"].append(f"import config attribute {attr}: {e!r}")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    dest = str(OUT_DIR / "dhav1w_raw.usd")
    ok, prim_path = omni.kit.commands.execute("URDFParseAndImportFile", urdf_path=str(URDF), import_config=cfg,
                                              dest_path=dest)   # VERIFY ON INSTANCE: argument names, return value
    note(f"imported {URDF.name} -> {dest} (prim {prim_path})")
    return dest


def find_prim(stage, name):
    for p in stage.Traverse():
        if p.GetName() == name:
            return p
    return None


def de_instance(stage) -> int:
    """The URDF importer makes visuals/ and collisions/ instanceable; PrimRange/Traverse do not enter instances, so the wheel
    material binding in isaac_backend.py would silently bind nothing. Found on the instance (5.1.0). Make them editable."""
    n = 0
    for p in stage.Traverse():
        if p.IsInstanceable():
            p.SetInstanceable(False)
            n += 1
    note(f"de-instanced {n} prims (visuals/collisions) so colliders can be edited")
    return n


def apply_overrides(stage) -> None:
    j = ROBOT["joints"]
    masses = ROBOT["body_mass_mjcf"]
    # --- masses, inertia scaled by the same ratio
    for body, m_new in masses.items():
        p = find_prim(stage, body)
        if p is None:
            REPORT["errors"].append(f"link {body} not found in USD")
            continue
        api = UsdPhysics.MassAPI.Apply(p)
        old = api.GetMassAttr().Get()
        api.GetMassAttr().Set(float(m_new))
        di = api.GetDiagonalInertiaAttr().Get()
        if old and di is not None:
            k = float(m_new) / float(old)
            api.GetDiagonalInertiaAttr().Set(type(di)(di[0] * k, di[1] * k, di[2] * k))   # VERIFY ON INSTANCE
    # --- joint limits (USD revolute limits are in DEGREES), drives off, armature, max velocity
    for name in j["names"]:
        p = find_prim(stage, name)
        if p is None:
            REPORT["errors"].append(f"joint {name} not found in USD")
            continue
        rng = j["position_limits"].get(name)
        if rng and p.IsA(UsdPhysics.RevoluteJoint):
            rj = UsdPhysics.RevoluteJoint(p)
            rj.GetLowerLimitAttr().Set(math.degrees(rng[0]))
            rj.GetUpperLimitAttr().Set(math.degrees(rng[1]))
        drive = UsdPhysics.DriveAPI.Apply(p, "angular")
        drive.GetStiffnessAttr().Set(0.0)
        drive.GetDampingAttr().Set(0.0)
        drive.GetMaxForceAttr().Set(float(j["effort"][j["names"].index(name)]))
        pj = PhysxSchema.PhysxJointAPI.Apply(p)                          # VERIFY ON INSTANCE
        try:
            pj.CreateArmatureAttr().Set(float(j["mjcf_armature"][name]))   # VERIFY ON INSTANCE: attribute exists
            pj.CreateJointFrictionAttr().Set(0.0)                          # friction is applied in Python instead
            # Do not let PhysX clamp leg swing speed below the P50 curve's zero-torque speed (24.3 / 12.15 rad/s);
            # core/actuator.py enforces the actual torque-speed envelope every step.
            jidx = j["names"].index(name)
            v_lim = float(j["velocity_limit"][jidx])
            jkind = j["kind"][jidx]
            if jkind in ("hip", "thigh"):
                v_lim = max(v_lim, float(actuator.P50_W_ZERO))
            elif jkind == "calf":
                v_lim = max(v_lim, float(actuator.P50_W_ZERO) / 2.0)
            pj.CreateMaxJointVelocityAttr().Set(float(math.degrees(v_lim)))
        except Exception as e:  # noqa: BLE001
            REPORT["errors"].append(f"PhysxJointAPI on {name}: {e!r}")
    # --- the contact material of the wheels: friction set at run time by the ground material (multiply combine)
    for wheel in ("FL_wheel", "FR_wheel", "RL_wheel", "RR_wheel"):
        p = find_prim(stage, wheel)
        if p is None:
            continue
        for c in Usd.PrimRange(p):
            if c.HasAPI(UsdPhysics.CollisionAPI):
                note(f"wheel collider: {c.GetPath()} type {c.GetTypeName()}")


def post_check(stage) -> None:
    j = ROBOT["joints"]
    total = 0.0
    bodies = {}
    for p in stage.Traverse():
        if p.HasAPI(UsdPhysics.MassAPI):
            m = UsdPhysics.MassAPI(p).GetMassAttr().Get()
            if m:
                bodies[p.GetName()] = float(m)
                total += float(m)
    REPORT["total_mass_kg"] = total
    REPORT["expected_mass_kg"] = ROBOT["body"]["total_mass_kg_mjcf"]
    note(f"total mass {total:.4f} kg (expected {REPORT['expected_mass_kg']:.4f})")
    if abs(total - REPORT["expected_mass_kg"]) > 0.05:
        REPORT["errors"].append("total mass differs from the MJCF")
    lim = {}
    for name in j["names"]:
        p = find_prim(stage, name)
        if p and p.IsA(UsdPhysics.RevoluteJoint):
            rj = UsdPhysics.RevoluteJoint(p)
            lim[name] = [math.radians(rj.GetLowerLimitAttr().Get()), math.radians(rj.GetUpperLimitAttr().Get())]
    REPORT["joint_limits_rad"] = lim
    for name, r in j["position_limits"].items():
        if r and name in lim and (abs(lim[name][0] - r[0]) > 1e-3 or abs(lim[name][1] - r[1]) > 1e-3):
            REPORT["errors"].append(f"joint limit mismatch {name}: usd {lim[name]} vs mjcf {r}")
    # the importer makes visuals/ and collisions/ instanceable: a plain Traverse() does not enter them (found on the instance)
    cols, shapes = [], {}
    for p in Usd.PrimRange(stage.GetPseudoRoot(), Usd.TraverseInstanceProxies()):
        if p.HasAPI(UsdPhysics.CollisionAPI):
            cols.append(str(p.GetPath()))
            info = {"type": p.GetTypeName()}
            for a in ("radius", "height", "size", "axis"):
                at = p.GetAttribute(a)
                if at and at.HasValue():
                    info[a] = at.Get()
            shapes[str(p.GetPath())] = info
    REPORT["collision_prims"] = cols
    REPORT["collision_shapes"] = shapes
    note(f"{len(cols)} collision prims ; {len(lim)} revolute joints with limits")
    REPORT["body_masses"] = bodies


def main() -> int:
    raw = import_urdf()
    ctx = omni.usd.get_context()
    ctx.open_stage(raw)                                                 # VERIFY ON INSTANCE
    app.update()
    stage = ctx.get_stage()
    de_instance(stage)
    apply_overrides(stage)
    post_check(stage)
    final = str(OUT_DIR / "dhav1w.usd")
    stage.GetRootLayer().Export(final)                                   # VERIFY ON INSTANCE
    note(f"wrote {final}")
    (OUT_DIR / "convert_report.json").write_text(json.dumps(REPORT, indent=2, default=float))
    print(json.dumps({k: REPORT[k] for k in ("total_mass_kg", "errors")}, indent=2))
    return 1 if REPORT["errors"] else 0


if __name__ == "__main__":
    code = main()
    app.close()
    sys.exit(code)
