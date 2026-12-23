#!/usr/bin/env python3
"""ISAAC SIM ONLY. Checks that every Isaac Sim / USD symbol used by this project exists in the installed 5.1.0.

    /isaac-sim/python.sh scripts/api_probe.py        # ~1 minute, run it FIRST on the instance

Prints OK / MISSING per symbol and the installed version, exits 1 if anything is missing. A MISSING line tells you
exactly which `# VERIFY ON INSTANCE` call in scripts/ needs a different name. It does not run any simulation.
"""
from __future__ import annotations

import importlib
import sys

from isaacsim import SimulationApp  # VERIFY ON INSTANCE

app = SimulationApp({"headless": True})

CHECKS = [
    ("isaacsim.core.api", "World"), ("isaacsim.core.api.objects", "DynamicCylinder"), ("isaacsim.core.api.objects", "GroundPlane"),
    ("isaacsim.core.prims", "SingleArticulation"), ("isaacsim.core.prims", "RigidPrim"),
    ("isaacsim.core.utils.stage", "add_reference_to_stage"), ("isaacsim.core.utils.types", "ArticulationAction"),
    ("isaacsim.core.utils.extensions", "enable_extension"), ("omni.kit.commands", "execute"), ("omni.usd", "get_context"),
    ("omni.replicator.core", "create"), ("omni.replicator.core", "AnnotatorRegistry"),
    ("pxr", "PhysxSchema"), ("pxr", "UsdPhysics"), ("pxr", "UsdShade"), ("pxr", "UsdLux"),
]
METHODS = [  # (module, class, method)
    ("isaacsim.core.prims", "SingleArticulation", m) for m in (
        "initialize", "get_joint_positions", "get_joint_velocities", "set_joint_positions", "set_joint_velocities",
        "get_world_pose", "set_world_pose", "get_linear_velocity", "set_linear_velocity", "get_angular_velocity",
        "set_angular_velocity", "apply_action")
] + [("isaacsim.core.prims", "RigidPrim", m) for m in (
    "initialize", "get_world_poses", "set_world_poses", "get_velocities", "set_velocities", "apply_forces_and_torques_at_pos", "get_net_contact_forces")
] + [("isaacsim.core.api", "World", m) for m in ("step", "reset")]
ATTRS = [("isaacsim.core.prims", "SingleArticulation", "dof_names"), ("isaacsim.core.api", "World", "current_time")]
PXR_ATTRS = [("UsdPhysics", "ArticulationRootAPI"), ("UsdPhysics", "MassAPI"), ("UsdPhysics", "DriveAPI"),
             ("UsdPhysics", "RevoluteJoint"), ("UsdPhysics", "MaterialAPI"), ("UsdPhysics", "CollisionAPI"),
             ("PhysxSchema", "PhysxJointAPI"), ("PhysxSchema", "PhysxMaterialAPI"), ("PhysxSchema", "PhysxSceneAPI")]
# PhysX attribute names this project writes as plain USD attributes (core/field_usd.py); must exist in the schema
PHYSX_MATERIAL_ATTRS = ["physxMaterial:frictionCombineMode", "physxMaterial:restitutionCombineMode",
                        "physxMaterial:compliantContactStiffness", "physxMaterial:compliantContactDamping"]
bad = 0
_lines = []
_print = print


def print(*a, **k):  # noqa: A001  (Kit's app.close() ends the process and drops buffered stdout, so flush and keep a copy)
    _print(*a, **k, flush=True)
    _lines.append(" ".join(str(x) for x in a))


def report(ok, what):
    global bad
    bad += 0 if ok else 1
    print(f"[{'OK' if ok else 'MISSING'}] {what}")


try:
    import isaacsim
    print("isaacsim version:", getattr(isaacsim, "__version__", "unknown (VERIFY)"))
except Exception as e:  # noqa: BLE001
    print("could not read version:", e)

for mod, name in CHECKS:
    try:
        report(hasattr(importlib.import_module(mod), name), f"{mod}.{name}")
    except Exception as e:  # noqa: BLE001
        report(False, f"{mod}.{name} ({e!r})")
for mod, cls, meth in METHODS:
    try:
        report(callable(getattr(getattr(importlib.import_module(mod), cls), meth, None)), f"{mod}.{cls}.{meth}()")
    except Exception as e:  # noqa: BLE001
        report(False, f"{mod}.{cls}.{meth}() ({e!r})")
for mod, cls, attr in ATTRS:
    try:
        report(hasattr(getattr(importlib.import_module(mod), cls), attr), f"{mod}.{cls}.{attr}")
    except Exception as e:  # noqa: BLE001
        report(False, f"{mod}.{cls}.{attr} ({e!r})")
import pxr  # noqa: E402
for mod, name in PXR_ATTRS:
    report(hasattr(getattr(pxr, mod, None), name), f"pxr.{mod}.{name}")
try:
    from pxr import PhysxSchema
    api = PhysxSchema.PhysxMaterialAPI
    names = set(api.GetSchemaAttributeNames(True))
    for a in PHYSX_MATERIAL_ATTRS:
        report(a in names, f"PhysxMaterialAPI attribute {a}")
    jn = set(PhysxSchema.PhysxJointAPI.GetSchemaAttributeNames(True))
    for a in ("physxJoint:armature", "physxJoint:jointFriction", "physxJoint:maxJointVelocity"):
        report(a in jn, f"PhysxJointAPI attribute {a}")
    sn = set(PhysxSchema.PhysxSceneAPI.GetSchemaAttributeNames(True))
    for a in ("physxScene:solverType", "physxScene:enableCCD", "physxScene:enableStabilization",
              "physxScene:bounceThreshold", "physxScene:frictionOffsetThreshold",
              "physxScene:minPositionIterationCount", "physxScene:maxPositionIterationCount",
              "physxScene:minVelocityIterationCount", "physxScene:maxVelocityIterationCount"):
        report(a in sn, f"PhysxSceneAPI attribute {a}")
except Exception as e:  # noqa: BLE001
    report(False, f"PhysxSchema attribute names ({e!r})")
import shutil  # noqa: E402
report(shutil.which("ffmpeg") is not None, "ffmpeg on PATH (else frames are written as PNG)")
print(f"\n{bad} problem(s). Each MISSING line is a `# VERIFY ON INSTANCE` call in scripts/ that needs a different name.")
import os  # noqa: E402
os.makedirs("results", exist_ok=True)
open("results/api_probe.txt", "w").write("\n".join(_lines) + "\n")
app.close()
sys.exit(1 if bad else 0)
