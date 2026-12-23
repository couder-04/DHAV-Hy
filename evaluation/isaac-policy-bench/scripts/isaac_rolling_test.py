#!/usr/bin/env python3
"""ISAAC SIM ONLY. Free-rolling wheel: does the explicit drag torque slow a PhysX wheel like MuJoCo's contact rolling
friction does for the same metre value?

    /isaac-sim/python.sh scripts/isaac_rolling_test.py            # on the Vast instance, after build_field.py

Builds one cylinder wheel (r 0.086 m, mass 5.73 kg, friction 0.6, NO PhysX rolling parameter), gives it v0 = 3 m/s pure
rolling, applies core.ground.rolling_resistance_torque about the axle every physics step, and compares the measured
deceleration with configs/rolling_reference.json (analytic == MuJoCo condim 6 == explicit condim 3, produced on the
laptop by scripts/rolling_reference.py). PASS when within 5 %.

Everything that touches Isaac Sim is marked VERIFY ON INSTANCE: it has never been run.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from isaacsim import SimulationApp  # VERIFY ON INSTANCE: import path for Isaac Sim 5.1.0

app = SimulationApp({"headless": True})

import numpy as np  # noqa: E402
from core import ground  # noqa: E402

TOL = 0.05


def main() -> int:
    from isaacsim.core.api import World  # VERIFY ON INSTANCE
    from isaacsim.core.api.objects import DynamicCylinder, GroundPlane  # VERIFY ON INSTANCE
    from isaacsim.core.prims import RigidPrim  # VERIFY ON INSTANCE
    from pxr import PhysxSchema, UsdPhysics, UsdShade  # VERIFY ON INSTANCE

    ref = json.loads((ROOT / "configs/rolling_reference.json").read_text())
    mass, load, v0, r = ref["mass_kg"], ref["load_n"], ref["v0"], ground.WHEEL_RADIUS_M
    world = World(physics_dt=0.0005, rendering_dt=0.0005, stage_units_in_meters=1.0)
    GroundPlane(prim_path="/World/ground", z_position=0.0)
    # one wheel for all runs; cylinder default axis is z, rotate 90 degrees about x so the axle is world y
    DynamicCylinder(prim_path="/World/wheel", name="wheel", radius=r, height=2 * 0.027,
                    position=np.array([0.0, 0.0, r]), orientation=np.array([0.70711, 0.70711, 0.0, 0.0]),
                    mass=mass)                                                   # VERIFY ON INSTANCE: kwargs, axis
    world.reset()
    prim = RigidPrim("/World/wheel")                                             # VERIFY ON INSTANCE
    prim.initialize()                                                            # VERIFY ON INSTANCE
    results = []
    for row in ref["rows"]:
        rr = row["rr_m"]
        world.reset()
        prim.set_world_poses(positions=np.array([[0.0, 0.0, r]]),
                             orientations=np.array([[0.70711, 0.70711, 0.0, 0.0]]))      # VERIFY ON INSTANCE
        # linear +x velocity and the matching spin about world y (pure rolling); units VERIFY ON INSTANCE
        prim.set_velocities(np.array([[v0, 0, 0, 0, v0 / r, 0]]))
        t_meas0, v0m = 0.2, None
        while world.current_time < 1.0:
            vel = prim.get_velocities()[0]
            w_axle = float(vel[4])
            tau = ground.rolling_resistance_torque(rr, load, w_axle)
            prim.apply_forces_and_torques_at_pos(forces=np.zeros((1, 3)), torques=np.array([[0.0, tau, 0.0]]),
                                                 is_global=True)                 # VERIFY ON INSTANCE: signature
            world.step(render=False)
            if v0m is None and world.current_time >= t_meas0:
                v0m = float(prim.get_velocities()[0][0])
        v1 = float(prim.get_velocities()[0][0])
        decel = (v1 - v0m) / (world.current_time - t_meas0)
        ok = abs(decel - row["analytic"]) <= TOL * max(abs(row["analytic"]), 1e-2)
        results.append({"rr_m": rr, "coeff": ground.rr_to_coeff(rr), "isaac": decel, "reference": row["analytic"], "pass": ok})
        print(f"rr={rr:.5f} m (coeff {ground.rr_to_coeff(rr):.4f})  isaac {decel:+.4f}  reference {row['analytic']:+.4f}  "
              f"{'PASS' if ok else 'FAIL'}")
    out = ROOT / "results" / "isaac_rolling_test.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(results, indent=2))
    return 0 if all(x["pass"] for x in results) else 1


if __name__ == "__main__":
    code = main()
    app.close()
    sys.exit(code)
