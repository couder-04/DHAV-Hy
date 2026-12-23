#!/usr/bin/env python3
"""Free-rolling wheel reference for the rolling-resistance unit check.

    python scripts/rolling_reference.py            # prints the table, writes configs/rolling_reference.json

The JSON is what scripts/isaac_rolling_test.py compares PhysX against on the instance.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from core import ground, wheel_test  # noqa: E402

VALUES_M = [0.0, 0.00172, 0.0043, 0.0086, 0.01, 0.0172]


def main():
    mass = 5.73
    I = wheel_test.axle_inertia(mass)
    rows = []
    print(f"wheel mass {mass} kg, axle inertia {I:.5f} kg m^2, load {mass * wheel_test.G:.2f} N, v0 3 m/s")
    print(f"{'rr [m]':>9} {'coeff':>8} {'analytic':>10} {'mujoco c6':>10} {'explicit c3':>12}   (decel, m/s^2)")
    for rr in VALUES_M:
        an = wheel_test.analytic_decel(rr, mass * wheel_test.G, mass, I)
        mj = wheel_test.run("mujoco", rr)["decel"]
        ex = wheel_test.run("explicit", rr)["decel"]
        rows.append({"rr_m": rr, "coeff": ground.rr_to_coeff(rr), "analytic": an, "mujoco_condim6": mj, "explicit_condim3": ex})
        print(f"{rr:9.5f} {ground.rr_to_coeff(rr):8.4f} {an:10.4f} {mj:10.4f} {ex:12.4f}")
    out = ROOT / "configs" / "rolling_reference.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps({"mass_kg": mass, "axle_inertia": I, "load_n": mass * wheel_test.G, "v0": 3.0, "rows": rows}, indent=2))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
