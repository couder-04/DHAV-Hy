"""The measured DHAV-1W motors, as an actuator with orgsim's interface.

legs    joint side, the same magnitude in all four quadrants
            tau_lim = gear * clip(53.34 - 0.9759 * w_m - 0.04997 * w_m^2, 0, 38.71),  w_m = |dq| * gear
        gear = 1 on hip and thigh, 2 on the calf (77.42 N.m plateau)
wheels  linear DC law, 14 N.m stall, no-load speed 34 rad/s (33-35 measured). The no-load speed is absolute:
        motor strength and battery sag scale torque, not speed.

The policy's deploy.yaml still carries the old linear law (40 / 80 N.m legs, a 45 rad/s wheel placeholder), and
rt.actuator is built from it. MeasuredActuator replaces those limits; the numbers are the ones of
official_bench_package/official_contract.py HardwareActuator and sim2real-bench/envsuite/plant.py.
"""
from __future__ import annotations

import numpy as np

PLANTS = ("p50", "legacy")
P50_A, P50_B, P50_C, P50_PLATEAU_NM = 53.34, 0.9759, 0.04997, 38.71
WHEEL_STALL_NM = 14.0
WHEEL_NO_LOAD = 34.0
# joint order: hip, thigh, calf, wheel per leg (orgsim / the evaluator)
LEG_GEAR = np.tile(np.array([1.0, 1.0, 2.0, 1.0]), 4)
WHEEL_MASK = np.tile(np.array([False, False, False, True]), 4)


def limits(dq, wheel_vnl: float = WHEEL_NO_LOAD):
    """(lo, hi) joint-side torque limits of the measured motors at joint speed dq (16 joints)."""
    dq = np.asarray(dq, dtype=np.float64)
    w_m = np.abs(dq) * LEG_GEAR
    lim = LEG_GEAR * np.clip(P50_A - P50_B * w_m - P50_C * w_m * w_m, 0.0, P50_PLATEAU_NM)
    lo, hi = -lim, lim.copy()
    v = np.clip(dq[WHEEL_MASK], -2.0 * wheel_vnl, 2.0 * wheel_vnl)
    hi[WHEEL_MASK] = np.minimum(WHEEL_STALL_NM * (1.0 - v / wheel_vnl), WHEEL_STALL_NM)
    lo[WHEEL_MASK] = np.maximum(WHEEL_STALL_NM * (-1.0 - v / wheel_vnl), -WHEEL_STALL_NM)
    return lo, hi


class MeasuredActuator:
    """rt.actuator with the measured limits. Other attributes are the wrapped actuator's."""

    def __init__(self, base, wheel_vnl: float = WHEEL_NO_LOAD):
        if not wheel_vnl > 0.0:
            raise ValueError(f"wheel no-load speed must be positive, got {wheel_vnl!r}")
        self.base = base
        self.wheel_vnl = float(wheel_vnl)

    def __getattr__(self, name):
        return getattr(self.base, name)

    def clip(self, tau, dq):
        lo, hi = limits(dq, self.wheel_vnl)
        return np.clip(np.asarray(tau, dtype=np.float64), lo, hi), lo, hi

    def describe(self) -> str:
        return (f"plant p50: legs {P50_PLATEAU_NM:g} / {2 * P50_PLATEAU_NM:g} N.m plateau; wheels "
                f"{WHEEL_STALL_NM:g} N.m stall, no-load {self.wheel_vnl:g} rad/s absolute")


def actuator_for(rt, plant: str = "p50", wheel_vnl: float = WHEEL_NO_LOAD):
    """The actuator a bench run should clip with: the measured motors (p50) or deploy.yaml's law (legacy)."""
    if plant not in PLANTS:
        raise ValueError(f"plant must be one of {PLANTS}, got {plant!r}")
    if plant == "legacy":
        return rt.actuator
    return MeasuredActuator(rt.actuator, wheel_vnl)
