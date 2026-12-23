"""The measured DHAV-1W plant: P50 leg curve and the 33-35 rad/s wheel motor.

Until suite v1.2.3 every suite clipped torque with the linear DC law of the policy's deploy.yaml
(40 / 40 / 80 N.m, 19.03 / 9.52 rad/s on the legs; 14 N.m and a 45 rad/s placeholder on the wheels).
The robot's motors were since measured:

legs    joint side, the same magnitude in all four quadrants
            tau_lim = gear * clip(53.34 - 0.9759 * w_m - 0.04997 * w_m^2, 0, 38.71),  w_m = |dq| * gear
        gear = 1 on hip and thigh, 2 on the calf (77.42 N.m plateau). Zero torque at 24.33 rad/s
        (hip, thigh) and 12.17 rad/s (calf).
wheels  linear DC law, 14 N.m stall, no-load speed 34 rad/s (33-35 measured). The no-load speed is
        absolute: bus voltage and the torque constant scale the stall torque, not the speed.

``MeasuredPlant`` has ``DCMotor``'s interface (``clip(tau, dq) -> ndarray`` and the ``effort``,
``sat``, ``v_nl``, ``v_corner`` tables), so ``sim.run_trial`` and ``sim.available_torque`` take
either. The numbers are the ones in ``ops_kit/official_bench_package/official_contract.py``
(``HardwareActuator``) and ``dark/sf28_full/sim/copykit/actuator_curve.py``.
"""

from __future__ import annotations

import math

import numpy as np

from .contract import WHEEL_MASK, Contract, DCMotor

PLANTS = ("p50", "legacy")

P50_A = 53.34
P50_B = 0.9759
P50_C = 0.04997
P50_PLATEAU_NM = 38.71
P50_ZERO_RAD_S = (-P50_B + math.sqrt(P50_B ** 2 + 4.0 * P50_C * P50_A)) / (2.0 * P50_C)   # 24.335

WHEEL_STALL_NM = 14.0
WHEEL_NO_LOAD = 34.0
WHEEL_NO_LOAD_RANGE = (33.0, 35.0)

N_JOINTS = 16
# joint order of the contract: hip, thigh, calf, wheel per leg
LEG_GEAR = np.tile(np.array([1.0, 1.0, 2.0, 1.0]), 4)


def p50_leg_limit(dq) -> np.ndarray:
    """Joint-side torque limit of the P50 curve for all 16 joints (the wheel columns are not used)."""
    w_m = np.abs(np.asarray(dq, dtype=np.float64)) * LEG_GEAR
    return LEG_GEAR * np.clip(P50_A - P50_B * w_m - P50_C * w_m * w_m, 0.0, P50_PLATEAU_NM)


class MeasuredPlant:
    """P50 legs and the measured wheel motor, with ``DCMotor``'s interface."""

    def __init__(self, voltage: float = 1.0, kt: float = 1.0, wheel_vnl: float = WHEEL_NO_LOAD,
                 wheel_stall: float = WHEEL_STALL_NM):
        self.voltage, self.kt = float(voltage), float(kt)
        self.scale = self.voltage * self.kt
        self.wheel_vnl = float(wheel_vnl)
        self.wheel_stall = float(wheel_stall)
        if not (self.scale > 0.0 and self.wheel_vnl > 0.0 and self.wheel_stall > 0.0):
            raise ValueError(f"voltage * kt, wheel no-load and wheel stall must be positive; got "
                             f"{self.scale!r}, {wheel_vnl!r}, {wheel_stall!r}")
        self.sag = 1.0
        wheel = WHEEL_MASK
        plateau = LEG_GEAR * P50_PLATEAU_NM
        # the tables DCMotor exposes, for code that reads them (reports, the recorder)
        self.effort = np.where(wheel, self.wheel_stall, plateau) * self.scale
        self.sat = self.effort.copy()
        self.v_nl = np.where(wheel, self.wheel_vnl, P50_ZERO_RAD_S / LEG_GEAR)
        self.v_corner = np.where(wheel, 2.0 * self.wheel_vnl, self.v_nl)

    @classmethod
    def zeros(cls) -> "MeasuredPlant":
        """The nominal plant: full voltage, nominal torque constant, 34 rad/s wheels."""
        return cls()

    def leg_limit(self, dq) -> np.ndarray:
        """Torque magnitude available on each joint at speed ``dq``; wheel columns hold the stall torque."""
        lim = p50_leg_limit(dq) * self.scale * self.sag
        return np.where(WHEEL_MASK, self.wheel_stall * self.scale * self.sag, lim)

    def limits(self, dq) -> tuple[np.ndarray, np.ndarray]:
        dq = np.asarray(dq, dtype=np.float64)
        lim = p50_leg_limit(dq) * self.scale * self.sag
        lo, hi = -lim, lim.copy()
        w = WHEEL_MASK
        sat = self.wheel_stall * self.scale * self.sag
        v_c = np.clip(dq[w], -2.0 * self.wheel_vnl, 2.0 * self.wheel_vnl)      # v_corner = v_nl (1 + eff / sat)
        hi[w] = np.minimum(sat * (1.0 - v_c / self.wheel_vnl), sat)
        lo[w] = np.maximum(sat * (-1.0 - v_c / self.wheel_vnl), -sat)
        return lo, hi

    def clip(self, tau, dq) -> np.ndarray:
        lo, hi = self.limits(dq)
        return np.clip(np.asarray(tau, dtype=np.float64), lo, hi)

    def describe(self) -> str:
        return (f"plant p50: legs {P50_PLATEAU_NM:g} / {2 * P50_PLATEAU_NM:g} N.m plateau, zero at "
                f"{P50_ZERO_RAD_S:.2f} / {P50_ZERO_RAD_S / 2:.2f} rad/s; wheels {self.wheel_stall:g} N.m stall, "
                f"no-load {self.wheel_vnl:g} rad/s absolute; torque x{self.scale:.3f} (voltage x{self.voltage:g}, "
                f"kt x{self.kt:g})")


def motor_for(contract: Contract, mode: str = "p50", voltage: float = 1.0, kt: float = 1.0,
              wheel_vnl: float | None = None):
    """The torque-speed limiter for ``contract``.

    ``p50`` (default) is the measured robot and ignores the contract's actuator block. ``legacy`` is the
    linear DC law of the deploy contract, with the textbook scaling the old suites used (stall with
    ``voltage * kt``, no-load speed with ``voltage / kt``, current-limit cap with ``kt``).
    """
    if mode not in PLANTS:
        raise ValueError(f"plant must be one of {PLANTS}; got {mode!r}")
    fv, fk = float(voltage), float(kt)
    if mode == "legacy":
        if fv == 1.0 and fk == 1.0:
            return DCMotor(contract.effort_limit, contract.saturation_effort, contract.velocity_limit)
        return DCMotor(np.asarray(contract.effort_limit) * fk, np.asarray(contract.saturation_effort) * fv * fk,
                       np.asarray(contract.velocity_limit) * fv / fk)
    return MeasuredPlant(voltage=fv, kt=fk, wheel_vnl=WHEEL_NO_LOAD if wheel_vnl is None else float(wheel_vnl))


def speed_limit(plant: str, wheel_vnl: float = WHEEL_NO_LOAD) -> np.ndarray:
    """Zero-torque joint speed of the measured plant (the overspeed check and the logged limit)."""
    if plant != "p50":
        raise ValueError("speed_limit is defined for the p50 plant only")
    return np.where(WHEEL_MASK, float(wheel_vnl), P50_ZERO_RAD_S / LEG_GEAR)


__all__ = ["PLANTS", "MeasuredPlant", "motor_for", "p50_leg_limit", "speed_limit", "WHEEL_NO_LOAD",
           "WHEEL_NO_LOAD_RANGE", "WHEEL_STALL_NM", "P50_PLATEAU_NM", "P50_ZERO_RAD_S"]
