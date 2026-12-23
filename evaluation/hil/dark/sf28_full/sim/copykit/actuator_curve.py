"""Measured P50 quadratic leg actuator torque-speed curve (single source of truth).

Motoring side (tau and omega same sign):
  - Hip & Thigh (gear_mult = 1.0, 0 <= |omega| <= ~24.335 rad/s):
      tau_hip(omega) = max(0.0, min(38.71, 53.34 - 0.9759 * |omega| - 0.04997 * omega^2))
      (plateau 38.71 Nm, corner ~9.94 rad/s, zero-torque ~24.335 rad/s)
  - Knee / Calf (gear_mult = 2.0, 0 <= |omega| <= ~12.168 rad/s):
      tau_knee(omega) = 2.0 * tau_hip(2.0 * omega)
      (plateau 77.42 Nm, corner ~4.97 rad/s, zero-torque ~12.168 rad/s)

Braking side (tau and omega opposite signs):
  - Mirrored P50 envelope (symmetric |tau| <= tau_p50(|omega|) in all four quadrants).

Wheels:
  - Unchanged (keep their existing linear DC motor law).
"""
from __future__ import annotations

import math
import os
import numpy as np

HIP_PLATEAU_NM: float = 38.71
HIP_POLY_A: float = 53.34
HIP_POLY_B: float = 0.9759
HIP_POLY_C: float = 0.04997

HIP_CORNER_RAD_S: float = (
    -HIP_POLY_B
    + math.sqrt(HIP_POLY_B**2 + 4.0 * HIP_POLY_C * (HIP_POLY_A - HIP_PLATEAU_NM))
) / (2.0 * HIP_POLY_C)
HIP_ZERO_TORQUE_RAD_S: float = (
    -HIP_POLY_B
    + math.sqrt(HIP_POLY_B**2 + 4.0 * HIP_POLY_C * HIP_POLY_A)
) / (2.0 * HIP_POLY_C)

KNEE_REDUCTION: float = 2.0
KNEE_PLATEAU_NM: float = HIP_PLATEAU_NM * KNEE_REDUCTION
KNEE_CORNER_RAD_S: float = HIP_CORNER_RAD_S / KNEE_REDUCTION
KNEE_ZERO_TORQUE_RAD_S: float = HIP_ZERO_TORQUE_RAD_S / KNEE_REDUCTION


def hip_motoring_torque_np(omega_abs):
    """Non-negative hip/thigh motoring torque limit (Nm) for |omega| (rad/s)."""
    w = np.abs(np.asarray(omega_abs, dtype=np.float64))
    poly = HIP_POLY_A - HIP_POLY_B * w - HIP_POLY_C * w * w
    return np.maximum(0.0, np.minimum(HIP_PLATEAU_NM, poly))


def leg_torque_limits_np(dq, gear_mult, scale=1.0):
    """Symmetric (tau_min, tau_max) for leg joints using the mirrored P50 curve.

    All four quadrants (motoring and braking): |tau| <= tau_p50(|omega|) * scale.
    """
    dq_arr = np.asarray(dq, dtype=np.float64)
    g = np.asarray(gear_mult, dtype=np.float64)
    s = np.asarray(scale, dtype=np.float64)
    w_m = np.abs(dq_arr) * g
    tau_lim = g * hip_motoring_torque_np(w_m) * s
    return -tau_lim, tau_lim


def leg_torque_limits_torch(dq, gear_mult, scale=1.0):
    """Torch version of symmetric (tau_min, tau_max) for leg joints (mirrored P50)."""
    import torch

    w_m = torch.abs(dq) * gear_mult
    poly = HIP_POLY_A - HIP_POLY_B * w_m - HIP_POLY_C * (w_m * w_m)
    tau_hip = torch.clamp(poly, min=0.0, max=HIP_PLATEAU_NM)
    tau_lim = gear_mult * tau_hip * scale
    return -tau_lim, tau_lim


class MeasuredLegActuatorWrapper:
    """Wraps a runtime ActuatorModel so leg joints use the measured P50 curve
    while wheel joints keep their existing DC-motor torque-speed curve."""

    def __init__(self, inner) -> None:
        self._inner = inner
        self.names = list(inner.names)
        n = len(self.names)
        self.leg_mask = np.zeros(n, dtype=bool)
        self.gear_mult = np.ones(n, dtype=np.float64)
        self.effort = np.asarray(inner.effort, dtype=np.float64).copy()
        self.sat = np.asarray(inner.sat, dtype=np.float64).copy()
        self.v_nl = np.asarray(inner.v_nl, dtype=np.float64).copy()

        for i, jn in enumerate(self.names):
            if "_hip_joint" in jn or "_thigh_joint" in jn:
                self.leg_mask[i] = True
                self.gear_mult[i] = 1.0
                self.effort[i] = HIP_PLATEAU_NM
                self.sat[i] = HIP_PLATEAU_NM
                self.v_nl[i] = HIP_ZERO_TORQUE_RAD_S
            elif "_calf_joint" in jn:
                self.leg_mask[i] = True
                self.gear_mult[i] = KNEE_REDUCTION
                self.effort[i] = KNEE_PLATEAU_NM
                self.sat[i] = KNEE_PLATEAU_NM
                self.v_nl[i] = KNEE_ZERO_TORQUE_RAD_S

        self.active = np.asarray(inner.active, dtype=bool) | self.leg_mask

    @property
    def any_dc(self) -> bool:
        return bool(self.active.any())

    def limits(self, dq):
        dq_arr = np.asarray(dq, dtype=np.float64)
        lo, hi = self._inner.limits(dq_arr)
        lo = np.asarray(lo, dtype=np.float64).copy()
        hi = np.asarray(hi, dtype=np.float64).copy()
        m = self.leg_mask
        if m.any():
            leg_lo, leg_hi = leg_torque_limits_np(dq_arr[m], self.gear_mult[m])
            lo[m] = leg_lo
            hi[m] = leg_hi
        return lo, hi

    def clip(self, tau_desired, dq):
        lo, hi = self.limits(dq)
        return np.clip(np.asarray(tau_desired, dtype=np.float64), lo, hi), lo, hi

    def describe(self) -> str:
        return (
            "[INFO] Actuator model: measured P50 quadratic curve for legs "
            f"(hip/thigh plateau={HIP_PLATEAU_NM:.2f} Nm, v_nl={HIP_ZERO_TORQUE_RAD_S:.2f} rad/s; "
            f"calf plateau={KNEE_PLATEAU_NM:.2f} Nm, v_nl={KNEE_ZERO_TORQUE_RAD_S:.2f} rad/s; "
            "braking=mirrored P50), existing DC-motor law for wheels."
        )

    def __getattr__(self, name):
        return getattr(self._inner, name)


def wrap_runtime_actuator(rt):
    """Apply MeasuredLegActuatorWrapper to a loaded runtime unless LEG_ACTUATOR_MODEL=legacy."""
    if os.environ.get("LEG_ACTUATOR_MODEL", "measured_p50").lower() == "legacy":
        return rt
    if getattr(rt, "actuator", None) is not None and not isinstance(rt.actuator, MeasuredLegActuatorWrapper):
        rt.actuator = MeasuredLegActuatorWrapper(rt.actuator)
    return rt
