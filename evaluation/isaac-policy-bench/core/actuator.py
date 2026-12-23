"""Joint torque law and actuator limits.

Torque law (matches the evaluator that already runs this policy, sim2real-bench/envsuite/sim.py:536-538):
    legs   : tau = kp (q_target - q) - kd dq
    wheels : tau = kd (v_target - dq)
then clipped by the actuator torque-speed envelope.

Leg envelope = the measured P50 line supplied by the robot owner (assets/P50_torque_speed_curve.jpeg):
    hip, thigh : T(w) = min(38.71, 53.34 - 0.9759 w - 0.04997 w^2),  0 <= w <= 24.3 rad/s, T = 0 above that
    calf (knee): torques x2, speeds /2:  T_knee(w) = 2 T(2 w), 0 <= w <= 12.15 rad/s
    braking side (torque opposing speed): the owner said to flip the motoring curve, so |tau| <= T(|w|) in both
    quadrants. The physics-model dashed line in the picture is ignored, as instructed.
Wheels keep the linear DC-motor limit from deploy.yaml (saturation 14 N.m, no-load speed 45 rad/s), asymmetric
exactly like the evaluator's DCMotor (braking side keeps the full effort limit).
The result is also limited by the effort limit in deploy.yaml (40 / 40 / 80 / 14).
"""

from __future__ import annotations

import numpy as np

P50_PLATEAU = 38.71
P50_A, P50_B, P50_C = 53.34, 0.9759, 0.04997
P50_W_ZERO = 24.3


def p50_motoring(w):
    """Torque limit of a hip/thigh actuator at joint speed |w| (rad/s)."""
    w = np.abs(np.asarray(w, dtype=np.float64))
    t = np.minimum(P50_PLATEAU, P50_A - P50_B * w - P50_C * w * w)
    return np.where(w <= P50_W_ZERO, np.maximum(t, 0.0), 0.0)


def p50_knee(w):
    """Calf (knee): torque x2, speed /2."""
    w = np.abs(np.asarray(w, dtype=np.float64))
    return 2.0 * p50_motoring(2.0 * w)


class ActuatorLimits:
    """Per-joint torque limit as a function of joint speed, for the 16 joints in policy order."""

    def __init__(self, joint_kind, effort, saturation, v_nl, law="p50"):
        """law = "p50": legs follow the measured P50 line (mirrored for braking), wheels the DC law.
        law = "deploy": EVERY joint follows the DC-motor law of the policy's deploy.yaml (what the policy authors' benchmark uses):
        drive torque sat (1 - v/v_nl) down to 0 at v_nl, braking torque up to the effort limit at any speed."""
        self.law = law
        self.kind = list(joint_kind)                       # "hip" | "thigh" | "calf" | "wheel"
        self.effort = np.asarray(effort, dtype=np.float64)
        self.sat = np.asarray(saturation, dtype=np.float64)
        self.v_nl = np.asarray(v_nl, dtype=np.float64)
        self.is_hipthigh = np.array([k in ("hip", "thigh") for k in self.kind])
        self.is_calf = np.array([k == "calf" for k in self.kind])
        self.is_wheel = np.array([k == "wheel" for k in self.kind])

    def bounds(self, dq, scale=1.0):
        """(lo, hi) torque bounds for each joint at joint speed dq. ``scale`` multiplies the envelope (battery
        sag, motor strength). Legs: symmetric P50 curve. Wheels: the asymmetric linear DC-motor law used in training
        and by the evaluator (motoring side falls linearly with speed, braking side keeps the full effort limit)."""
        dq = np.asarray(dq, dtype=np.float64)
        leg = np.where(self.is_hipthigh, p50_motoring(dq), np.where(self.is_calf, p50_knee(dq), 0.0))
        v_corner = self.v_nl * (1.0 + self.effort / self.sat)
        v = np.clip(dq, -v_corner, v_corner)
        wh_hi = np.minimum(self.sat * (1.0 - v / self.v_nl), self.effort)
        wh_lo = np.maximum(self.sat * (-1.0 - v / self.v_nl), -self.effort)
        if self.law == "deploy":
            hi, lo = wh_hi, wh_lo                                  # same DC law for legs and wheels
        else:
            hi = np.where(self.is_wheel, wh_hi, np.minimum(leg, self.effort))
            lo = np.where(self.is_wheel, wh_lo, -np.minimum(leg, self.effort))
        return lo * scale, hi * scale

    def limit(self, dq, scale=1.0):
        """Largest torque magnitude available at joint speed dq (motoring side)."""
        return self.bounds(dq, scale)[1]

    def clip(self, tau, dq, scale=1.0):
        lo, hi = self.bounds(dq, scale)
        return np.clip(tau, lo, hi)


def torque_law(q, dq, targets, kp, kd, is_wheel, backlash_rad: float = 0.0):
    """Raw (un-clipped) joint torque for position targets on legs and velocity targets on wheels."""
    q, dq, targets = (np.asarray(x, dtype=np.float64) for x in (q, dq, targets))
    err = targets - q
    if backlash_rad > 0.0:
        err = np.sign(err) * np.maximum(np.abs(err) - backlash_rad, 0.0)
    return np.where(is_wheel, kd * (targets - dq), kp * err - kd * dq)
