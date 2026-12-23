"""Actuator torque-speed model for the sim2sim recorders.

LEG JOINTS use the organiser's measured P50 curve, mirrored. It is the law the
evaluation applies ("torque speed curve will be used in the evaluation",
2026-11-29), measured on a dyno for hip and thigh::

    tau(w) = min( 38.71,  53.34 - 0.9759 w - 0.04997 w^2),  0 <= w <= 24.3 rad/s

The knee is derived, not re-fitted -- "for knee just multiply the torques by two
and divide speed by 2" -- so tau_knee(w) = 2 tau_hip(2 w). The braking side is
the motoring curve flipped ("for the braking you can just flip the motoring
curve"), giving one symmetric envelope over all four quadrants::

    |tau| <= tau_p50(|dq|)

WHEEL JOINTS keep mjlab's ``DcMotorActuator`` law, from
``mjlab/actuator/dc_actuator.py::dc_motor_clip``::

    v_corner = v_nl * (1 + effort_limit / sat)
    v_c      = clamp(dq, -v_corner, +v_corner)
    tau_max  = min( sat * ( 1 - v_c / v_nl),  effort_limit)
    tau_min  = max( sat * (-1 - v_c / v_nl), -effort_limit)
    tau      = clamp(tau_desired, tau_min, tau_max)

The DC law is asymmetric: at the no-load speed the motor can still BRAKE at full
torque but can no longer DRIVE at all. It stays on the wheels because the dyno
curve covers the leg actuators only and no wheel motor model was published.
It also remains selectable for the legs via --actuator-model, which is the only
way to reproduce runs recorded before the P50 curve landed.

Everything here is JOINT-side -- the space mjlab clips in. A geared joint such
as the DHAV-1 knee (2:1 after the actuator) reports 2x the motor torque and
half the motor speed.
"""

from __future__ import annotations

import argparse
import math

import numpy as np

# Fallback table, mirroring xterra_loco/mjlab/assets/*/‌*_constants.py, used only
# when the checkpoint's deploy.yaml predates the "actuator" block. Keyed by a
# substring of the joint name. Values are JOINT-side (sat, v_nl).
_FALLBACK_DC = {
    # 40 N.m gear-10 leg actuator (dhav1w_constants.py)
    "_hip_joint": (40.0, 19.0315),
    "_thigh_joint": (40.0, 19.0315),
    "_calf_joint": (80.0, 9.5157),  # 2:1 reduction after the motor
    # PLACEHOLDER until the DHAV-1W actuator report lands: 14 N.m stall is
    # measured, the 45 rad/s no-load speed is pinned to the wheel command clip.
    "_wheel_joint": (14.0, 45.0),
}

# Organiser's P50 fit of the dyno data (2026-11-21), JOINT-side, hip/thigh.
HIP_PLATEAU_NM = 38.71
HIP_POLY_A = 53.34
HIP_POLY_B = 0.9759
HIP_POLY_C = 0.04997
# Speeds where the quadratic meets the plateau and reaches zero torque.
HIP_CORNER_RAD_S = (-HIP_POLY_B + math.sqrt(
    HIP_POLY_B**2 + 4.0 * HIP_POLY_C * (HIP_POLY_A - HIP_PLATEAU_NM))) / (2.0 * HIP_POLY_C)
HIP_ZERO_TORQUE_RAD_S = (-HIP_POLY_B + math.sqrt(
    HIP_POLY_B**2 + 4.0 * HIP_POLY_C * HIP_POLY_A)) / (2.0 * HIP_POLY_C)
# Joint-side gear multiplier: tau_j(w) = g * tau_hip(g * w). Wheels are absent
# on purpose -- the dyno curve is for the leg actuators only.
_P50_GEAR = {"_hip_joint": 1.0, "_thigh_joint": 1.0, "_calf_joint": 2.0}


def p50_torque_limit(dq, gear_mult=1.0):
    """Non-negative P50 torque limit (N.m) at joint speed ``dq``, both signs."""
    w = np.abs(np.nan_to_num(np.asarray(dq, dtype=np.float64))) * gear_mult
    poly = HIP_POLY_A - HIP_POLY_B * w - HIP_POLY_C * w * w
    return gear_mult * np.clip(poly, 0.0, HIP_PLATEAU_NM)


def add_actuator_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--actuator-model", choices=("p50", "measured", "auto", "dcmotor", "ideal"),
        default="p50",
        help="Torque limit law for the LEG joints; wheels always use the DC "
             "curve. 'p50' (default) is the organiser's measured dyno curve "
             "mirrored onto the braking side -- the law the evaluation applies. "
             "'measured' is a deprecated alias of 'p50' (it used to assume the "
             "plateau while braking, which the organiser's 2026-11-29 'flip the "
             "motoring curve' instruction rules out). 'auto' and 'dcmotor' put "
             "the legs back on mjlab's linear DC droop and 'ideal' on the flat "
             "effort cap; both are for reproducing older runs only.")
    parser.add_argument(
        "--actuator-report", action="store_true",
        help="Print the resolved per-joint torque-speed parameters and exit "
             "codes for how each was sourced.")


class ActuatorModel:
    """Per-joint torque clipping, vectorised over the policy joint order."""

    def __init__(self, joint_names, effort_limit, deploy_cfg, args) -> None:
        n = len(joint_names)
        self.names = list(joint_names)
        self.effort = np.asarray(effort_limit, dtype=np.float64).copy()
        self.sat = np.full(n, np.nan)
        self.v_nl = np.full(n, np.nan)
        self.source = ["none"] * n

        block = (deploy_cfg or {}).get("actuator") or {}
        d_kind = block.get("kind") or []
        d_sat = block.get("saturation_effort") or []
        d_vnl = block.get("velocity_limit") or []
        d_gear = block.get("gear_mult") or []

        # Leg joints on the organiser's curve; NaN marks a joint left to the DC law.
        self.p50_gear = np.full(n, np.nan)
        if getattr(args, "actuator_model", "p50") in ("p50", "measured"):
            for i, jn in enumerate(self.names):
                # the checkpoint's own descriptor, when it carries the curve
                if (i < len(d_kind) and d_kind[i] == "mirrored_p50"
                        and i < len(d_gear) and d_gear[i] is not None):
                    self.p50_gear[i] = float(d_gear[i])
                    self.source[i] = "p50/deploy.yaml"
                    continue
                for key, g in _P50_GEAR.items():
                    if key in jn:
                        self.p50_gear[i] = g
                        self.source[i] = "p50"
                        break

        for i, jn in enumerate(self.names):
            if args.actuator_model == "ideal" or np.isfinite(self.p50_gear[i]):
                continue
            # 1. the checkpoint's own descriptor
            if (i < len(d_kind) and d_kind[i] == "dc_motor"
                    and i < len(d_sat) and d_sat[i] is not None
                    and i < len(d_vnl) and d_vnl[i] is not None):
                self.sat[i], self.v_nl[i] = float(d_sat[i]), float(d_vnl[i])
                self.source[i] = "deploy.yaml"
                continue
            # 2. fallback table
            for key, (s, v) in _FALLBACK_DC.items():
                if key in jn:
                    self.sat[i], self.v_nl[i] = s, v
                    self.source[i] = "fallback"
                    break

        self.active = np.isfinite(self.sat) & np.isfinite(self.v_nl)
        # Corner speed where the sloped curve meets the continuous cap.
        with np.errstate(invalid="ignore", divide="ignore"):
            self.v_corner = np.where(
                self.active, self.v_nl * (1.0 + self.effort / self.sat), np.inf)

    @property
    def any_p50(self) -> bool:
        return bool(np.isfinite(self.p50_gear).any())

    @property
    def any_dc(self) -> bool:
        return bool(self.active.any() or self.any_p50)

    def limits(self, dq):
        """(tau_min, tau_max) for the current joint velocities."""
        dq = np.asarray(dq, dtype=np.float64)
        hi = self.effort.copy()
        lo = -self.effort.copy()
        if self.active.any():
            a = self.active
            v_c = np.clip(dq[a], -self.v_corner[a], self.v_corner[a])
            top = self.sat[a] * (1.0 - v_c / self.v_nl[a])
            bot = self.sat[a] * (-1.0 - v_c / self.v_nl[a])
            hi[a] = np.minimum(top, self.effort[a])
            lo[a] = np.maximum(bot, -self.effort[a])
        if self.any_p50:
            p = np.isfinite(self.p50_gear)
            # One symmetric envelope: the motoring curve flipped for braking.
            lim = np.minimum(p50_torque_limit(dq[p], self.p50_gear[p]), self.effort[p])
            hi[p], lo[p] = lim, -lim
        return lo, hi

    def clip(self, tau_desired, dq):
        """Apply the torque-speed limit. Returns (tau_applied, tau_min, tau_max)."""
        lo, hi = self.limits(dq)
        return np.clip(np.asarray(tau_desired, dtype=np.float64), lo, hi), lo, hi

    def describe(self) -> str:
        if not self.any_dc:
            return ("[INFO] Actuator model: ideal PD (flat effort cap), "
                    "no torque-speed droop.")
        srcs = sorted({s for s in self.source if s != "none"})
        law = ("organiser mirrored P50 curve (legs) + DC curve (wheels)"
               if self.any_p50 else "DC motor torque-speed curve")
        lines = [f"[INFO] Actuator model: {law} "
                 f"({'+'.join(srcs)}); per-joint JOINT-side parameters:"]

        def _k(x, nd):  # NaN never equals itself, so it cannot be a dict key
            return round(float(x), nd) if np.isfinite(x) else None

        # Collapse identical rows, naming every joint they cover.
        groups: dict[tuple, list[str]] = {}
        for i, jn in enumerate(self.names):
            key = (_k(self.effort[i], 3), _k(self.sat[i], 3), _k(self.v_nl[i], 4),
                   self.source[i], _k(self.p50_gear[i], 3))
            groups.setdefault(key, []).append(jn)
        for (eff, sat, v_nl, src, gear), members in groups.items():
            # Strip the leg prefix: FL/FR/RL/RR_hip_joint -> hip
            kinds = sorted({m.split("_", 1)[1].replace("_joint", "") for m in members})
            label = "/".join(kinds) + f" x{len(members)}"
            if gear is not None:
                lines.append(
                    f"         {label:<20s} tau_lim={eff:5.1f} N.m  "
                    f"plateau={gear * HIP_PLATEAU_NM:5.1f}  "
                    f"corner={HIP_CORNER_RAD_S / gear:5.2f} rad/s  "
                    f"tau=0 at {HIP_ZERO_TORQUE_RAD_S / gear:6.2f}  [p50 x{gear:g}]")
            elif sat is not None:
                v_corner = v_nl * (1.0 + eff / sat)
                lines.append(
                    f"         {label:<20s} tau_lim={eff:5.1f} N.m  sat={sat:5.1f}  "
                    f"v_nl={v_nl:6.2f} rad/s  v_corner={v_corner:6.2f}  [{src}]")
            else:
                lines.append(
                    f"         {label:<20s} tau_lim={eff:5.1f} N.m  (flat cap, no curve)")
        if "fallback" in srcs:
            lines.append("         NOTE: this checkpoint's deploy.yaml predates the "
                         "'actuator' block; parameters came from the built-in table. "
                         "Re-export to embed them.")
        return "\n".join(lines)
