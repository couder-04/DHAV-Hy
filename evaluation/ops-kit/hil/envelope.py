"""Selectable braking side of the leg torque-speed envelope.

The drive side is already the organisers' measured P50 curve: the bench loads its runtime through
dark/sf28_full/sim/copykit/orgsim.load_policy, which wraps it in MeasuredLegActuatorWrapper by default
(38.71 Nm plateau to 9.94 rad/s for hip/thigh, 77.42 to 4.97 for the knee, zero at 24.33 / 12.17).

The braking side was never measured, and the three assumptions in this repo disagree by a factor of 2.3 at speed:

  mirror    the copykit mirrors the drive curve, so braking droops with speed  (16.8 Nm at 19 rad/s)
  plateau   curves.yaml org_p50 holds braking flat at the plateau              (38.7 Nm at 19 rad/s)
  brk60     curves.yaml org_p50_brk60 holds it flat at 60 % of the plateau     (23.2 Nm at 19 rad/s)

`mirror` is the most pessimistic and stays the default, so no existing run moves. The other two exist so a sweep
can say what the assumption is costing, which matters for a dash that has to stop.

Only leg joints are touched; wheels keep their own DC law. The plateau is read back from the wrapped envelope at
zero speed rather than hard-coded, so this works whichever drive curve is underneath.
"""
from __future__ import annotations

import numpy as np

BRAKE_FRAC = {"plateau": 1.0, "brk60": 0.6}
RAMP_RAD_S = 0.5            # curves.yaml ramps from the plateau to the braking value over this much joint speed
GEAR = {"hip": 1.0, "thigh": 1.0, "calf": 2.0}
# drive: measured P50 is what orgsim wraps by default; official is the linear DC law from dhav1w_constants /
# deploy.yaml (Aerofreak: final eval uses those endpoints). derated = official * (0.60 torque, 0.85 speed).
DRIVE_MODELS = ("p50", "official", "derated")
# wheel: stall 14 Nm and a 33-35 rad/s no-load speed are the measured motor (official_bench_package
# official_contract.WHEEL_WMAX_DEFAULT). `official` uses it, `derated` scales it, `legacy` keeps whatever the
# actuator took from deploy.yaml (the 45 rad/s placeholder) and is never the default.
WHEEL_MODELS = ("official", "derated", "legacy")
WHEEL_STALL = 14.0                  # N.m, measured
WHEEL_NO_LOAD = 34.0                # rad/s, absolute; not scaled by voltage or kt
WHEEL_NO_LOAD_RANGE = (33.0, 35.0)  # rad/s, the measured spread
WHEEL_NO_LOAD_LEGACY = 45.0         # rad/s, the deploy.yaml / dhav1w_constants placeholder
OFFICIAL = {
    "hip": (40.0, 19.0315), "thigh": (40.0, 19.0315), "calf": (80.0, 9.5157), "wheel": (14.0, 45.0),
}
DERATE_LEG = (0.60, 0.85)       # torque, speed
DERATE_WHEEL = (0.60, 0.85)


class BrakeModel:
    """Wraps a runtime actuator, replacing the leg braking limit with a flat (optionally derated) plateau."""

    def __init__(self, inner, model: str):
        if model not in BRAKE_FRAC:
            raise ValueError(f"brake model must be one of {('mirror', *BRAKE_FRAC)}; got {model!r}")
        self._inner = inner
        self.model = model
        self.frac = float(BRAKE_FRAC[model])
        names = list(getattr(inner, "names", []))
        n = len(names)
        self.leg_mask = np.zeros(n, dtype=bool)
        self.ramp = np.full(n, RAMP_RAD_S, dtype=np.float64)
        for i, jn in enumerate(names):
            for key, gear in GEAR.items():
                if f"_{key}_joint" in jn:
                    self.leg_mask[i] = True
                    self.ramp[i] = RAMP_RAD_S / gear      # the knee turns at half speed, so its ramp is half as wide
        # the plateau is the envelope's own limit at a standstill
        self.plateau = np.asarray(inner.limits(np.zeros(n))[1], dtype=np.float64).copy()

    def _brake_limit(self, dq):
        """Braking magnitude per joint: the plateau at a standstill, easing to frac * plateau past the ramp."""
        w = np.abs(np.asarray(dq, dtype=np.float64))
        t = np.clip(w / np.maximum(self.ramp, 1e-9), 0.0, 1.0)
        return self.plateau * (1.0 - t * (1.0 - self.frac))

    def limits(self, dq):
        dq = np.asarray(dq, dtype=np.float64)
        lo, hi = self._inner.limits(dq)
        lo = np.asarray(lo, dtype=np.float64).copy()
        hi = np.asarray(hi, dtype=np.float64).copy()
        if not self.leg_mask.any():
            return lo, hi
        b = self._brake_limit(dq)
        # braking opposes the motion: it is the negative side when moving forward, the positive side when reversing.
        # The model replaces the mirrored limit rather than combining with it, because curves.yaml states braking
        # as a cap: brk60 derates even where the mirrored drive curve would still allow more.
        fwd = self.leg_mask & (dq >= 0.0)
        rev = self.leg_mask & (dq < 0.0)
        lo[fwd] = -b[fwd]
        hi[rev] = b[rev]
        return lo, hi

    def clip(self, tau_desired, dq):
        lo, hi = self.limits(dq)
        return np.clip(np.asarray(tau_desired, dtype=np.float64), lo, hi), lo, hi

    def describe(self) -> str:
        legs = int(self.leg_mask.sum())
        return (f"[INFO] Leg braking envelope: {self.model} "
                f"({self.frac * 100:.0f} % of the drive plateau, flat past {RAMP_RAD_S:g} rad/s, {legs} leg joints); "
                "drive side and wheels unchanged.")

    def __getattr__(self, name):
        return getattr(self._inner, name)


class WheelMirrorBrake:
    """Flip the wheel drive envelope onto the brake side (organisers posted only the drive curve).

    Legs keep whatever the inner stack already does (P50 mirror or DC). Wheels get braking magnitude equal to
    the drive magnitude at the current speed.
    """

    def __init__(self, inner):
        self._inner = inner
        self.names = list(getattr(inner, "names", []))
        self.wheel_mask = np.array(["_wheel_joint" in n for n in self.names], dtype=bool)

    def limits(self, dq):
        dq = np.asarray(dq, dtype=np.float64)
        lo, hi = self._inner.limits(dq)
        lo = np.asarray(lo, dtype=np.float64).copy()
        hi = np.asarray(hi, dtype=np.float64).copy()
        if not self.wheel_mask.any():
            return lo, hi
        mag = np.maximum(np.abs(lo), np.abs(hi))
        fwd = self.wheel_mask & (dq >= 0.0)
        rev = self.wheel_mask & (dq < 0.0)
        lo[fwd] = -mag[fwd]
        hi[rev] = mag[rev]
        return lo, hi

    def clip(self, tau_desired, dq):
        lo, hi = self.limits(dq)
        return np.clip(np.asarray(tau_desired, dtype=np.float64), lo, hi), lo, hi

    def describe(self) -> str:
        return (f"[INFO] Wheel braking: flipped drive envelope on {int(self.wheel_mask.sum())} wheels "
                "(organiser wheel curve not published; legs unchanged by this wrapper).")

    def __getattr__(self, name):
        return getattr(self._inner, name)


def wrap_brake_model(inner, model: str = "mirror"):
    """`mirror` flips the wheel drive curve onto braking and leaves leg P50/DC as-is; other models wrap legs."""
    if model == "mirror":
        return WheelMirrorBrake(inner)
    return BrakeModel(inner, model)


def _peel_hil(act):
    """Peel HIL-owned wrappers (brake / drive / wheel / thermal) down to the orgsim actuator."""
    while True:
        name = type(act).__name__
        if name in ("BrakeModel", "WheelMirrorBrake", "DriveScale", "OfficialDrive", "WheelScale",
                    "WheelNoLoad", "SupplyScale", "ThermalDerate") and hasattr(act, "_inner"):
            act = act._inner
            continue
        break
    return act


def _unwrap_to_base(act):
    """Peel HIL wrappers so we can re-stack drive → wheel → brake → thermal in a known order."""
    act = _peel_hil(act)
    # MeasuredLegActuatorWrapper lives in copykit; peel by duck-typing its attribute
    if type(act).__name__ == "MeasuredLegActuatorWrapper" and hasattr(act, "_inner"):
        return act, act._inner          # (p50_wrapper, dc_base)
    return None, act


class OfficialDrive:
    """Replace the leg (and optionally wheel) envelope with the organisers' linear DC law.

    Aerofreak 2026-11-18: final evaluation uses dhav1w_constants endpoints by default, not whatever the team's
    deploy.yaml wrote. The DC law is asymmetric (full brake at no-load, zero drive), matching scripts/_actuator.py.
    """

    def __init__(self, inner, derate_legs: bool = False, derate_wheels: bool = False):
        self._inner = inner
        self.names = list(getattr(inner, "names", []))
        n = len(self.names)
        self.sat = np.zeros(n, dtype=np.float64)
        self.v_nl = np.ones(n, dtype=np.float64)
        self.effort = np.zeros(n, dtype=np.float64)
        self.leg_mask = np.zeros(n, dtype=bool)
        self.wheel_mask = np.zeros(n, dtype=bool)
        for i, jn in enumerate(self.names):
            for key, (stall, vnl) in OFFICIAL.items():
                if f"_{key}_joint" in jn:
                    t_scale, s_scale = (1.0, 1.0)
                    if key == "wheel":
                        self.wheel_mask[i] = True
                        if derate_wheels:
                            t_scale, s_scale = DERATE_WHEEL
                    else:
                        self.leg_mask[i] = True
                        if derate_legs:
                            t_scale, s_scale = DERATE_LEG
                    self.sat[i] = stall * t_scale
                    self.effort[i] = stall * t_scale
                    self.v_nl[i] = vnl * s_scale
                    break
        self.derate_legs = derate_legs
        self.derate_wheels = derate_wheels

    def limits(self, dq):
        # scripts/_actuator.py / mjlab DcMotorActuator: the parallelogram
        dq = np.asarray(dq, dtype=np.float64)
        v_corner = self.v_nl * (1.0 + self.effort / np.maximum(self.sat, 1e-9))
        v_c = np.clip(dq, -v_corner, v_corner)
        hi = np.minimum(self.sat * (1.0 - v_c / np.maximum(self.v_nl, 1e-9)), self.effort)
        lo = np.maximum(self.sat * (-1.0 - v_c / np.maximum(self.v_nl, 1e-9)), -self.effort)
        return lo, hi

    def clip(self, tau_desired, dq):
        lo, hi = self.limits(dq)
        return np.clip(np.asarray(tau_desired, dtype=np.float64), lo, hi), lo, hi

    def describe(self) -> str:
        tag = "derated official DC" if (self.derate_legs or self.derate_wheels) else "official DC (dhav1w_constants)"
        return (f"[INFO] Drive envelope: {tag}; legs "
                f"{'60%/85%' if self.derate_legs else '40/80 Nm'}, wheels "
                f"{'derated' if self.derate_wheels else '14 Nm / 45 rad/s placeholder'}.")

    def __getattr__(self, name):
        return getattr(self._inner, name)


class DriveScale:
    """Scale an existing envelope's limits (used to derate the measured P50 legs without switching laws)."""

    def __init__(self, inner, torque_scale: float, speed_ignore: float = 1.0, legs_only: bool = True):
        self._inner = inner
        self.torque_scale = float(torque_scale)
        self.names = list(getattr(inner, "names", []))
        self.leg_mask = np.array([any(f"_{k}_joint" in n for k in ("hip", "thigh", "calf"))
                                  for n in self.names], dtype=bool) if legs_only else \
            np.ones(len(self.names), dtype=bool)

    def limits(self, dq):
        lo, hi = self._inner.limits(dq)
        lo = np.asarray(lo, dtype=np.float64).copy()
        hi = np.asarray(hi, dtype=np.float64).copy()
        lo[self.leg_mask] *= self.torque_scale
        hi[self.leg_mask] *= self.torque_scale
        return lo, hi

    def clip(self, tau_desired, dq):
        lo, hi = self.limits(dq)
        return np.clip(np.asarray(tau_desired, dtype=np.float64), lo, hi), lo, hi

    def describe(self) -> str:
        return f"[INFO] Drive scale x{self.torque_scale:g} on legs (thermal/battery derate assumption)."

    def __getattr__(self, name):
        return getattr(self._inner, name)


class WheelScale:
    """Scale the 45 rad/s PLACEHOLDER wheel law. Kept for old sessions only: `apply_wheel` no longer builds it
    (derated now scales the measured 34 rad/s motor through WheelNoLoad)."""

    def __init__(self, inner, torque_scale: float, speed_scale: float):
        self._inner = inner
        self.torque_scale = float(torque_scale)
        self.speed_scale = float(speed_scale)
        self.names = list(getattr(inner, "names", []))
        self.wheel_mask = np.array(["_wheel_joint" in n for n in self.names], dtype=bool)
        # rebuild wheel sat/v_nl from official endpoints so derating a P50-wrapped actuator still hits the wheels
        n = len(self.names)
        self.sat = np.full(n, np.nan)
        self.v_nl = np.full(n, np.nan)
        for i, jn in enumerate(self.names):
            if "_wheel_joint" in jn:
                self.sat[i] = OFFICIAL["wheel"][0] * self.torque_scale
                self.v_nl[i] = OFFICIAL["wheel"][1] * self.speed_scale

    def limits(self, dq):
        dq = np.asarray(dq, dtype=np.float64)
        lo, hi = self._inner.limits(dq)
        lo = np.asarray(lo, dtype=np.float64).copy()
        hi = np.asarray(hi, dtype=np.float64).copy()
        m = self.wheel_mask
        if not m.any():
            return lo, hi
        sat, v_nl = self.sat, self.v_nl
        v_corner = v_nl * (1.0 + sat / np.maximum(sat, 1e-9))
        v_c = np.clip(dq, -v_corner, v_corner)
        hi_w = np.minimum(sat * (1.0 - v_c / np.maximum(v_nl, 1e-9)), sat)
        lo_w = np.maximum(sat * (-1.0 - v_c / np.maximum(v_nl, 1e-9)), -sat)
        hi[m] = hi_w[m]
        lo[m] = lo_w[m]
        return lo, hi

    def clip(self, tau_desired, dq):
        lo, hi = self.limits(dq)
        return np.clip(np.asarray(tau_desired, dtype=np.float64), lo, hi), lo, hi

    def describe(self) -> str:
        return (f"[INFO] Wheel envelope derated x{self.torque_scale:g} torque / x{self.speed_scale:g} speed "
                f"(free-spin ~{45.0 * self.speed_scale * 40/45:.0f} rad/s); organiser curve not available.")

    def __getattr__(self, name):
        return getattr(self._inner, name)


def apply(rt, model: str = "mirror") -> dict:
    """Swap the runtime's braking envelope in place. Returns a summary for the run report."""
    act = getattr(rt, "actuator", None)
    if act is None:
        return {"brake_model": model}
    # peel our brake wrappers so re-applying is idempotent; leave drive wrappers alone
    while isinstance(act, (BrakeModel, WheelMirrorBrake)):
        act = act._inner
    rt.actuator = wrap_brake_model(act, model)
    if model == "mirror":
        return {"brake_model": "mirror", "wheels": "flipped_drive_curve",
                "wheel_joints": int(rt.actuator.wheel_mask.sum())}
    return {"brake_model": model, "brake_frac": rt.actuator.frac,
            "leg_joints": int(rt.actuator.leg_mask.sum())}


def apply_drive(rt, model: str = "p50") -> dict:
    """Select the leg drive law. `p50` keeps orgsim's measured wrapper; `official`/`derated` replace it."""
    if model not in DRIVE_MODELS:
        raise ValueError(f"drive model must be one of {DRIVE_MODELS}; got {model!r}")
    act = getattr(rt, "actuator", None)
    if act is None:
        return {"drive_model": model}
    p50, base = _unwrap_to_base(act)
    if model == "p50":
        # restore measured wrapper if it was peeled
        if p50 is not None:
            rt.actuator = p50
        elif type(base).__name__ != "MeasuredLegActuatorWrapper":
            try:
                from copykit.actuator_curve import MeasuredLegActuatorWrapper
                rt.actuator = MeasuredLegActuatorWrapper(base)
            except Exception:
                rt.actuator = base
        else:
            rt.actuator = base
        return {"drive_model": "p50"}
    derate = model == "derated"
    rt.actuator = OfficialDrive(base, derate_legs=derate, derate_wheels=False)
    return {"drive_model": model, "derate_legs": derate}


class WheelNoLoad:
    """The measured wheel motor: stall `stall` N.m and an ABSOLUTE no-load speed `v_nl` rad/s.

    Replaces the wheel columns of the wrapped envelope with the DC parallelogram of
    official_bench_package.official_contract.HardwareActuator.clip, so the drive world and the official bench
    clip a wheel the same way. Nothing here is read from deploy.yaml: its 45 rad/s is a placeholder pinned to
    the command clip, not a motor constant. Leg joints pass through untouched.
    """

    def __init__(self, inner, v_nl: float = WHEEL_NO_LOAD, stall: float = WHEEL_STALL, effort: float | None = None):
        self._inner = inner
        self.names = list(getattr(inner, "names", []))
        n = len(self.names)
        self.wheel_mask = np.array(["_wheel_joint" in jn for jn in self.names], dtype=bool)
        self.wheel_v_nl = float(v_nl)
        self.wheel_stall = float(stall)
        self.wheel_effort = float(stall if effort is None else effort)
        if self.wheel_v_nl <= 0.0 or self.wheel_stall <= 0.0:
            raise ValueError(f"wheel no-load and stall must be positive; got {v_nl!r}, {stall!r}")

        def arr(attr):
            src = getattr(inner, attr, None)
            out = np.full(n, np.nan)
            if src is not None and np.size(src) == n:
                out = np.asarray(src, dtype=np.float64).copy()
            return out

        # per-joint tables other code reads (describe, reports): legs as the wrapped envelope has them
        self.sat, self.effort, self.v_nl = arr("sat"), arr("effort"), arr("v_nl")
        self.sat[self.wheel_mask] = self.wheel_stall
        self.effort[self.wheel_mask] = self.wheel_effort
        self.v_nl[self.wheel_mask] = self.wheel_v_nl

    def limits(self, dq):
        dq = np.asarray(dq, dtype=np.float64)
        lo, hi = self._inner.limits(dq)
        lo = np.asarray(lo, dtype=np.float64).copy()
        hi = np.asarray(hi, dtype=np.float64).copy()
        m = self.wheel_mask
        if not m.any():
            return lo, hi
        sat, eff, v_nl = self.wheel_stall, self.wheel_effort, self.wheel_v_nl
        v_corner = v_nl * (1.0 + eff / sat)
        v_c = np.clip(dq[m], -v_corner, v_corner)
        hi[m] = np.minimum(sat * (1.0 - v_c / v_nl), eff)
        lo[m] = np.maximum(sat * (-1.0 - v_c / v_nl), -eff)
        return lo, hi

    def clip(self, tau_desired, dq):
        lo, hi = self.limits(dq)
        return np.clip(np.asarray(tau_desired, dtype=np.float64), lo, hi), lo, hi

    def describe(self) -> str:
        return (f"[INFO] Wheel envelope: measured motor, stall {self.wheel_stall:g} N.m, no-load "
                f"{self.wheel_v_nl:g} rad/s absolute ({int(self.wheel_mask.sum())} wheels); "
                f"deploy.yaml's {WHEEL_NO_LOAD_LEGACY:g} rad/s placeholder is not used.")

    def __getattr__(self, name):
        return getattr(self._inner, name)


def _peel_wheel(act):
    """Drop every HIL wrapper stacked above the drive law (wheel, supply, brake, thermal): `apply_wheel` is the
    second step of the stack, so anything above it is rebuilt by the steps that follow."""
    while type(act).__name__ in ("WheelScale", "WheelNoLoad", "SupplyScale", "BrakeModel", "WheelMirrorBrake",
                                 "ThermalDerate") and hasattr(act, "_inner"):
        act = act._inner
    return act


def _actuator_wheel_vnl(act) -> float:
    """The wheel no-load speed the runtime actuator itself carries (deploy.yaml), for the legacy report line."""
    names = list(getattr(act, "names", []) or [])
    v = getattr(act, "v_nl", None)
    if v is not None and len(names) == np.size(v):
        w = [float(v[i]) for i, jn in enumerate(names) if "_wheel_joint" in jn and np.isfinite(v[i])]
        if w:
            return float(w[0])
    return WHEEL_NO_LOAD_LEGACY


def apply_wheel(rt, model: str = "official", v_nl: float | None = None) -> dict:
    """Select the wheel envelope. Returns `wheel_model` and the no-load speed actually in force (`wheel_vnl`).

    official   the measured motor: stall 14 N.m, no-load `v_nl` (default 34.0, must be inside 33-35 rad/s)
    derated    curves.yaml derated_all on top of it: 0.60 x stall, 0.85 x that no-load (28.9 rad/s at 34)
    legacy     the actuator's own wheel law (deploy.yaml: 14 N.m, 45 rad/s placeholder). Opt-in only.
    """
    if model not in WHEEL_MODELS:
        raise ValueError(f"wheel model must be one of {WHEEL_MODELS}; got {model!r}")
    w = WHEEL_NO_LOAD if v_nl in (None, 0, 0.0) else float(v_nl)
    if model != "legacy" and not (WHEEL_NO_LOAD_RANGE[0] <= w <= WHEEL_NO_LOAD_RANGE[1]):
        raise ValueError(f"wheel no-load {w:g} rad/s is outside the measured {WHEEL_NO_LOAD_RANGE[0]:g}-"
                         f"{WHEEL_NO_LOAD_RANGE[1]:g} rad/s; use --wheel-model legacy for the "
                         f"{WHEEL_NO_LOAD_LEGACY:g} rad/s placeholder")
    act = getattr(rt, "actuator", None)
    if model == "legacy":
        if act is not None:
            rt.actuator = act = _peel_wheel(act)
        return {"wheel_model": "legacy", "wheel_vnl": _actuator_wheel_vnl(act) if act is not None
                else WHEEL_NO_LOAD_LEGACY, "wheel_stall": WHEEL_STALL,
                "note": "deploy.yaml wheel law (45 rad/s placeholder): not the measured plant"}
    t_scale, s_scale = DERATE_WHEEL if model == "derated" else (1.0, 1.0)
    out = {"wheel_model": model, "wheel_vnl": w * s_scale, "wheel_stall": WHEEL_STALL * t_scale}
    if model == "derated":
        out.update(torque_scale=t_scale, speed_scale=s_scale)
    if act is not None:
        rt.actuator = WheelNoLoad(_peel_wheel(act), v_nl=w * s_scale, stall=WHEEL_STALL * t_scale)
    return out


class SupplyScale:
    """Bus voltage and common motor strength on the torque envelope.

    Stall and plateau torque of every motor scale with `voltage * strength`; the wheel no-load speed does not
    (official_bench_package.official_contract.HardwareActuator: it is an absolute 33-35 rad/s). The leg speed
    axis is left alone as well: the measured P50 curve has no voltage term, and the official bench scales only
    its torque.
    """

    def __init__(self, inner, voltage: float = 1.0, strength: float = 1.0):
        self._inner = inner
        self.voltage = float(voltage)
        self.strength = float(strength)
        self.scale = self.voltage * self.strength
        if not (0.0 < self.scale <= 1.5):
            raise ValueError(f"supply scale must be in (0, 1.5]; got {self.scale!r}")
        self.names = list(getattr(inner, "names", []))

    def limits(self, dq):
        lo, hi = self._inner.limits(dq)
        return np.asarray(lo, dtype=np.float64) * self.scale, np.asarray(hi, dtype=np.float64) * self.scale

    def clip(self, tau_desired, dq):
        lo, hi = self.limits(dq)
        return np.clip(np.asarray(tau_desired, dtype=np.float64), lo, hi), lo, hi

    def describe(self) -> str:
        return (f"[INFO] Supply: torque envelope x{self.scale:.3f} (bus voltage x{self.voltage:g}, common motor "
                f"strength x{self.strength:g}); wheel no-load speed unchanged.")

    def __getattr__(self, name):
        return getattr(self._inner, name)


def apply_supply(rt, voltage: float = 1.0, strength: float = 1.0) -> dict:
    """Scale the whole torque envelope by `voltage * strength`. 1.0 x 1.0 leaves the stack untouched."""
    v = 1.0 if voltage in (None, 0, 0.0) else float(voltage)
    s = 1.0 if strength in (None, 0, 0.0) else float(strength)
    act = getattr(rt, "actuator", None)
    if act is not None:
        while isinstance(act, SupplyScale):
            act = act._inner
        rt.actuator = act if (v == 1.0 and s == 1.0) else SupplyScale(act, v, s)
    return {"supply_voltage": v, "motor_strength_global": s, "torque_scale": v * s}


def plant_name(drive_model: str, wheel_model: str) -> str:
    """The one word a run report uses for the plant: `p50` (measured) or `legacy` (the old linear DC law)."""
    return "p50" if (drive_model == "p50" and wheel_model != "legacy") else "legacy"
