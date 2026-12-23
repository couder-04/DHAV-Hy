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
# wheel: stall 14 Nm is measured; 45 rad/s no-load is a PLACEHOLDER. derated drops free-spin toward ~32 rad/s.
WHEEL_MODELS = ("official", "derated")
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
                    "ThermalDerate") and hasattr(act, "_inner"):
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
    """Scale only the wheel DC limits — the wheel curve was never shared (Aerofreak 2026-12-02)."""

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


def apply_wheel(rt, model: str = "official") -> dict:
    """Select the wheel envelope. `derated` applies curves.yaml derated_all wheel scales."""
    if model not in WHEEL_MODELS:
        raise ValueError(f"wheel model must be one of {WHEEL_MODELS}; got {model!r}")
    act = getattr(rt, "actuator", None)
    if act is None or model == "official":
        return {"wheel_model": "official", "note": "14 Nm measured; 45 rad/s no-load is a PLACEHOLDER"}
    # peel an existing WheelScale so re-apply is clean
    while isinstance(act, WheelScale):
        act = act._inner
    rt.actuator = WheelScale(act, *DERATE_WHEEL)
    return {"wheel_model": "derated", "torque_scale": DERATE_WHEEL[0], "speed_scale": DERATE_WHEEL[1]}
