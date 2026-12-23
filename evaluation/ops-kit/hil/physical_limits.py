"""What the robot can physically meet at the evaluation, and the checks that keep everything else out of a score.

A HIL result is only a readiness result when every stress in the run is one the real robot can meet on the day:
the organisers' spec (payload, push, slope, obstacle), the measured motors, the floors named for the venue and
the timing the hardware can have. A case, a factor value or an s2r profile outside that is a STRESS run: still
runnable on request (--allow-stress), never part of a stage, the ladder or a readiness verdict.

Three more kinds of case are not physical at all and are dropped from the catalog:
  ideal      a world with no delay spread, no noise and no parameter error (a mathematical robot)
  duplicate  the same world and the same command under a second name (it would count one result twice)
  simulator  a knob of the simulator (time step, solver iterations), not of the robot

Every limit below names where it comes from. A limit with no source is not in this file.

    check_case(case)            -> (kind, reason)   kind: "" ok | "stress" | "ideal"
    check_factors(values)       -> [reason, ...]    resolved factor values (hil_factors)
    check_profile(name)         -> (kind, reason)   s2r profile ranges
    check_envsuite(env, trial)  -> [reason, ...]    one envsuite trial
    signature(case)             -> str              equal for two cases that are the same run
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
import math
import re
from typing import Any

# ------------------------------------------------------------------------------------------------ the limits
# name: (value, where it comes from)
LIMITS: dict[str, tuple[float, str]] = {
    "payload_kg": (10.0, "organisers: 10 kg box (organizer_parity.PAYLOAD_KG)"),
    "com_xy_cm": (7.0, "organisers: box CoM within +-7 cm (organizer_parity.COM_XY_M)"),
    "com_z_cm": (14.0, "organisers: box CoM 14 cm above the trunk (organizer_parity.COM_Z_M)"),
    "push_n": (250.0, "organisers: 250 N push (organizer_parity.PUSH_N)"),
    "push_ns": (25.0, "organisers: 250 N for 0.1 s = 25 N.s (organizer_parity.PUSH_N x PUSH_S)"),
    "slope_deg": (25.0, "organisers: ramps up to 25 deg (official hardware_filter slope)"),
    "side_deg": (10.0, "official hardware_filter: side slope up to 10 deg"),
    "obstacle_m": (0.10, "organisers: obstacles up to 10 cm (official hardware_filter obstacle)"),
    "mu_min": (0.30, "surfaces.py: dry marble 0.30-0.45 is the slickest floor named for the venue"),
    "mu_margin": (1.3, "official hardware_filter: mu >= 1.3 x tan(slope), or any robot slides"),
    "delay_ms": (30.0, "team cap on command + sensor delay: the policy's trained delay range ends at 30 ms. The "
                       "organisers set none (imp.txt line 42: no sim delays, latency is not evaluated)"),
    "command_to_motor_ms": (20.0, "team, 6 Dec 2026: a command reaches the motor about 20 ms after the Pi sends it "
                                  "(CAN write + motor frame + controller); every run applies at least this"),
    "jitter_ms": (10.0, "official hardware_filter: timing jitter up to 10 ms"),
    "frame_drop": (0.03, "official hardware_filter: at most 3 % lost frames"),
    "torque_min": (0.70, "official hardware_filter: leg torque (kt x voltage) not below 0.70"),
    "gain_lo": (0.80, "official hardware_filter: PD gain error 0.8-1.2"),
    "gain_hi": (1.20, "official hardware_filter: PD gain error 0.8-1.2"),
    "gyro_bias": (0.04, "official hardware_filter: gyro bias up to 0.04 rad/s"),
    "joint_friction_nm": (0.45, "factor_registry: leg joint Coulomb friction cap 0.45 N.m (1.0 was 5x the XML)"),
    "wheel_friction_nm": (0.12, "factor_registry: wheel motor Coulomb friction cap 0.12 N.m"),
    "wheel_no_load_lo": (33.0, "measured wheel motor: no-load 33-35 rad/s"),
    "wheel_no_load_hi": (35.0, "measured wheel motor: no-load 33-35 rad/s"),
}

ROBOT_MASS_KG = 22.9          # dhav1w model (envsuite turns a push given as a speed change into mass x dv / t)
ROUNDING = 1.01               # the suite's "1.1 m/s" push is 252 N on the bare robot; 1 % is rounding, not stress

# Profiles that describe no robot: every spread and every noise is zero.
IDEAL_PROFILES = ("off", "neutral")

# Drive-world tracks with ground the venue does not have (sim2real_bench/drive_world_s2r.py world()).
TRACK_STRESS: dict[int, str] = {
    1: "track 1 'slippery': ice patches mu 0.08-0.15 on 30 % of the lane (floor below mu 0.30)",
    9: "track 9 'marble hall': wet spots mu 0.12 (floor below mu 0.30)",
    12: "track 12 'gusts': side-wind pulses up to 130 N and 26 N.s, five zones (a 25 m/s gale on this body)",
    29: "track 29 'mixed soft': a wet-marble patch mu 0.15 (floor below mu 0.30)",
}
# Tracks with steps above the 10 cm obstacle spec: run and reported, never part of a pass rate.
TRACK_UNSCORED: dict[int, str] = {
    4: "track 4 'obstacles': 12 cm stairs and rubble, 15 cm curb (above the 10 cm obstacle spec)",
    5: "track 5 'temple': 126 stairs with 7-14 cm risers (above the 10 cm obstacle spec)",
}

# Factors that are knobs of the simulator, not of the robot.
SIMULATOR_FACTORS = ("sim_timestep", "solver_iterations")


def lim(name: str) -> float:
    return LIMITS[name][0]


def _f(x, default=0.0) -> float:
    try:
        return float(x)
    except (TypeError, ValueError):
        return float(default)


# ------------------------------------------------------------------------------------------------ pieces
def check_payload(payload) -> list[str]:
    """payload = (kg, x cm, y cm, z cm)."""
    if payload is None:
        return []
    kg, x, y, z = (_f(v) for v in list(payload)[:4])
    why = []
    if kg > lim("payload_kg") + 1e-9:
        why.append(f"payload {kg:g} kg (spec {lim('payload_kg'):g} kg)")
    if max(abs(x), abs(y)) > lim("com_xy_cm") + 1e-9:
        why.append(f"payload CoM {x:+g}/{y:+g} cm (spec +-{lim('com_xy_cm'):g} cm)")
    if z > lim("com_z_cm") + 1e-9:
        why.append(f"payload CoM {z:g} cm high (spec {lim('com_z_cm'):g} cm)")
    return why


def check_push(force_n: float, duration_s: float) -> list[str]:
    why = []
    f, s = abs(_f(force_n)), abs(_f(duration_s))
    if f > lim("push_n") * ROUNDING:
        why.append(f"push {f:.0f} N (spec {lim('push_n'):g} N)")
    elif f * s > lim("push_ns") * ROUNDING:
        why.append(f"push {f:.0f} N x {s:g} s = {f * s:.1f} N.s (spec {lim('push_ns'):g} N.s)")
    return why


def check_mu(mu: float, slope_deg: float = 0.0, side_deg: float = 0.0) -> list[str]:
    mu = _f(mu)
    if mu < lim("mu_min") - 1e-9:
        return [f"floor mu {mu:g} (venue floor is not below {lim('mu_min'):g})"]
    tilt = math.radians(math.hypot(_f(slope_deg), _f(side_deg)))
    if tilt > 0 and mu < lim("mu_margin") * math.tan(tilt) - 1e-9:
        return [f"floor mu {mu:g} on {math.degrees(tilt):.0f} deg (any robot slides: needs "
                f"{lim('mu_margin') * math.tan(tilt):.2f})"]
    return []


def check_slope(ramp_deg: float, heading_rad: float = 0.0) -> list[str]:
    """A whole-world slope of ramp_deg whose uphill direction is heading_rad from the robot's nose."""
    ramp = abs(_f(ramp_deg))
    if ramp <= 0:
        return []
    side = math.degrees(math.asin(min(1.0, abs(math.sin(math.radians(ramp)) * math.sin(_f(heading_rad))))))
    why = []
    if ramp > lim("slope_deg") + 1e-9:
        why.append(f"slope {ramp:g} deg (spec {lim('slope_deg'):g} deg)")
    if side > lim("side_deg") + 1e-6:
        why.append(f"side slope {side:.0f} deg (limit {lim('side_deg'):g} deg)")
    return why


def surface_mu_min(surface) -> float | None:
    """Lowest mu a --surface value can put under the robot (None: the track's own ground)."""
    if surface in (None, "", "none", "organiser"):
        return None
    s = str(surface)
    if s.startswith("mu:"):
        return _f(s.split(":", 1)[1])
    try:
        import surfaces
        return float(surfaces.SURFACES[s]["mu"][0])
    except Exception:
        return None


# ------------------------------------------------------------------------------------------------ factors
_JITTER_KEYS = ("act_jitter_ms", "obs_jitter_ms", "loop_jitter_ms")
# Mean wait for the next 200 Hz motor frame (0-5 ms; runs measure 2.4-2.5). A fixed delay already includes it.
MOTOR_FRAME_WAIT_MS = 2.5
# Compulsory in every world and mode: no run gets a faster motor than this.
COMMAND_TO_MOTOR_MS = LIMITS["command_to_motor_ms"][0]


def controller_lag_ms(requested, can_ms, fixed_ms=0.0) -> float:
    """The controller lag a run applies: the requested one, raised until the command reaches the motor
    COMMAND_TO_MOTOR_MS after it is sent. A fixed delay stands for CAN write and the motor frame."""
    before = _f(fixed_ms) if _f(fixed_ms) else _f(can_ms) + MOTOR_FRAME_WAIT_MS
    return max(_f(requested), COMMAND_TO_MOTOR_MS - before)


def command_to_motor_ms(can_ms, lag_ms, fixed_ms=0.0) -> float:
    """Mean time from the Pi sending a command to the motor acting on it, with the minimum applied."""
    before = _f(fixed_ms) if _f(fixed_ms) else _f(can_ms) + MOTOR_FRAME_WAIT_MS
    return max(COMMAND_TO_MOTOR_MS, before + _f(lag_ms))


def sensor_age_cap_ms(can_ms, lag_ms, fixed_ms=0.0) -> float:
    """The most sensor age a profile may draw: what the delay cap leaves after the command reaches the motor."""
    return max(0.0, lim("delay_ms") - command_to_motor_ms(can_ms, lag_ms, fixed_ms))


def clip_range(value, cap: float):
    """A profile entry (a number or a (lo, hi) range) with nothing above `cap`; same shape, same RNG draws."""
    if isinstance(value, (tuple, list)):
        return type(value)(min(_f(x), cap) for x in value)
    return min(_f(value), cap)


def check_factors(values: dict[str, Any], fixed_delay_ms: float = 0.0) -> list[str]:
    """Reasons a resolved factor dict (hil_factors names) is outside what the robot can meet."""
    v = values or {}
    why: list[str] = []
    frame = 0.0 if _f(fixed_delay_ms) else MOTOR_FRAME_WAIT_MS
    command = _f(v.get("can_write_ms")) + _f(v.get("act_lag_ms")) + _f(fixed_delay_ms) + frame
    floored = command < COMMAND_TO_MOTOR_MS
    delay = command_to_motor_ms(v.get("can_write_ms"), v.get("act_lag_ms"), fixed_delay_ms) + _f(v.get("obs_delay_ms"))
    if delay > lim("delay_ms") + 1e-9:
        if floored:
            parts = f"command to motor {COMMAND_TO_MOTOR_MS:g} (the minimum)"
        else:
            parts = " + ".join(f"{k} {_f(v.get(k)):g}" for k in ("can_write_ms", "act_lag_ms")
                               if v.get(k) is not None)
            if fixed_delay_ms:
                parts += f" + fixed {fixed_delay_ms:g}"
            if frame:
                parts += f" + motor frame {frame:g}"
        if v.get("obs_delay_ms") is not None:
            parts += f" + obs_delay_ms {_f(v.get('obs_delay_ms')):g}"
        why.append(f"MODEL delay {delay:g} ms ({parts.lstrip(' +')}) above {lim('delay_ms'):g} ms")
    jit = sum(_f(v.get(k)) for k in _JITTER_KEYS)
    if jit > lim("jitter_ms") + 1e-9:
        why.append(f"MODEL jitter {jit:g} ms above {lim('jitter_ms'):g} ms")
    if _f(v.get("frame_drop")) > lim("frame_drop") + 1e-9:
        why.append(f"frame_drop {_f(v.get('frame_drop')):g} above {lim('frame_drop'):g}")
    torque = _f(v.get("motor_strength_global"), 1.0) * _f(v.get("supply_voltage"), 1.0)
    if torque < lim("torque_min") - 1e-9:
        why.append(f"motor strength x voltage {torque:.2f} below {lim('torque_min'):g}")
    for k in ("kp_scale", "kd_scale"):
        if k in v and not (lim("gain_lo") - 1e-9 <= _f(v[k], 1.0) <= lim("gain_hi") + 1e-9):
            why.append(f"{k} {_f(v[k]):g} outside {lim('gain_lo'):g}-{lim('gain_hi'):g}")
    if abs(_f(v.get("gyro_bias"))) > lim("gyro_bias") + 1e-9:
        why.append(f"gyro_bias {_f(v.get('gyro_bias')):g} above {lim('gyro_bias'):g} rad/s")
    if _f(v.get("joint_friction")) > lim("joint_friction_nm") + 1e-9:
        why.append(f"joint_friction {_f(v.get('joint_friction')):g} above {lim('joint_friction_nm'):g} N.m")
    if _f(v.get("wheel_friction")) > lim("wheel_friction_nm") + 1e-9:
        why.append(f"wheel_friction {_f(v.get('wheel_friction')):g} above {lim('wheel_friction_nm'):g} N.m")
    if v.get("wheel_max_speed") is not None:
        w = _f(v["wheel_max_speed"])
        if not (lim("wheel_no_load_lo") <= w <= lim("wheel_no_load_hi")):
            why.append(f"wheel no-load {w:g} rad/s outside the measured 33-35")
    if v.get("payload") is not None:
        why += check_payload(v["payload"])
    if v.get("push") is not None:
        n, s = list(v["push"])[:2]
        why += check_push(n, s)
    if v.get("ramp_deg") is not None:
        why += check_slope(v["ramp_deg"])
    mu = surface_mu_min(v.get("surface"))
    if mu is not None:
        why += check_mu(mu, _f(v.get("ramp_deg")))
    for k in SIMULATOR_FACTORS:
        if k in v:
            why.append(f"{k} is a simulator setting, not a property of the robot")
    return why


# ------------------------------------------------------------------------------------------------ s2r profiles
def _hi(r: dict, key: str) -> float:
    x = r.get(key, 0.0)
    return max(abs(_f(a)) for a in x) if isinstance(x, (list, tuple)) else abs(_f(x))


def _lo(r: dict, key: str, default: float = 1.0) -> float:
    x = r.get(key, default)
    return min(_f(a) for a in x) if isinstance(x, (list, tuple)) else _f(x, default)


def _mean(r: dict, key: str) -> float:
    x = r.get(key, 0.0)
    return sum(_f(a) for a in x) / len(x) if isinstance(x, (list, tuple)) else _f(x)


def profile_ranges(name: str) -> dict | None:
    import catalog
    return catalog._bench_s2r().RANGES.get(str(name))


def check_profile(name, ranges: dict | None = None) -> tuple[str, str]:
    """("", "") for a profile the robot can be; ("ideal", why) or ("stress", why) otherwise.

    On the rig the profile's action delay is not applied twice: the Pi's own time is REAL, and a g6 case turns
    the profile's mean action delay into the MODEL fixed delay, never under COMMAND_TO_MOTOR_MS. The run clips the
    profile's sensor age to what the delay cap leaves, so only a command path above the cap is outside it."""
    if name in (None, "") or str(name) in IDEAL_PROFILES:
        return "ideal", (f"profile {name or 'off'}: no delay spread, no sensor noise, no parameter error "
                         "(a mathematical robot)")
    r = ranges if ranges is not None else profile_ranges(str(name))
    if r is None:
        return "stress", f"profile {name}: unknown, cannot be checked"
    why = []
    command = max(COMMAND_TO_MOTOR_MS, _mean(r, "act_delay_ms"))
    if command > lim("delay_ms") + 1e-9:
        why.append(f"delay {command:g} ms (mean action delay, before any sensor age) above {lim('delay_ms'):g} ms")
    jit = sum(_hi(r, k) for k in _JITTER_KEYS)
    if jit > lim("jitter_ms") + 1e-9:
        why.append(f"jitter {jit:g} ms above {lim('jitter_ms'):g} ms")
    if _hi(r, "obs_dropout") > lim("frame_drop") + 1e-9:
        why.append(f"lost frames {_hi(r, 'obs_dropout'):g} above {lim('frame_drop'):g}")
    torque = _lo(r, "motor_strength") * _lo(r, "motor_strength_global") * (1.0 - _hi(r, "battery_drop"))
    if torque < lim("torque_min") - 1e-9:
        why.append(f"torque can fall to {torque:.2f} of nominal (below {lim('torque_min'):g})")
    for k in ("kp_scale", "kd_scale"):
        if _lo(r, k) < lim("gain_lo") - 1e-9 or _hi(r, k) > lim("gain_hi") + 1e-9:
            why.append(f"{k} {_lo(r, k):g}-{_hi(r, k):g} outside {lim('gain_lo'):g}-{lim('gain_hi'):g}")
    if _hi(r, "gyro_bias") > lim("gyro_bias") + 1e-9:
        why.append(f"gyro bias {_hi(r, 'gyro_bias'):g} above {lim('gyro_bias'):g} rad/s")
    if _hi(r, "leg_friction") > lim("joint_friction_nm") + 1e-9:
        why.append(f"leg friction up to {_hi(r, 'leg_friction'):g} N.m (cap {lim('joint_friction_nm'):g})")
    if _hi(r, "wheel_friction") > lim("wheel_friction_nm") + 1e-9:
        why.append(f"wheel friction up to {_hi(r, 'wheel_friction'):g} N.m (cap {lim('wheel_friction_nm'):g})")
    if _hi(r, "mass_kg") > lim("payload_kg") + 1e-9:
        why.append(f"mass error {_hi(r, 'mass_kg'):g} kg")
    if _hi(r, "com_cm") > lim("com_xy_cm") + 1e-9:
        why.append(f"CoM error {_hi(r, 'com_cm'):g} cm")
    return ("stress", f"profile {name}: " + "; ".join(why)) if why else ("", "")


# ------------------------------------------------------------------------------------------------ drive cases
_EV_PUSH = re.compile(r"push\s+(?:left|right)(?:\s+([0-9.]+))?")


def check_drive_spec(spec: dict[str, Any]) -> list[str]:
    """Reasons a drive-world case spec is outside what the robot can meet."""
    s = spec or {}
    why: list[str] = []
    track = s.get("track")
    if track is not None and int(track) in TRACK_STRESS:
        why.append(TRACK_STRESS[int(track)])
    why += check_payload(s.get("payload"))
    for p in s.get("pushes") or []:
        _t, force, dur = p
        why += check_push(math.sqrt(sum(_f(c) ** 2 for c in force)), dur)
    for m in _EV_PUSH.finditer(str(s.get("ev") or "")):
        if m.group(1):
            why += check_push(_f(m.group(1)), 0.1)
    ramp = _f(s.get("ramp_deg"))
    why += check_slope(ramp, _f(s.get("slope_heading")))
    mu = surface_mu_min(s.get("surface"))
    if mu is not None:
        why += check_mu(mu, ramp)
    if _f(s.get("model_fixed_delay_ms")) > lim("delay_ms") + 1e-9:
        why.append(f"MODEL fixed delay {_f(s.get('model_fixed_delay_ms')):g} ms above {lim('delay_ms'):g} ms")
    return why


def unscored_reason(spec: dict[str, Any]) -> str:
    """Why a drive case is run and reported but kept out of every pass rate ('' when it is scored)."""
    track = (spec or {}).get("track")
    return TRACK_UNSCORED.get(int(track), "") if track is not None else ""


# ------------------------------------------------------------------------------------------------ envsuite
def _terrain_mu_min(terrain) -> float:
    mus = [_f(terrain.plane_friction[0], 1.0)]
    for b in list(terrain.boxes) + list(terrain.hfields):
        fr = getattr(b, "friction", None)
        if fr is not None:
            mus.append(_f(fr[0] if isinstance(fr, (list, tuple)) else fr, 1.0))
    return min(mus)


def check_envsuite(env, trial) -> list[str]:
    """Reasons one envsuite trial is outside what the robot can meet."""
    from envsuite.scenarios import trial_terrain
    why: list[str] = []
    pl = trial.payload
    attach = trial.payload_attach_s
    if pl is not None:
        why += check_payload((pl.mass, pl.pos[0] * 100.0, pl.pos[1] * 100.0, pl.pos[2] * 100.0))
    for p in trial.pushes:
        if p.dv is not None:
            carried = pl.mass if (pl is not None and (attach is None or (p.t is not None and p.t >= attach))) else 0.0
            force = (ROBOT_MASS_KG + carried) * float(p.dv) / float(p.duration)
        else:
            force = math.sqrt(sum(_f(c) ** 2 for c in p.force))
        why += check_push(force, p.duration)
    st = trial.stress
    if st is not None:
        if st.voltage * st.kt < lim("torque_min") - 1e-9:
            why.append(f"torque (kt x voltage) {st.voltage * st.kt:.2f} below {lim('torque_min'):g}")
        if not (lim("gain_lo") - 1e-9 <= st.kp_scale <= lim("gain_hi") + 1e-9):
            why.append(f"kp_scale {st.kp_scale:g} outside {lim('gain_lo'):g}-{lim('gain_hi'):g}")
        # body.py replaces the trial's command delay with the robot's own path, never under COMMAND_TO_MOTOR_MS
        delay = max(COMMAND_TO_MOTOR_MS, 1000.0 * max(st.cmd_delay_leg_s, st.cmd_delay_wheel_s)) \
            + 1000.0 * st.obs_delay_s
        if delay > lim("delay_ms") + 1e-9:
            why.append(f"simulated delay {delay:g} ms above {lim('delay_ms'):g} ms")
    mu = _terrain_mu_min(trial_terrain(env, trial))
    why += check_mu(mu)
    meta = trial.meta or {}
    axis, val = meta.get("axis"), meta.get("value")
    if axis in ("obstacle", "drop", "stairs") and _f(val) > lim("obstacle_m") + 1e-9:
        why.append(f"{axis} {_f(val) * 100:.0f} cm (spec {lim('obstacle_m') * 100:.0f} cm)")
    if axis == "slope" and _f(val) > lim("slope_deg") + 1e-9:
        why.append(f"slope {_f(val):g} deg (spec {lim('slope_deg'):g} deg)")
    return why


def envsuite_unscored(env, trial) -> str:
    meta = trial.meta or {}
    if meta.get("unscored"):
        return f"envsuite marks {env.id} as unscored ({meta.get('axis', 'trial')})"
    if "stairs" in str(env.id):
        return f"{env.id}: stairs (reported, never part of a pass rate)"
    return ""


def _sig_obj(o):
    if dataclasses.is_dataclass(o) and not isinstance(o, type):
        return {f.name: _sig_obj(getattr(o, f.name)) for f in dataclasses.fields(o)
                if f.name not in ("name", "label", "rgba", "meta", "id", "title", "summary", "image_x", "since",
                                  "group", "trials")}
    if isinstance(o, dict):
        return {str(k): _sig_obj(v) for k, v in sorted(o.items(), key=lambda kv: str(kv[0]))}
    if isinstance(o, (list, tuple)):
        return [_sig_obj(v) for v in o]
    if hasattr(o, "tobytes") and hasattr(o, "shape"):
        return "nd:" + hashlib.sha1(o.tobytes()).hexdigest() + str(tuple(o.shape))
    if isinstance(o, float):
        return round(o, 9)
    return o


def envsuite_signature(env, trial) -> str:
    """Equal for two trials that are the same run: same course, schedule, pushes, payload and stress."""
    from envsuite.scenarios import trial_terrain
    doc = {"env": [_sig_obj(getattr(env, k, None)) for k in ("course_end", "half_width", "command_mode",
                                                               "score_kind", "dash")],
           "terrain": _sig_obj(trial_terrain(env, trial)),
           "trial": _sig_obj(dataclasses.replace(trial, terrain=None))}
    return hashlib.sha1(json.dumps(doc, sort_keys=True, default=str).encode()).hexdigest()


# ------------------------------------------------------------------------------------------------ whole cases
def check_official(spec: dict[str, Any]) -> list[str]:
    from official_bench_package.hardware_filter import check
    ok, why = check(spec)
    return [] if ok else [f"official hardware filter: {w}" for w in why]


def check_case(case) -> tuple[str, str]:
    """("", "") | ("stress", why) | ("ideal", why) for a catalog Case (envsuite cases: use check_envsuite)."""
    pin = getattr(case, "pin", None) or {}
    if "profile" in pin:
        kind, why = check_profile(pin["profile"])
        if kind == "ideal":
            return "ideal", why
    else:
        kind, why = "", ""
    reasons = [why] if kind == "stress" else []
    if case.backend == "drive":
        reasons += check_drive_spec(case.spec)
    elif case.backend == "official":
        if case.spec.get("tag") != "pi_nominal":
            reasons += check_official(case.spec)
    return ("stress", "; ".join(reasons)) if reasons else ("", "")


def signature(case) -> str:
    """Equal for two cases that are the same run (same world, scorer, spec and pin)."""
    return json.dumps([case.backend, case.scorer, case.spec, getattr(case, "pin", None) or {}],
                      sort_keys=True, default=str)


def table() -> list[tuple[str, float, str]]:
    return [(k, v, src) for k, (v, src) in LIMITS.items()]
