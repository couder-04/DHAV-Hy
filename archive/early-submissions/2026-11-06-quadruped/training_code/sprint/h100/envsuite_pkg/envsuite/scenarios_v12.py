"""Suite v1.2 scenarios: the benchmark scenario families and stress axes.

Every v1.2 trial starts from the standing pose, holds the stand for 1 s and
then runs its commands; the first 1 s after each command change is left out of
the tracking metrics (``Segment.settle = 1.0``). Ground contact uses an
explicit nominal friction (sliding 1.0, torsional 0.02, rolling 0) at the v1.1
contact priority, so the robot MJCF's own wheel friction does not leak in.

Families (``EnvSpec.group``):

* ``cmd_sweep``     - 41 commands (forward, backward, lateral, turning), 8 s each.
* ``terrain_sweep`` - 17 forward commands 0.25 -> 4.25 m/s on flat, uneven and stairs, 6 s each.
* ``top_speed``     - forward 2.0 -> 4.0 m/s in 0.1 m/s steps, 10 s each.
* ``dash``          - standing start, step to the maximum reliable speed (MRS), 100 m;
                      repeated with 10 kg at +14 cm.
* ``turn``          - forward at 80 % of the MRS with a sinusoidal yaw rate (0.5 / 1.0 /
                      1.5 rad/s amplitude, 0.2 Hz), 20 s.
* ``composite``     - one ~60 s logged run: speed holds, lateral push, +10 kg,
                      low-friction patch, 10 cm obstacles.
* ``stress``        - fixed forward command (``STRESS_VX``), one axis at a time, all
                      others nominal, 10 s per point.

The ``dash`` and ``turn`` families use ``command_mode="mrs"``: their forward
command is a fraction of the MRS measured by the ``top_speed`` family in the
same evaluation (see envsuite.selection).
"""

from __future__ import annotations

import math

import numpy as np

from .scenarios import (
    PUSH_S,
    Dash,
    EnvSpec,
    Payload,
    Push,
    Segment,
    Stress,
    Trial,
)
from .terrain import Box, Terrain, profile_hfield, rough_patch, step_boxes

NOMINAL_GROUND = (1.0, 0.02, 0.0)
"""(sliding, torsional, rolling) friction of the v1.2 nominal ground."""
WHEEL_RADIUS = 0.086
ROBOT_MASS_REF = 22.9
"""Reference robot mass (kg) used only to describe push points as forces."""
STRESS_VX = 2.0
"""Fixed forward command (m/s) of every stress point."""
SETTLE_S = 1.0
STAND_S = 1.0
HW = 3.0  # half-width of generated terrain strips

LOW_FRICTION_MU = 0.3


def _ground(**kw) -> Terrain:
    return Terrain(plane_friction=NOMINAL_GROUND, **kw)


def _stand() -> Segment:
    return Segment(STAND_S, settle=0.0, label="stand")


def _seg(d, vx=0.0, vy=0.0, wz=0.0, label="", **kw) -> Segment:
    return Segment(d, vx=vx, vy=vy, wz=wz, settle=SETTLE_S, label=label, **kw)


def _fmt(v: float) -> str:
    return f"{v:+.2f}".replace("+", "p").replace("-", "m").replace(".", "_")


# ----------------------------------------------------------------------
# Command sweep
# ----------------------------------------------------------------------
def sweep_commands() -> list[tuple[float, float, float]]:
    """The 41 (vx, vy, wz) commands of the flat command sweep."""
    cmds = [(round(0.25 * i, 2), 0.0, 0.0) for i in range(1, 13)]           # 12 forward
    cmds += [(-round(0.25 * i, 2), 0.0, 0.0) for i in range(1, 7)]          # 6 backward
    cmds += [(0.0, s * v, 0.0) for v in (0.25, 0.5, 0.75, 1.0) for s in (1, -1)]  # 8 lateral
    cmds += [(0.0, 0.0, s * w) for w in (0.5, 1.0, 1.5) for s in (1, -1)]   # 6 yaw in place
    cmds += [(1.0, 0.0, s * w) for w in (0.5, 1.0) for s in (1, -1)]        # 4 forward + yaw
    cmds += [(2.0, 0.0, s * 0.5) for s in (1, -1)]                          # 2 fast + yaw
    cmds += [(1.0, s * 0.5, 0.0) for s in (1, -1)]                          # 2 diagonal
    cmds += [(0.0, 0.0, 0.0)]                                               # 1 stand
    assert len(cmds) == 41
    return cmds


def _cmd_sweep_flat() -> EnvSpec:
    trials = []
    for vx, vy, wz in sweep_commands():
        name = f"vx{_fmt(vx)}_vy{_fmt(vy)}_wz{_fmt(wz)}"
        trials.append(Trial(name, [_stand(), _seg(8.0, vx, vy, wz, label="cmd")],
                            meta={"cmd": [vx, vy, wz]}))
    return EnvSpec(
        "cmd_sweep_flat", "Flat command sweep",
        "Flat nominal ground. 41 commands (12 forward 0.25-3.0, 6 backward to -1.5, 8 lateral "
        "up to +-1.0, 6 yaw in place up to +-1.5, 8 combined, 1 stand), each its own trial: "
        "1 s stand then 8 s at the command. Tracking range.",
        _ground(), trials, group="cmd_sweep", since="v1.2")


# ----------------------------------------------------------------------
# Terrain sweep
# ----------------------------------------------------------------------
TERRAIN_SWEEP_VX = tuple(round(0.25 * i, 2) for i in range(1, 18))   # 0.25 .. 4.25


def _uneven() -> Terrain:
    hf = rough_patch(1201, 1.0, 40.0, HW, 0.10, cell=0.2, step=0.005)
    hf.friction = NOMINAL_GROUND
    return _ground(hfields=[hf], plane_z=-0.003)


def _stairs() -> Terrain:
    pattern = [0, 1, 2, 3, 2, 1] * 6 + [0]
    boxes, _ = step_boxes(2.0, HW, 0.10, [1.0] * len(pattern), pattern)
    boxes = [Box(b.x0, b.x1, b.y0, b.y1, b.top, b.bottom, NOMINAL_GROUND, b.rgba, b.name)
             for b in boxes]
    return _ground(boxes=boxes)


def _terrain_sweep(kind: str) -> EnvSpec:
    terrain = {"flat": _ground, "uneven": _uneven, "stairs": _stairs}[kind]()
    what = {"flat": "flat nominal ground",
            "uneven": "uneven ground, random bumps up to 10 cm (0.2 m lattice, seed 1201) from x = 1 m",
            "stairs": "10 cm stairs, 1 m treads, up three and down three, repeated from x = 2 m"}[kind]
    trials = [Trial(f"vx{_fmt(v)}", [_stand(), _seg(6.0, v, label="cmd")], meta={"cmd": [v, 0.0, 0.0]})
              for v in TERRAIN_SWEEP_VX]
    return EnvSpec(
        f"terrain_sweep_{kind}", f"Terrain sweep, {kind}",
        f"{what[0].upper() + what[1:]}. 17 forward commands 0.25 -> 4.25 m/s, each its own trial: "
        "1 s stand then 6 s. Survival and tracking per terrain.",
        terrain, trials, group="terrain_sweep", since="v1.2")


# ----------------------------------------------------------------------
# Fine top-speed sweep
# ----------------------------------------------------------------------
TOP_SPEED_VX = tuple(round(2.0 + 0.1 * i, 1) for i in range(21))   # 2.0 .. 4.0


def _top_speed_fine() -> EnvSpec:
    trials = [Trial(f"vx{_fmt(v)}", [_stand(), Segment(2.0, vx=0.5 * v, settle=0.0, label="ramp half"),
                                     _seg(10.0, v, label="cmd")], meta={"cmd": [v, 0.0, 0.0]})
              for v in TOP_SPEED_VX]
    return EnvSpec(
        "top_speed_fine", "Fine top-speed sweep",
        "Flat nominal ground. Forward 2.0 -> 4.0 m/s in 0.1 m/s steps, each its own trial: 1 s "
        "stand, 2 s at half the command, 10 s at the command. Gives the exact failure speed and "
        "the maximum reliable speed (MRS) that the dash and turning scenarios use.",
        _ground(), trials, group="top_speed", since="v1.2")


# ----------------------------------------------------------------------
# Dash
# ----------------------------------------------------------------------
DASH_PAYLOAD = Payload(10.0, (0.0, 0.0, 0.14))


def _dash_standing(payload: bool) -> EnvSpec:
    d = Dash()
    hw = 2.5
    lane = [Box(-3.0, 130.0, -hw - 0.05, -hw, top=0.001, bottom=-0.05, rgba=(0.95, 0.95, 0.95, 1),
                name="lane_left"),
            Box(-3.0, 130.0, hw, hw + 0.05, top=0.001, bottom=-0.05, rgba=(0.95, 0.95, 0.95, 1),
                name="lane_right"),
            Box(99.9, 100.1, -hw, hw, top=0.001, bottom=-0.05, rgba=(0.85, 0.2, 0.2, 1),
                name="mark_100m")]
    trial = Trial("dash", [
        Segment(1.0, settle=0.0, label="stand"),
        Segment(d.max_go_s, vx=1.0, settle=1.0, label="go: MRS"),
        Segment(d.stop_s, settle=0.0, label="stop"),
    ], payload=DASH_PAYLOAD if payload else None)
    eid = "dash_standing_payload" if payload else "dash_standing"
    extra = " with a 10 kg payload whose centre of mass is 14 cm above the trunk origin" if payload else ""
    return EnvSpec(
        eid, "Standing-start dash" + (", 10 kg at +14 cm" if payload else ""),
        f"Flat nominal ground{extra}. From standing, the forward command steps from 0 to the "
        "maximum reliable speed (MRS) and holds it straight; at the 100 m mark it switches to "
        "stop for 6 s. Time to speed, 100 m time, heading and lateral drift, cost of transport.",
        _ground(boxes=lane), [trial], half_width=hw, image_x=2.0, command_mode="mrs",
        score_kind="dash", dash=d, group="dash", since="v1.2")


# ----------------------------------------------------------------------
# Turning at speed
# ----------------------------------------------------------------------
TURN_AMPS = (0.5, 1.0, 1.5)
TURN_FREQ = 0.2
TURN_FRACTION = 0.8


def _turn_at_speed() -> EnvSpec:
    trials = []
    for a in TURN_AMPS:
        trials.append(Trial(f"amp{_fmt(a)}", [
            _stand(),
            Segment(2.0, vx=0.5 * TURN_FRACTION, settle=0.0, label="ramp"),
            _seg(20.0, TURN_FRACTION, wz_amp=a, wz_freq=TURN_FREQ, label=f"sine yaw {a:g}"),
        ], meta={"wz_amp": a, "wz_freq": TURN_FREQ}))
    return EnvSpec(
        "turn_at_speed", "Turning at speed",
        "Flat nominal ground. Forward at 80% of the MRS with a sinusoidal yaw-rate command of "
        "amplitude 0.5, 1.0 and 1.5 rad/s at 0.2 Hz, 20 s each (own trials, after a 2 s ramp). "
        "Tipping margin (support-polygon margin) and lateral load transfer.",
        _ground(), trials, command_mode="mrs", group="turn", since="v1.2",
        extra={"fraction_of_mrs": TURN_FRACTION, "wz_freq_hz": TURN_FREQ})


# ----------------------------------------------------------------------
# Composite logged run
# ----------------------------------------------------------------------
COMPOSITE_PUSH_T = 19.0
COMPOSITE_PAYLOAD_T = 24.0


def _composite() -> EnvSpec:
    holds = [(3.0, 0.5), (3.0, 1.0), (3.0, 2.0), (3.0, 2.5), (4.0, 3.0)]
    sched = [_stand()] + [_seg(d, v, label=f"hold {v:g}") for d, v in holds]
    sched.append(_seg(60.0 - 1.0 - sum(d for d, _ in holds), 2.0, label="cruise 2.0"))
    F = ROBOT_MASS_REF * 1.1 / PUSH_S   # ~250 N
    pushes = [Push((0.0, 1.0, 0.0), t=COMPOSITE_PUSH_T, dv=1.1, label="lateral push 1.1 m/s")]
    low = Box(60.0, 75.0, -HW, HW, top=0.0, bottom=-0.05, friction=(LOW_FRICTION_MU, 0.02, 0.0),
              rgba=(0.75, 0.85, 0.95, 1.0), name="low_friction")
    obstacles = [Box(85.0 + 3.0 * i, 85.6 + 3.0 * i, -HW, HW, top=0.10, bottom=-0.05,
                     friction=NOMINAL_GROUND, name=f"obstacle{i}") for i in range(5)]
    terrain = Terrain(boxes=[low] + obstacles, plane_z=-0.002, plane_friction=NOMINAL_GROUND)
    trial = Trial("composite", sched, pushes=pushes,
                  payload=Payload(10.0, (0.0, 0.0, 0.14)), payload_attach_s=COMPOSITE_PAYLOAD_T,
                  meta={"push_force_ref_n": round(F, 1)})
    return EnvSpec(
        "composite_60s", "Composite logged run",
        "About 60 s on one course: speed holds at 0.5 / 1 / 2 / 2.5 / 3 m/s (3-4 s each), then "
        f"2 m/s cruise; a lateral push of 1.1 m/s (about 250 N for 0.1 s) at t = {COMPOSITE_PUSH_T:g} s; "
        f"10 kg at +14 cm added at t = {COMPOSITE_PAYLOAD_T:g} s; a friction-{LOW_FRICTION_MU:g} patch "
        "at x = 60-75 m; five 10 cm obstacles at x = 85-98 m. Every per-step trace is logged.",
        terrain, [trial], course_end=105.0, group="composite", since="v1.2", image_x=60.0)


# ----------------------------------------------------------------------
# Stress axes
# ----------------------------------------------------------------------
def _stress_sched() -> list[Segment]:
    return [_stand(), Segment(2.0, vx=0.5 * STRESS_VX, settle=0.0, label="ramp"),
            _seg(10.0, STRESS_VX, label="stress point")]


def _obstacle_terrain(h: float) -> Terrain:
    if h <= 0:
        return _ground()
    boxes = [Box(4.0 + 4.0 * i, 5.0 + 4.0 * i, -HW, HW, top=h, bottom=-0.05, friction=NOMINAL_GROUND,
                 name=f"block{i}") for i in range(12)]
    return _ground(boxes=boxes)


def _slope_terrain(deg: float) -> Terrain:
    if deg <= 0:
        return _ground()
    length = 40.0
    xs = np.array([3.0, 3.0 + length, 3.0 + length + 0.05])
    top = length * math.tan(math.radians(deg))
    zs = np.array([0.0, top, top])
    hf = profile_hfield(xs, zs, HW, res=0.05)
    hf.friction = NOMINAL_GROUND
    return _ground(hfields=[hf])


# (axis, title, unit, points [(value, inside_training_range)], training range text)
STRESS_AXES = {
    "payload_mass": ("Payload mass on top", "kg",
                     [(0.0, True), (5.0, True), (10.0, True), (15.0, False), (20.0, False)],
                     "-1 to +12 kg (COM at +7 cm)"),
    "payload_com": ("Payload centre-of-mass offset at 10 kg", "m",
                    [((0, 0, 0.0), True), ((0, 0, 0.07), True), ((0, 0, 0.14), True), ((0, 0, 0.20), False),
                     ((0.07, 0, 0.14), True), ((-0.07, 0, 0.14), True), ((0, 0.07, 0.14), True),
                     ((0, -0.07, 0.14), True)],
                    "+-7 cm horizontal; -3 to +14 cm vertical"),
    "voltage": ("Battery supply-voltage factor", "x",
                [(1.0, True), (0.9, True), (0.8, False), (0.7, False)], "0.85-1.05"),
    "kt": ("Motor torque-constant factor", "x", [(1.0, True), (0.85, False), (0.7, False)], "0.9-1.1"),
    "kp": ("Leg proportional-gain scale", "x", [(1.0, True), (0.8, False), (0.6, False)], "0.9-1.1"),
    "cmd_delay": ("Command delay (legs; wheels get half)", "ms",
                  [(0, True), (10, True), (20, True), (40, True), (60, False)],
                  "legs 0-40 ms, wheels 0-20 ms"),
    "obs_delay": ("Observation delay", "ms", [(0, True), (20, True), (40, False)], "0-20 ms"),
    "friction": ("Ground sliding friction", "mu",
                 [(1.0, True), (0.6, True), (0.3, True), (0.15, True), (0.08, True)], "0.04-1.5"),
    "push": ("Lateral push (velocity change)", "m/s",
             [(0.0, True), (0.75, True), (1.1, True), (1.5, False), (2.0, False)], "up to 1.2 m/s"),
    "rolling": ("Rolling-resistance coefficient", "Crr",
                [(0.0, True), (0.03, True), (0.06, False), (0.1, False)],
                "0.006-0.058 (0 = nominal ground)"),
    "obstacle": ("Obstacle height (1 m blocks every 4 m)", "m",
                 [(0.0, True), (0.05, True), (0.10, True), (0.15, False)], "2-10 cm"),
    "slope": ("Slope (incline from x = 3 m)", "deg",
              [(0.0, True), (10.0, True), (20.0, True), (25.0, True)], "0-25 deg"),
}
STRESS_PUSH_TIMES = (3.0, 5.5, 8.0)
STRESS_MASS_COM_Z = 0.07


def _is_nominal(axis: str, value) -> bool:
    return value == STRESS_AXES[axis][2][0][0]


def _stress_trial(axis: str, value, inside: bool) -> Trial:
    kw: dict = {}
    if axis == "payload_mass":
        if value > 0:
            kw["payload"] = Payload(float(value), (0.0, 0.0, STRESS_MASS_COM_Z))
    elif axis == "payload_com":
        kw["payload"] = Payload(10.0, tuple(float(v) for v in value))
    elif axis == "voltage":
        kw["stress"] = Stress(voltage=float(value))
    elif axis == "kt":
        kw["stress"] = Stress(kt=float(value))
    elif axis == "kp":
        kw["stress"] = Stress(kp_scale=float(value))
    elif axis == "cmd_delay":
        kw["stress"] = Stress(cmd_delay_leg_s=value / 1000.0, cmd_delay_wheel_s=value / 2000.0)
    elif axis == "obs_delay":
        kw["stress"] = Stress(obs_delay_s=value / 1000.0)
    elif axis == "friction":
        kw["terrain"] = Terrain(plane_friction=(float(value), 0.02, 0.0))
    elif axis == "push":
        if value > 0:
            kw["pushes"] = [Push((0.0, 1.0 if i % 2 == 0 else -1.0, 0.0), t=t, dv=float(value),
                                 label=f"lateral {value:g} m/s")
                            for i, t in enumerate(STRESS_PUSH_TIMES)]
    elif axis == "rolling":
        kw["terrain"] = Terrain(plane_friction=(1.0, 0.02, float(value) * WHEEL_RADIUS))
    elif axis == "obstacle":
        kw["terrain"] = _obstacle_terrain(float(value))
    elif axis == "slope":
        kw["terrain"] = _slope_terrain(float(value))
    else:  # pragma: no cover
        raise ValueError(axis)
    if kw.get("stress") == Stress():
        kw.pop("stress")
    vname = "_".join(_fmt(v) for v in value) if isinstance(value, tuple) else _fmt(float(value))
    meta = {"axis": axis, "value": list(value) if isinstance(value, tuple) else value,
            "unit": STRESS_AXES[axis][1], "inside_training_range": bool(inside),
            "nominal": _is_nominal(axis, value)}
    return Trial(f"{axis}_{vname}", _stress_sched(), meta=meta, **kw)


def _stress_env(axis: str) -> EnvSpec:
    title, unit, points, rng = STRESS_AXES[axis]
    trials = [_stress_trial(axis, v, inside) for v, inside in points]
    pts = ", ".join(("(" + ", ".join(f"{c:g}" for c in v) + ")") if isinstance(v, tuple) else f"{v:g}"
                    for v, _ in points)
    return EnvSpec(
        f"stress_{axis}", f"Stress: {title}",
        f"Fixed forward command {STRESS_VX:g} m/s on nominal ground, only this axis changed: "
        f"{title} = {pts} {unit} (training range {rng}). Each point is its own trial: 1 s stand, "
        "2 s ramp, 10 s at the command.",
        _ground(), trials, group="stress", since="v1.2",
        extra={"axis": axis, "stress_vx": STRESS_VX, "training_range": rng})


# ----------------------------------------------------------------------
# Unscored stress scenarios (v1.2.1): stairs and a drop (cliff)
# ----------------------------------------------------------------------
# Geometry follows the common starter's sweep scenes, re-implemented here:
# a straight staircase of solid steps (0.20 m treads, 2 m wide, 1 m run-up)
# and a raised deck that ends at a lip 3 m ahead of the start.
STAIR_RUN = 0.20
STAIR_START_X = 1.0
STAIR_STEPS = 64
STAIR_WIDTH = 2.0
STAIR_LANDING = 10.0
"""Top landing depth (longer than the starter's 1 m so a 2 m/s run stays on it)."""
STAIR_VX = STRESS_VX
STAIR_HOLD_S = 6.0
DROP_LIP_X = 3.0
DROP_DECK_BACK = 6.0
DROP_WIDTH = 8.0
PASS_PATH_M = {"stairs": STAIR_START_X + 1.0, "drop": DROP_LIP_X + 1.0}
"""A point passes when every seed survives and travels at least this far (1 m
past the first stair / the lip), so standing still does not pass."""
STAIR_RGBA = (0.70, 0.55, 0.35, 1.0)
DECK_RGBA = (0.55, 0.50, 0.42, 1.0)

# (axis, title, unit, points [(value, inside_training_range)], training range text)
# ``inside_training_range`` is None where the training curriculum states no range.
UNSCORED_STRESS = {
    "stairs": ("Stair rise (0.20 m treads, 64 steps up)", "m",
               [(0.0, True), (0.05, None), (0.08, None), (0.10, None)],
               "not stated (rise 0.08 m is the common starter's default)"),
    "drop": ("Drop height (cliff 3 m ahead)", "m",
             [(0.0, True), (0.05, True), (0.10, True), (0.20, False), (2.0, False)],
             "drop column 0.05-0.10 m (2.0 m is the common starter's default)"),
}


def stair_terrain(rise: float) -> Terrain:
    """Straight staircase: step k (1..64) is a solid box up to k x ``rise``,
    0.20 m deep, from x = 1 m; then a 10 m landing at the top. 2 m wide."""
    if rise <= 0:
        return _ground()
    hw = 0.5 * STAIR_WIDTH
    boxes = []
    for k in range(1, STAIR_STEPS + 1):
        x0 = STAIR_START_X + (k - 1) * STAIR_RUN
        boxes.append(Box(x0, x0 + STAIR_RUN, -hw, hw, top=k * rise, bottom=-0.05,
                         friction=NOMINAL_GROUND, rgba=STAIR_RGBA, name=f"stair{k}"))
    x_top = STAIR_START_X + STAIR_STEPS * STAIR_RUN
    boxes.append(Box(x_top, x_top + STAIR_LANDING, -hw, hw, top=STAIR_STEPS * rise, bottom=-0.05,
                     friction=NOMINAL_GROUND, rgba=STAIR_RGBA, name="stair_landing"))
    return _ground(boxes=boxes)


def drop_terrain(h: float) -> Terrain:
    """Cliff: the robot starts on a deck (top z = 0) that ends at x = 3 m; past
    the lip the ground plane is ``h`` lower. Deck 6 m behind the start, 8 m wide."""
    if h <= 0:
        return _ground()
    hw = 0.5 * DROP_WIDTH
    deck = Box(-DROP_DECK_BACK, DROP_LIP_X, -hw, hw, top=0.0, bottom=-h - 0.05,
               friction=NOMINAL_GROUND, rgba=DECK_RGBA, name="drop_deck")
    return Terrain(boxes=[deck], plane_z=-float(h), plane_friction=NOMINAL_GROUND)


def _unscored_sched(axis: str) -> list[Segment]:
    if axis == "stairs":
        return [_stand(), Segment(2.0, vx=0.5 * STAIR_VX, settle=0.0, label="ramp"),
                _seg(STAIR_HOLD_S, STAIR_VX, label="stress point")]
    return _stress_sched()


def _unscored_env(axis: str) -> EnvSpec:
    title, unit, points, rng = UNSCORED_STRESS[axis]
    build = {"stairs": stair_terrain, "drop": drop_terrain}[axis]
    trials = []
    for v, inside in points:
        meta = {"axis": axis, "value": v, "unit": unit, "inside_training_range": inside,
                "nominal": v == points[0][0], "unscored": True, "pass_path_m": PASS_PATH_M[axis]}
        trials.append(Trial(f"{axis}_{_fmt(float(v))}", _unscored_sched(axis),
                            terrain=build(float(v)), meta=meta))
    pts = ", ".join(f"{v:g}" for v, _ in points)
    hold = STAIR_HOLD_S if axis == "stairs" else 10.0
    where = ("a 64-step staircase (0.20 m treads, 2 m wide) from x = 1 m with a 10 m top landing"
             if axis == "stairs" else
             "a deck that ends at a lip 3 m ahead (8 m wide); the ground past it is lower")
    return EnvSpec(
        f"stress_{axis}", f"Stress (unscored): {title}",
        f"Unscored. Fixed forward command {STRESS_VX:g} m/s, {where}: {title} = {pts} {unit} "
        f"(training range {rng}). Each point is its own trial: 1 s stand, 2 s ramp, {hold:g} s at "
        "the command. A point passes when it survives and travels 1 m past the first stair / the lip. Pass / fall, progress, tracking error and CoT are reported; the scenario "
        "never enters the score, the domain subscores, simple_sum or the selection.",
        _ground(), trials, group="stress_unscored", since="v1.2.1",
        extra={"axis": axis, "stress_vx": STRESS_VX, "training_range": rng, "unscored": True})


BUILDERS_V12 = {
    "cmd_sweep_flat": _cmd_sweep_flat,
    "terrain_sweep_flat": lambda: _terrain_sweep("flat"),
    "terrain_sweep_uneven": lambda: _terrain_sweep("uneven"),
    "terrain_sweep_stairs": lambda: _terrain_sweep("stairs"),
    "top_speed_fine": _top_speed_fine,
    "dash_standing": lambda: _dash_standing(False),
    "dash_standing_payload": lambda: _dash_standing(True),
    "turn_at_speed": _turn_at_speed,
    "composite_60s": _composite,
    **{f"stress_{a}": (lambda a=a: _stress_env(a)) for a in STRESS_AXES},
    "stress_stairs": lambda: _unscored_env("stairs"),
    "stress_drop": lambda: _unscored_env("drop"),
}
