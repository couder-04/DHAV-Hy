"""The suite environments: the ten v1 scenarios plus the v1.1 additions.

Every number here is part of a frozen suite. Do not edit a released scenario in
place: add a new one and a new suite version instead (see README,
"Versioning"). New ``EnvSpec`` fields only enter ``to_dict`` when they differ
from their defaults, so the v1 digests stay unchanged.

Conventions
-----------
* Commands are body-frame ``(vx, vy, wz)`` and change on a fixed time schedule.
* Each schedule segment has a ``settle`` window (default 1.0 s) that is
  excluded from tracking metrics, so step changes are not scored as error.
* Pushes are world-frame forces on the trunk, triggered at a fixed time or
  when the trunk first crosses a fixed x position.
* Courses run along +x from the origin; ``course_end`` is the finish line and
  ``half_width`` the lateral bound (leaving it ends the trial as ``off_course``).
* ``command_mode="rc"`` (v1.1): segment commands are RC stick fractions in
  [-1, 1], multiplied by the policy's ``vx_max`` / ``vy_max`` / ``wz_max`` at
  run time (see ``envsuite.suites.CommandLimits``).
* ``dash`` (v1.1): the go segment is held until the trunk has covered
  ``dash.distance`` metres along +x, then the stop segment runs for
  ``dash.stop_s`` seconds. The run is cut short if the robot stalls.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, dataclass, field, replace
from functools import lru_cache

from . import ENV_IDS, ENV_IDS_V1, SUITE_VERSION, normalise_suite, suite_env_ids
from .terrain import (
    Box, Terrain, profile_hfield, rough_patch, slope_profile, step_boxes,
)

PUSH_N = 250.0   # spec: lateral push of 250 N ...
PUSH_S = 0.1     # ... for 0.1 s
PAYLOAD_KG = 10.0
# The ground plane sits 3 mm under height-field terrain so the two never z-fight
# where a height field is flat at zero (visual only; a 3 mm lip is negligible).
HF_PLANE_Z = -0.003


@dataclass(frozen=True)
class Segment:
    duration: float
    vx: float = 0.0
    vy: float = 0.0
    wz: float = 0.0
    settle: float = 1.0
    label: str = ""
    wz_amp: float = 0.0
    """v1.2: sinusoidal yaw-rate amplitude (rad/s) added to ``wz``."""
    wz_freq: float = 0.0
    """v1.2: frequency (Hz) of that sinusoid, phase 0 at the segment start."""


@dataclass(frozen=True)
class Push:
    force: tuple[float, float, float]
    duration: float = PUSH_S
    t: float | None = None
    x: float | None = None
    label: str = ""
    dv: float | None = None
    """v1.2: velocity impulse in m/s. The force magnitude becomes
    ``total mass x dv / duration`` along ``force``'s direction."""


@dataclass(frozen=True)
class Stress:
    """v1.2 actuator / timing conditions of a trial (1.0 / 0 = nominal)."""

    voltage: float = 1.0
    """Battery supply-voltage factor: scales stall torque and no-load speed."""
    kt: float = 1.0
    """Motor torque-constant factor: scales torque limits, divides no-load speed."""
    kp_scale: float = 1.0
    """Leg proportional-gain scale (wheels have no P gain)."""
    cmd_delay_leg_s: float = 0.0
    cmd_delay_wheel_s: float = 0.0
    obs_delay_s: float = 0.0


@dataclass(frozen=True)
class Payload:
    mass: float
    pos: tuple[float, float, float]
    """Payload centre of mass in the trunk frame, metres."""
    half_size: tuple[float, float, float] = (0.10, 0.08, 0.05)


@dataclass
class Trial:
    name: str
    schedule: list[Segment]
    pushes: list[Push] = field(default_factory=list)
    payload: Payload | None = None
    terrain: "Terrain | None" = None
    """v1.2: per-trial terrain (stress axes); None uses the env's terrain."""
    stress: Stress | None = None
    payload_attach_s: float | None = None
    """v1.2: the payload is (near) massless until this time, then gets its mass."""
    meta: dict = field(default_factory=dict)
    """v1.2: point description (axis, value, inside the training range, ...)."""

    @property
    def duration(self) -> float:
        return sum(s.duration for s in self.schedule)


@dataclass(frozen=True)
class Dash:
    """Position-triggered straight sprint (v1.1)."""

    distance: float = 100.0
    go_segment: int = 1
    """Index of the full-speed segment in the trial schedule."""
    stop_s: float = 6.0
    """Length of the stop phase after the distance mark."""
    max_go_s: float = 100.0
    """Give up if the mark is not reached this long after the go command."""
    stall_after_s: float = 10.0
    stall_window_s: float = 5.0
    stall_min_m: float = 0.5
    """End the run early if less than this was covered in the last window."""
    stop_speed_mps: float = 0.1
    """Horizontal speed below which the robot counts as stopped."""


@dataclass
class EnvSpec:
    id: str
    title: str
    summary: str
    terrain: Terrain
    trials: list[Trial]
    course_end: float | None = None
    half_width: float | None = None
    image_x: float = 0.0
    """x position the README image is centred on."""
    command_mode: str = "absolute"
    """"absolute": commands in m/s, rad/s. "rc": fractions of vx_max / vy_max / wz_max."""
    score_kind: str = "default"
    """"default", "dash" or "stand" (see envsuite.api)."""
    dash: Dash | None = None
    since: str = "v1"
    """First suite version containing this env."""
    group: str = ""
    """v1.2: benchmark section-3 scenario family ("cmd_sweep", "stress", ...)."""
    extra: dict = field(default_factory=dict)
    """v1.2: scenario parameters that enter the digest (e.g. the yaw sinusoid)."""

    def to_dict(self) -> dict:
        d = {
            "id": self.id, "title": self.title,
            "course_end": self.course_end, "half_width": self.half_width,
            "terrain_digest": self.terrain.digest(),
            "trials": [_trial_dict(t) for t in self.trials],
        }
        # v1.1 fields: only when non-default, so v1 digests are unchanged.
        if self.command_mode != "absolute":
            d["command_mode"] = self.command_mode
        if self.score_kind != "default":
            d["score_kind"] = self.score_kind
        if self.dash is not None:
            d["dash"] = asdict(self.dash)
        if self.extra:
            d["extra"] = self.extra
        return d

    def digest(self) -> str:
        blob = json.dumps(self.to_dict(), sort_keys=True).encode()
        return hashlib.sha256(blob).hexdigest()[:16]


_SEG_NEW = {"wz_amp": 0.0, "wz_freq": 0.0}
_PUSH_NEW = {"dv": None}


def _trial_dict(t: Trial) -> dict:
    """``asdict`` without the v1.2 fields at their defaults (frozen digests)."""
    d = asdict(t)
    for s in d["schedule"]:
        for k, v in _SEG_NEW.items():
            if s.get(k) == v:
                s.pop(k)
    for p in d["pushes"]:
        for k, v in _PUSH_NEW.items():
            if p.get(k) == v:
                p.pop(k)
    if t.terrain is None:
        d.pop("terrain")
    else:
        d["terrain"] = t.terrain.digest()
    for k in ("stress", "payload_attach_s"):
        if d.get(k) is None:
            d.pop(k)
    if not d.get("meta"):
        d.pop("meta")
    return d


def trial_terrain(env: "EnvSpec", trial: Trial) -> Terrain:
    return trial.terrain if trial.terrain is not None else env.terrain


def _stand(d=1.0):
    return Segment(d, settle=0.0, label="stand")


def _cruise(v, total, ramp=(1.0, 2.0), ramp_seg=2.0):
    """Stand 1 s, ramp through ``ramp`` speeds below v, then hold v."""
    segs = [_stand()]
    used = 1.0
    for r in ramp:
        if r < v:
            segs.append(Segment(ramp_seg, vx=r, label=f"ramp {r:g}"))
            used += ramp_seg
    segs.append(Segment(max(total - used, 1.0), vx=v, settle=1.5, label=f"cruise {v:g}"))
    return segs


# ----------------------------------------------------------------------
def _flat_speed_sweep() -> EnvSpec:
    speeds = [0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0]
    sched = [Segment(2.0, settle=0.0, label="stand")]
    sched += [Segment(4.0, vx=v, settle=1.5, label=f"vx {v:g}") for v in speeds]
    return EnvSpec(
        "flat_speed_sweep", "Flat speed sweep",
        "Flat ground. From standing, the forward command steps 0.5 -> 5.0 m/s in "
        "0.5 m/s increments, 4 s each. Measures achieved speed per step and the "
        "highest speed held without falling.",
        Terrain(), [Trial("sweep", sched)], image_x=0.0)


def _flat_tracking() -> EnvSpec:
    S = Segment
    sched = [
        _stand(),
        S(4.0, vx=1.0, label="fwd 1.0"),
        S(4.0, vx=2.0, wz=0.5, label="fwd 2.0 + yaw 0.5"),
        S(4.0, vx=2.0, wz=-0.5, label="fwd 2.0 + yaw -0.5"),
        S(4.0, vy=0.5, label="lateral +0.5"),
        S(4.0, vy=-0.5, label="lateral -0.5"),
        S(4.0, wz=1.0, label="spin +1.0"),
        S(4.0, wz=-1.0, label="spin -1.0"),
        S(4.0, vx=1.5, vy=0.3, label="diagonal"),
        S(4.0, vx=3.0, wz=0.3, label="fast arc"),
        S(4.0, vx=-0.5, label="reverse 0.5"),
        S(3.0, label="stop"),
    ]
    return EnvSpec(
        "flat_tracking", "Flat command tracking",
        "Flat ground. A fixed schedule of forward, lateral, yaw, combined and "
        "reverse commands (4 s each) scores lateral, yaw and forward tracking error.",
        Terrain(), [Trial("tracking", sched)], image_x=0.0)


def _rough(env_id: str, height: float, seed: int) -> EnvSpec:
    hw, x0, x1 = 3.0, 3.0, 43.0
    hf = rough_patch(seed, x0, x1, hw, height)
    return EnvSpec(
        env_id, f"Rough ground, {height * 100:.0f} cm",
        f"A 40 m x 6 m strip of random bumps up to {height * 100:.0f} cm "
        f"(0.2 m lattice, seed {seed}) after a 3 m flat run-up. Cruise command "
        "2.0 m/s; the finish line is at the end of the strip.",
        Terrain(hfields=[hf], plane_z=HF_PLANE_Z), [Trial("cruise", _cruise(2.0, 28.0))],
        course_end=x1, half_width=hw - 0.5, image_x=x0 + 1.5)


def _steps() -> EnvSpec:
    hw, rise = 3.0, 0.10
    # Up 10, up 20, down 10, down 0, then isolated 10 cm ledges / blocks.
    treads = [3.0, 2.0, 2.0, 2.0, 2.0, 2.5, 1.2, 2.0, 0.6, 2.0, 1.5, 2.0, 0.4, 2.0, 2.0, 2.0, 1.0, 3.0]
    pattern = [0, 1, 2, 1, 0, 0, 1, 0, 1, 0, 1, 2, 1, 0, 1, 2, 1, 0]
    boxes, x_end = step_boxes(0.0, hw, rise, treads, pattern)
    return EnvSpec(
        "steps_10cm", "Steps, 10 cm",
        "Square-edged 10 cm risers, up and down: a two-step pyramid, single "
        "ledges, short 0.4-0.6 m blocks, and a second pyramid with a 1 m top. "
        "Cruise command 1.5 m/s.",
        Terrain(boxes=boxes), [Trial("cruise", _cruise(1.5, 30.0, ramp=(1.0,)))],
        course_end=x_end, half_width=hw - 0.5, image_x=5.0)


def _slopes() -> EnvSpec:
    hw = 3.0
    xs, zs = slope_profile(3.0, [
        ("up", 4.0, 5.0), ("flat", 2.0, 0), ("up", 4.0, 10.0), ("flat", 2.0, 0),
        ("down", 4.0, 10.0), ("flat", 2.0, 0), ("down", 4.0, 5.0), ("flat", 3.0, 0),
        ("up", 4.0, 15.0), ("flat", 2.5, 0), ("down", 4.0, 15.0), ("flat", 3.0, 0),
    ])
    hf = profile_hfield(xs, zs, hw)
    return EnvSpec(
        "slopes_15deg", "Slopes up to 15 deg",
        "Smooth ramps: 5 and 10 deg up and down, then a 15 deg climb, a 2.5 m "
        "plateau and a 15 deg descent. Cruise command 1.5 m/s.",
        Terrain(hfields=[hf], plane_z=HF_PLANE_Z), [Trial("cruise", _cruise(1.5, 35.0, ramp=(1.0,)))],
        course_end=float(xs[-1]), half_width=hw - 0.5, image_x=float(xs[9]) + 1.0)


def _push_recovery() -> EnvSpec:
    F = PUSH_N
    d = F / math.sqrt(2)
    pushes = [
        Push((0, F, 0), t=6.0, label="lateral +y"),
        Push((0, -F, 0), t=8.5, label="lateral -y"),
        Push((F, 0, 0), t=11.0, label="forward +x"),
        Push((-F, 0, 0), t=13.5, label="backward -x"),
        Push((d, d, 0), t=16.0, label="diagonal +x+y"),
        Push((-d, -d, 0), t=18.5, label="diagonal -x-y"),
        Push((0, F, 0), t=21.0, label="lateral +y (turning)"),
        Push((0, -F, 0), t=23.5, label="lateral -y (turning)"),
    ]
    sched = [_stand(), Segment(2.0, vx=1.0, label="ramp 1"), Segment(2.0, vx=2.0, label="ramp 2"),
             Segment(15.0, vx=3.0, settle=1.0, label="cruise 3.0"),
             Segment(6.0, vx=2.0, wz=0.4, label="arc 2.0 / 0.4")]
    return EnvSpec(
        "push_recovery", "Push recovery",
        "Flat ground, running at 3 m/s then arcing. Eight 250 N x 0.1 s pushes "
        "on the trunk (lateral, frontal, rear, diagonal) at fixed times, 2.5 s apart.",
        Terrain(), [Trial("pushes", sched, pushes=pushes)], image_x=0.0)


def _payload_shift() -> EnvSpec:
    sched = [_stand(), Segment(2.0, vx=1.0, label="fwd 1.0"), Segment(3.0, vx=2.5, label="fwd 2.5"),
             Segment(3.0, vx=2.0, wz=0.6, label="arc"), Segment(2.0, label="stop")]
    m = PAYLOAD_KG
    offsets = [
        ("centre_high", (0.0, 0.0, 0.14)),
        ("front", (0.07, 0.0, 0.14)),
        ("rear", (-0.07, 0.0, 0.14)),
        ("left", (0.0, 0.07, 0.14)),
        ("right", (0.0, -0.07, 0.14)),
        ("front_right", (0.07, -0.07, 0.14)),
    ]
    trials = [Trial(name, list(sched), payload=Payload(m, pos)) for name, pos in offsets]
    return EnvSpec(
        "payload_shift", "Payload, 10 kg off-centre",
        "Flat ground. Six trials with a 10 kg payload fixed to the trunk, its "
        "centre of mass 14 cm above the trunk origin and shifted 0 / +-7 cm in "
        "x and y. Each trial: stand, 1.0 then 2.5 m/s, a 2 m/s arc, stop.",
        Terrain(), trials, image_x=0.0)


def _low_friction() -> EnvSpec:
    hw = 4.0
    pads = [(-2.0, 4.0, 1.0), (4.0, 19.0, 0.5), (19.0, 34.0, 0.4), (34.0, 49.0, 0.3), (49.0, 53.0, 1.0)]
    shade = {1.0: (0.45, 0.47, 0.52, 1), 0.5: (0.55, 0.68, 0.80, 1),
             0.4: (0.66, 0.78, 0.88, 1), 0.3: (0.80, 0.88, 0.95, 1)}
    boxes = [Box(a, b, -hw, hw, top=0.0, friction=mu, rgba=shade[mu], name=f"mu_{mu:g}_{i}")
             for i, (a, b, mu) in enumerate(pads)]
    sched = [_stand(), Segment(2.0, vx=1.0, label="ramp 1"),
             Segment(6.0, vx=2.0, label="cruise 2.0"),
             Segment(3.0, vx=2.0, wz=0.3, label="arc +0.3"),
             Segment(3.0, vx=2.0, wz=-0.3, label="arc -0.3"),
             Segment(4.0, vx=2.0, label="cruise 2.0"),
             Segment(3.0, vx=2.0, wz=0.3, label="arc +0.3"),
             Segment(3.0, vx=2.0, wz=-0.3, label="arc -0.3"),
             Segment(4.0, vx=2.0, label="cruise 2.0")]
    return EnvSpec(
        "low_friction", "Low friction",
        "Three 15 m patches with friction 0.5, 0.4 and 0.3 (the contact uses "
        "the patch value, not the wheel's 0.8). Cruise at 2.0 m/s with gentle "
        "S-turns.",
        Terrain(boxes=boxes, plane_z=-0.02), [Trial("cruise", sched)],
        course_end=49.0, half_width=hw - 0.5, image_x=19.0)


def _mixed_course() -> EnvSpec:
    hw = 3.0
    rough5 = rough_patch(1105, 5.0, 20.0, hw, 0.05)
    sx, sz = slope_profile(24.0, [("up", 5.0, 10.0), ("flat", 3.0, 0), ("down", 5.0, 10.0)])
    slope = profile_hfield(sx, sz, hw)
    steps, _ = step_boxes(41.0, hw, 0.10, [2.0, 2.0, 2.0, 2.0], [1, 2, 1, 0])
    rough10 = rough_patch(1110, 55.0, 70.0, hw, 0.10)
    pushes = [Push((0, PUSH_N, 0), x=52.0, label="lateral +y @52 m"),
              Push((0, -PUSH_N, 0), x=78.0, label="lateral -y @78 m"),
              Push((0, PUSH_N, 0), x=88.0, label="lateral +y @88 m")]
    sched = _cruise(3.0, 60.0)
    return EnvSpec(
        "mixed_course", "Mixed 100 m course",
        "A 100 m run from standing: 5 cm bumps, a 10 deg hill, 10 cm steps up "
        "and down, 10 cm bumps, then a flat finish, with three 250 N lateral "
        "pushes. Cruise command 3.0 m/s.",
        Terrain(boxes=steps, hfields=[rough5, slope, rough10], plane_z=HF_PLANE_Z),
        [Trial("course", sched, pushes=pushes)],
        course_end=100.0, half_width=hw - 0.5, image_x=43.0)


# ----------------------------------------------------------------------
# Suite v1.1 additions
# ----------------------------------------------------------------------
DASH_LANE_HW = 2.5     # lane half-width; leaving it ends the run as lane_exit
DASH_END = 130.0       # flat run-out past the 100 m mark for the stop
GRASS_MU, MARBLE_MU = 0.6, 0.4


def _dash_trial() -> Trial:
    d = Dash()
    return Trial("dash", [
        Segment(1.0, settle=0.0, label="stand"),
        Segment(d.max_go_s, vx=1.0, settle=1.0, label="go: full vx"),
        Segment(d.stop_s, settle=0.0, label="stop"),
    ])


def _dash(env_id: str, surface: str) -> EnvSpec:
    hw = DASH_LANE_HW
    lane = [Box(-3.0, DASH_END, -hw - 0.05, -hw, top=0.001, bottom=-0.05, rgba=(0.95, 0.95, 0.95, 1),
                name="lane_left"),
            Box(-3.0, DASH_END, hw, hw + 0.05, top=0.001, bottom=-0.05, rgba=(0.95, 0.95, 0.95, 1),
                name="lane_right"),
            Box(99.9, 100.1, -hw, hw, top=0.001, bottom=-0.05, rgba=(0.85, 0.2, 0.2, 1),
                name="mark_100m")]
    if surface == "default":
        terrain = Terrain(boxes=lane)
        title, what = "Dash 100 m", "flat ground with the robot's default contact friction"
    elif surface == "grass":
        hf = rough_patch(2100, 1.0, DASH_END, hw + 1.0, 0.015, cell=0.25, step=0.005)
        hf.friction = GRASS_MU
        hf.rgba = (0.35, 0.55, 0.25, 1.0)
        terrain = Terrain(boxes=lane, hfields=[hf], plane_z=HF_PLANE_Z, plane_friction=GRASS_MU)
        title = "Dash 100 m, grass-like"
        what = (f"grass-like ground: friction {GRASS_MU:g} and random bumps up to 1.5 cm "
                "(0.25 m lattice, seed 2100)")
    elif surface == "marble":
        lane = [Box(-3.0, DASH_END, -hw - 1.0, hw + 1.0, top=0.0, bottom=-0.05, friction=MARBLE_MU,
                    rgba=(0.92, 0.92, 0.90, 1), name="marble")] + lane
        terrain = Terrain(boxes=lane, plane_z=-0.01, plane_friction=MARBLE_MU)
        title, what = "Dash 100 m, marble-like", f"smooth marble-like floor, friction {MARBLE_MU:g}"
    else:  # pragma: no cover
        raise ValueError(surface)
    return EnvSpec(
        env_id, title,
        f"From the standing pose, a full forward command (RC 1.0 x vx_max) on {what}. "
        "When the trunk passes the 100 m mark the command switches to stop (0, 0, 0) for "
        f"6 s. Scores time to 100 m, speed tracking, yaw drift, lateral strafe and the stop; "
        f"leaving the {2 * hw:g} m lane ends the run.",
        terrain, [_dash_trial()], course_end=None, half_width=hw, image_x=2.0,
        command_mode="rc", score_kind="dash", dash=Dash(), since="v1.1")


def _stand_push() -> EnvSpec:
    F = PUSH_N
    pushes = [Push((0, F, 0), t=2.0, label="lateral +y"),
              Push((0, -F, 0), t=4.5, label="lateral -y"),
              Push((0, F, 0), t=7.0, label="lateral +y"),
              Push((0, -F, 0), t=9.5, label="lateral -y")]
    return EnvSpec(
        "stand_push_250n", "Standing push, 250 N lateral",
        "Standing still with a zero command, the trunk takes four 250 N x 0.1 s "
        "lateral pushes (+y, -y, +y, -y) 2.5 s apart. Scores survival, recovery "
        "time and how far the robot drifts from where it stood.",
        Terrain(), [Trial("stand_pushes", [Segment(13.0, settle=0.0, label="stand")], pushes=pushes)],
        image_x=0.0, score_kind="stand", since="v1.1")


def _slopes_25() -> EnvSpec:
    hw = 3.0
    xs, zs = slope_profile(3.0, [
        ("up", 4.0, 10.0), ("flat", 2.0, 0), ("up", 4.0, 20.0), ("flat", 2.5, 0),
        ("down", 4.0, 20.0), ("flat", 2.0, 0), ("up", 3.0, 25.0), ("flat", 2.5, 0),
        ("down", 3.0, 25.0), ("flat", 2.0, 0), ("down", 4.0, 10.0), ("flat", 3.0, 0),
    ])
    hf = profile_hfield(xs, zs, hw)
    return EnvSpec(
        "slopes_25deg", "Slopes up to 25 deg",
        "Smooth ramps: 10 and 20 deg up and down, then a 25 deg climb, a 2.5 m "
        "plateau and a 25 deg descent. Cruise command 1.5 m/s.",
        Terrain(hfields=[hf], plane_z=HF_PLANE_Z), [Trial("cruise", _cruise(1.5, 40.0, ramp=(1.0,)))],
        course_end=float(xs[-1]), half_width=hw - 0.5, image_x=float(xs[7]) + 1.0, since="v1.1")


def _lateral_shuffle() -> EnvSpec:
    S = Segment
    sched = [
        _stand(),
        S(3.0, vy=1.0, label="vy +1.0"),
        S(3.0, vy=-1.0, label="vy -1.0"),
        S(3.0, vy=0.5, wz=0.5, label="vy +0.5 yaw +0.5"),
        S(3.0, vy=-0.5, wz=-0.5, label="vy -0.5 yaw -0.5"),
        S(3.0, vx=0.3, vy=1.0, label="vx 0.3 vy +1.0"),
        S(3.0, vx=0.3, vy=-1.0, label="vx 0.3 vy -1.0"),
        S(1.5, vy=1.0, settle=0.5, label="flick +1.0"),
        S(1.5, vy=-1.0, settle=0.5, label="flick -1.0"),
        S(1.5, vy=1.0, settle=0.5, label="flick +1.0"),
        S(1.5, vy=-1.0, settle=0.5, label="flick -1.0"),
        S(2.0, label="stop"),
    ]
    return EnvSpec(
        "lateral_shuffle", "Lateral shuffle (self-collision)",
        "Flat ground. RC-style lateral commands (fractions of vy_max): full left and "
        "right, lateral with yaw, lateral while creeping forward, and quick left/right "
        "flicks. Tracks vy and counts leg-leg contacts (self-collision).",
        Terrain(), [Trial("shuffle", sched)], image_x=0.0, command_mode="rc", since="v1.1")


_BUILDERS = {
    "flat_speed_sweep": _flat_speed_sweep,
    "flat_tracking": _flat_tracking,
    "rough_5cm": lambda: _rough("rough_5cm", 0.05, 505),
    "rough_10cm": lambda: _rough("rough_10cm", 0.10, 510),
    "steps_10cm": _steps,
    "slopes_15deg": _slopes,
    "push_recovery": _push_recovery,
    "payload_shift": _payload_shift,
    "low_friction": _low_friction,
    "mixed_course": _mixed_course,
    "dash_100m": lambda: _dash("dash_100m", "default"),
    "dash_100m_grass": lambda: _dash("dash_100m_grass", "grass"),
    "dash_100m_marble": lambda: _dash("dash_100m_marble", "marble"),
    "stand_push_250n": _stand_push,
    "slopes_25deg": _slopes_25,
    "lateral_shuffle": _lateral_shuffle,
}
from .scenarios_v12 import BUILDERS_V12  # noqa: E402
from .scenarios_xterra import BUILDERS_XTERRA  # noqa: E402

_BUILDERS.update(BUILDERS_V12)
_BUILDERS.update(BUILDERS_XTERRA)
assert tuple(_BUILDERS) == ENV_IDS


def is_builtin(env_id: str) -> bool:
    return env_id in _BUILDERS


def builtin_env(env_id: str) -> EnvSpec:
    if env_id not in _BUILDERS:
        raise KeyError(f"unknown env {env_id!r}; choose from {', '.join(ENV_IDS)}")
    return _BUILDERS[env_id]()


@lru_cache(maxsize=None)
def get_env(env_id: str) -> EnvSpec:
    if env_id in _BUILDERS:
        return _BUILDERS[env_id]()
    from .farms import find_env
    env = find_env(env_id)
    if env is None:
        raise KeyError(f"unknown env {env_id!r}; choose from {', '.join(ENV_IDS)} or a farm's environments")
    return env


def resolve_trial(env: EnvSpec, trial: Trial, cmd_scale, mrs: float | None = None) -> Trial:
    """Absolute-unit copy of ``trial``: RC fractions times ``cmd_scale`` (vx, vy, wz max).

    ``command_mode="mrs"`` (v1.2): forward commands are fractions of the maximum
    reliable speed ``mrs`` (m/s); lateral / yaw stay absolute."""
    if env.command_mode == "mrs":
        if mrs is None:
            raise ValueError(f"{env.id} needs the maximum reliable speed (mrs=...)")
        segs = [replace(s, vx=s.vx * float(mrs)) for s in trial.schedule]
        return replace(trial, schedule=segs)
    if env.command_mode != "rc":
        return trial
    sx, sy, sw = (float(v) for v in cmd_scale)
    segs = [replace(s, vx=s.vx * sx, vy=s.vy * sy, wz=s.wz * sw) for s in trial.schedule]
    if env.extra.get("driver"):
        return replace(trial, schedule=segs, meta={**trial.meta, "wz_max": sw})
    return replace(trial, schedule=segs)


def suite_manifest(suite: str | None = None) -> dict:
    """Frozen digest of every env in ``suite`` (default: the latest).

    The v1 manifest keeps its original shape. From v1.1 the profile's physics
    rules (hardware limits, friction priority, policy rate, history init) are
    part of the manifest and of the suite digest.
    """
    suite = normalise_suite(suite)
    ids = suite_env_ids(suite)
    envs = {i: get_env(i).digest() for i in ids}
    if suite == "v1":
        blob = json.dumps(envs, sort_keys=True).encode()
        return {"suite_version": "v1",
                "suite_digest": hashlib.sha256(blob).hexdigest()[:16], "envs": envs}
    from .suites import get_profile
    physics = get_profile(suite).physics_dict()
    blob = json.dumps({"envs": envs, "physics": physics}, sort_keys=True).encode()
    return {"suite_version": suite, "suite_digest": hashlib.sha256(blob).hexdigest()[:16],
            "envs": envs, "physics": physics}


__all__ = ["Segment", "Push", "Stress", "Payload", "trial_terrain", "Trial", "Dash", "EnvSpec", "get_env", "resolve_trial",
           "suite_manifest", "ENV_IDS", "ENV_IDS_V1", "SUITE_VERSION"]
