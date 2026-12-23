"""Extra environment variants (additive; NOT part of the frozen v1.x suites).

The frozen registry (``scenarios.ENV_IDS``) is untouched. Variants have their own
registry here. Ids are ``<family>_<name>_<e|m|h>`` (easy / medium / hard):

* ``terrain_*``  - the ten builders in ``terrain.VARIANT_TERRAINS`` (forward run).
* ``disturb_*``  - pushes, payload shift, friction strips on flat ground.
* ``stress_*``   - actuator / latency conditions on uneven ground.
* ``cmd_*``      - command-schedule shapes (stop-and-go, S-curve, figure-8, zigzag).
* ``sample_variants(n, seed)`` - seeded random terrain x disturbance x command mixes.

``register_variants()`` adds them to ``scenarios._BUILDERS`` so ``get_env`` (and
tools built on it, e.g. xfarm ``TeleopSim``) can resolve them. It is opt-in and
never changes ``ENV_IDS``.
"""

from __future__ import annotations

import numpy as np

from . import scenarios as _sc
from .scenarios import EnvSpec, Payload, Push, Segment, Stress, Trial
from .terrain import VARIANT_TERRAINS, VHW, Box, Terrain, rough_patch

LEVELS = ("e", "m", "h")
_LEVEL_NAME = {"e": "easy", "m": "medium", "h": "hard"}
_NOM = (1.0, 0.02, 0.0)
CRUISE_VX = 1.0


def _stand() -> Segment:
    return Segment(1.0, settle=0.0, label="stand")


def _run_s(course_end: float, vx: float) -> float:
    return max(6.0, (course_end - 1.0) / max(vx, 0.1) + 2.0)


def _flat() -> Terrain:
    return Terrain(plane_friction=_NOM)


def _uneven(level: int, seed: int = 7) -> Terrain:
    hf = rough_patch(seed, 1.0, 40.0, VHW, (0.03, 0.06, 0.10)[level])
    hf.friction = _NOM
    return Terrain(hfields=[hf], plane_z=-0.003, plane_friction=_NOM)


def _spec(vid: str, title: str, summary: str, terrain: Terrain, trial: Trial,
          course_end: float | None, group: str) -> EnvSpec:
    return EnvSpec(vid, title, summary, terrain, [trial], course_end=course_end,
                   half_width=VHW, group=group, since="variants")


# ----------------------------------------------------------------------
# terrain_*
# ----------------------------------------------------------------------
def _terrain_env(name: str, lv: str, seed: int = 0) -> EnvSpec:
    level = LEVELS.index(lv)
    terr, end = VARIANT_TERRAINS[name](level, seed)
    vx = 0.6 if name in ("narrow_beam", "gap_trench", "stepping_stones") else CRUISE_VX
    trial = Trial(f"{name}_{lv}", [_stand(), Segment(_run_s(end, vx), vx=vx, label="cmd")],
                  meta={"axis": "terrain", "name": name, "level": level, "seed": seed})
    if name == "ring_stairs":  # spawn is mid-arena: climb in +x only after settling
        trial = Trial(trial.name, [_stand(), Segment(8.0, vx=vx, label="cmd")], meta=trial.meta)
    return _spec(f"terrain_{name}_{lv}", f"{name.replace('_', ' ')} ({_LEVEL_NAME[lv]})",
                 f"{name.replace('_', ' ')}, level {level}, seed {seed}. Forward {vx} m/s.",
                 terr, trial, end, "variant_terrain")


# ----------------------------------------------------------------------
# disturb_*
# ----------------------------------------------------------------------
def _push_lateral(lv: str) -> EnvSpec:
    dv = (0.5, 1.0, 1.5)[LEVELS.index(lv)]
    pushes = [Push((0.0, s, 0.0), t=t, dv=dv, label=f"lat{i}")
              for i, (t, s) in enumerate([(5.0, 1.0), (9.0, -1.0), (13.0, 1.0)])]
    trial = Trial(f"push_lat_{lv}", [_stand(), Segment(16.0, vx=1.0, label="cmd")], pushes=pushes,
                  meta={"axis": "push", "dv": dv})
    return _spec(f"disturb_push_lateral_{lv}", f"Lateral pushes ({_LEVEL_NAME[lv]})",
                 f"Three alternating sideways velocity kicks of {dv} m/s while cruising at 1 m/s.",
                 _flat(), trial, None, "variant_disturb")


def _push_forward(lv: str) -> EnvSpec:
    dv = (0.5, 1.0, 1.5)[LEVELS.index(lv)]
    pushes = [Push((s, 0.0, 0.0), t=t, dv=dv, label=f"fwd{i}")
              for i, (t, s) in enumerate([(5.0, 1.0), (9.0, -1.0), (13.0, 1.0)])]
    trial = Trial(f"push_fwd_{lv}", [_stand(), Segment(16.0, vx=1.0, label="cmd")], pushes=pushes,
                  meta={"axis": "push", "dv": dv})
    return _spec(f"disturb_push_forward_{lv}", f"Fore/aft pushes ({_LEVEL_NAME[lv]})",
                 f"Forward / backward velocity kicks of {dv} m/s while cruising at 1 m/s.",
                 _flat(), trial, None, "variant_disturb")


def _payload_shift(lv: str) -> EnvSpec:
    mass = (4.0, 8.0, 12.0)[LEVELS.index(lv)]
    pay = Payload(mass, (0.14, 0.0, 0.08))
    trial = Trial(f"payload_{lv}", [_stand(), Segment(14.0, vx=1.2, label="cmd")], payload=pay,
                  payload_attach_s=4.0, meta={"axis": "payload", "mass": mass})
    return _spec(f"disturb_payload_shift_{lv}", f"Payload dropped on trunk ({_LEVEL_NAME[lv]})",
                 f"{mass:g} kg appears 14 cm forward of the trunk centre after 4 s of cruising.",
                 _flat(), trial, None, "variant_disturb")


def _friction_transition(lv: str) -> EnvSpec:
    mu = (0.5, 0.3, 0.15)[LEVELS.index(lv)]
    boxes = [Box(4.0 + 6.0 * i, 6.5 + 6.0 * i, -VHW, VHW, top=0.001,
                 friction=(mu, 0.005, 0.0)) for i in range(3)]
    trial = Trial(f"fric_{lv}", [_stand(), Segment(18.0, vx=1.5, label="cmd")],
                  meta={"axis": "friction", "mu": mu})
    return _spec(f"disturb_friction_transition_{lv}", f"Slippery strips ({_LEVEL_NAME[lv]})",
                 f"Three 2.5 m strips with sliding friction {mu} at 1.5 m/s.",
                 Terrain(boxes=boxes, plane_friction=_NOM), trial, 22.0, "variant_disturb")


# ----------------------------------------------------------------------
# stress_*
# ----------------------------------------------------------------------
def _stress_env(kind: str, lv: str) -> EnvSpec:
    i = LEVELS.index(lv)
    st = {
        "voltage": Stress(voltage=(0.9, 0.8, 0.7)[i]),
        "latency": Stress(cmd_delay_leg_s=(0.02, 0.04, 0.06)[i], cmd_delay_wheel_s=(0.02, 0.04, 0.06)[i],
                          obs_delay_s=(0.01, 0.02, 0.03)[i]),
        "weak_motor": Stress(kt=(0.9, 0.8, 0.7)[i], kp_scale=(0.9, 0.8, 0.7)[i]),
    }[kind]
    trial = Trial(f"stress_{kind}_{lv}", [_stand(), Segment(12.0, vx=2.0, label="cmd")], stress=st,
                  meta={"axis": f"stress_{kind}", "level": i})
    return _spec(f"stress_{kind}_{lv}", f"Stress: {kind.replace('_', ' ')} ({_LEVEL_NAME[lv]})",
                 f"Uneven ground (bumps to {(3, 6, 10)[i]} cm) at 2 m/s with {kind.replace('_', ' ')} stress.",
                 _uneven(i), trial, None, "variant_stress")


# ----------------------------------------------------------------------
# cmd_*
# ----------------------------------------------------------------------
def _cmd_schedule(kind: str, s: float) -> list[Segment]:
    if kind == "stop_and_go":
        segs = []
        for _ in range(4):
            segs += [Segment(3.0, vx=1.0 * s, label="go"), Segment(2.0, label="stop")]
        return segs
    if kind == "s_curve":
        return [Segment(16.0, vx=1.0 * s, wz_amp=0.8, wz_freq=0.1, label="s_curve")]
    if kind == "figure8":
        return [Segment(24.0, vx=0.8 * s, wz_amp=0.6 * s, wz_freq=1 / 12, label="figure8")]
    if kind == "lateral_zigzag":
        return [Segment(3.0, vx=0.8 * s, vy=0.5 * s, label="left"),
                Segment(3.0, vx=0.8 * s, vy=-0.5 * s, label="right")] * 3
    raise KeyError(kind)


def _cmd_env(kind: str, lv: str) -> EnvSpec:
    s = (1.0, 1.6, 2.2)[LEVELS.index(lv)]
    trial = Trial(f"cmd_{kind}_{lv}", [_stand(), *_cmd_schedule(kind, s)],
                  meta={"axis": "command", "kind": kind, "scale": s})
    return _spec(f"cmd_{kind}_{lv}", f"Command: {kind.replace('_', ' ')} ({_LEVEL_NAME[lv]})",
                 f"{kind.replace('_', ' ')} schedule at speed scale {s} on flat ground.",
                 _flat(), trial, None, "variant_cmd")


# ----------------------------------------------------------------------
# registry
# ----------------------------------------------------------------------
def _make_builders() -> dict:
    b = {}
    for lv in LEVELS:
        for name in VARIANT_TERRAINS:
            b[f"terrain_{name}_{lv}"] = lambda n=name, l=lv: _terrain_env(n, l)
        b[f"disturb_push_lateral_{lv}"] = lambda l=lv: _push_lateral(l)
        b[f"disturb_push_forward_{lv}"] = lambda l=lv: _push_forward(l)
        b[f"disturb_payload_shift_{lv}"] = lambda l=lv: _payload_shift(l)
        b[f"disturb_friction_transition_{lv}"] = lambda l=lv: _friction_transition(l)
        for k in ("voltage", "latency", "weak_motor"):
            b[f"stress_{k}_{lv}"] = lambda k=k, l=lv: _stress_env(k, l)
        for k in ("stop_and_go", "s_curve", "figure8", "lateral_zigzag"):
            b[f"cmd_{k}_{lv}"] = lambda k=k, l=lv: _cmd_env(k, l)
    return b


VARIANT_BUILDERS = _make_builders()
VARIANT_IDS = tuple(VARIANT_BUILDERS)


def get_variant_env(env_id: str) -> EnvSpec:
    if env_id not in VARIANT_BUILDERS:
        raise KeyError(f"unknown variant {env_id!r}; see VARIANT_IDS")
    return VARIANT_BUILDERS[env_id]()


def sample_variants(n: int, seed: int = 0) -> list[EnvSpec]:
    """``n`` seeded random mixes of terrain x (optional) push x command shape."""
    rng = np.random.default_rng(seed)
    names = list(VARIANT_TERRAINS)
    out = []
    for i in range(n):
        name, level = names[rng.integers(len(names))], int(rng.integers(3))
        tseed = int(rng.integers(1_000_000))
        terr, end = VARIANT_TERRAINS[name](level, tseed)
        vx = float(rng.choice([0.6, 1.0, 1.5]))
        wz = float(rng.choice([0.0, 0.0, 0.4]))
        pushes = []
        if rng.random() < 0.5:
            pushes = [Push((0.0, float(rng.choice([-1.0, 1.0])), 0.0), t=float(rng.uniform(4, 9)),
                           dv=float(rng.uniform(0.3, 1.2)), label="rand")]
        trial = Trial(f"proc{i}", [_stand(), Segment(_run_s(end, vx), vx=vx, wz_amp=wz, wz_freq=0.1)],
                      pushes=pushes, meta={"terrain": name, "level": level, "seed": tseed})
        out.append(_spec(f"proc_{seed}_{i}", f"Procedural {i}: {name} L{level}",
                         f"seed {tseed}, vx {vx}, yaw amp {wz}, pushes {len(pushes)}", terr, trial, end,
                         "variant_proc"))
    return out


def register_variants() -> tuple[str, ...]:
    """Make variants resolvable by ``scenarios.get_env`` (opt-in; ``ENV_IDS`` unchanged)."""
    for k, f in VARIANT_BUILDERS.items():
        _sc._BUILDERS.setdefault(k, f)
    return VARIANT_IDS
