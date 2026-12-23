"""Scenarios of the hardware-readiness benchmark (``envsuite real``).

Two kinds of scenario can be run:

1. The four built-in benchmark scenarios below (self-contained, depend only on the frozen
   terrain primitives).
2. ANY environment of the upstream evaluation suite (``envsuite.ENV_IDS``: ``rough_10cm``,
   ``mixed_course``, ``stress_voltage``, ``turn_at_speed``, ``dash_standing``, ...), addressed
   as ``env_id`` or, for environments made of many trials, ``env_id:trial_name``.
   Fractional commands (``rc`` / ``mrs`` mode) are converted to m/s, multi-trial environments are
   sampled (``max_trials``), and the environment's own stress setting is kept (see
   ``real_bench.compose_stress``).

Presets (``--scenarios``): ``quick``, ``default`` (cheaper but still broad), ``core``, ``full``.

* ``flat_cruise`` - flat nominal ground, 1 s stand then 8 s at 2.0 m/s.
* ``ripples``     - sinusoidal ripples (amplitude 4 cm, wavelength 0.9 m, x = 2 .. 24 m), 1.0 m/s.
* ``curbs``       - five 8 cm full-width curbs, each 1.5 m deep, every 3 m from x = 2 m, 1.0 m/s.
* ``push``        - flat ground, 1.0 m/s, three alternating sideways velocity kicks of 1.0 m/s
                    (t = 5, 9, 13 s).

Every scenario starts with a 1 s stand, so a trial that cannot even stand fails at once.
"""

from __future__ import annotations

import math

import numpy as np

from . import ENV_IDS
from .scenarios import EnvSpec, Push, Segment, Trial, get_env, resolve_trial
from .suites import CommandLimits
from .terrain import Box, Terrain, profile_hfield

HW = 3.0
"""Half-width (m) of the generated courses; leaving it ends the trial as ``off_course``."""
NOMINAL_GROUND = (1.0, 0.02, 0.0)
"""(sliding, torsional, rolling) friction of the nominal ground."""
X0 = 2.0
"""Start pad length: terrain features begin at x = 2 m."""

BENCH_SCENARIOS = ("flat_cruise", "ripples", "curbs", "push")


def _stand() -> Segment:
    return Segment(1.0, settle=0.0, label="stand")


def _run_s(course_end: float, vx: float) -> float:
    return max(6.0, (course_end - 1.0) / max(vx, 0.1) + 2.0)


def _env(env_id: str, title: str, summary: str, terrain: Terrain, trial: Trial,
         course_end: float | None) -> tuple[EnvSpec, Trial]:
    env = EnvSpec(env_id, title, summary, terrain, [trial], course_end=course_end, half_width=HW,
                  group="bench", since="bench")
    return env, trial


def flat_cruise() -> tuple[EnvSpec, Trial]:
    trial = Trial("cruise", [_stand(), Segment(8.0, vx=2.0, settle=1.0, label="cmd")])
    return _env("bench_flat_cruise", "Flat cruise 2 m/s", "flat ground, 2 m/s for 8 s",
                Terrain(plane_friction=NOMINAL_GROUND), trial, None)


def ripples() -> tuple[EnvSpec, Trial]:
    amp, wavelength, end = 0.04, 0.9, 24.0
    xs = np.linspace(X0, end, int((end - X0) / 0.05) + 1)
    ramp = np.clip((xs - X0) / 2.0, 0.0, 1.0)                       # ripples fade in over 2 m
    zs = 0.5 * amp * (1.0 - np.cos(2.0 * math.pi * (xs - X0) / wavelength)) * ramp
    hf = profile_hfield(xs, zs, HW)
    hf.friction = NOMINAL_GROUND
    terrain = Terrain(hfields=[hf], plane_z=-0.003, plane_friction=NOMINAL_GROUND)
    trial = Trial("ripples", [_stand(), Segment(_run_s(end, 1.0), vx=1.0, label="cmd")])
    return _env("bench_ripples", "Ripples 4 cm", "sinusoidal ripples, 4 cm amplitude, 0.9 m wavelength",
                terrain, trial, end)


def curbs() -> tuple[EnvSpec, Trial]:
    h, boxes, x = 0.08, [], X0
    for _ in range(5):
        boxes.append(Box(x, x + 1.5, -HW, HW, top=h, friction=NOMINAL_GROUND))
        x += 3.0
    trial = Trial("curbs", [_stand(), Segment(_run_s(x, 1.0), vx=1.0, label="cmd")])
    return _env("bench_curbs", "Curbs 8 cm", "five 8 cm full-width curbs", Terrain(boxes=boxes, plane_friction=NOMINAL_GROUND),
                trial, x)


def push() -> tuple[EnvSpec, Trial]:
    pushes = [Push((0.0, sign, 0.0), t=t, dv=1.0, label=f"lat{i}")
              for i, (t, sign) in enumerate([(5.0, 1.0), (9.0, -1.0), (13.0, 1.0)])]
    trial = Trial("push", [_stand(), Segment(16.0, vx=1.0, label="cmd")], pushes=pushes)
    return _env("bench_push", "Lateral pushes", "three alternating 1.0 m/s sideways kicks while cruising",
                Terrain(plane_friction=NOMINAL_GROUND), trial, None)


SCENARIO_BUILDERS = {"flat_cruise": flat_cruise, "ripples": ripples, "curbs": curbs, "push": push}

# ----------------------------------------------------------------------
# presets
# ----------------------------------------------------------------------
SCENARIOS_QUICK = ("flat_cruise", "ripples")
"""~2 scenarios, about 10 min with 4 workers (30 factors): a fast health check."""
SCENARIOS_DEFAULT = ("flat_cruise", "ripples", "push", "rough_10cm", "steps_10cm", "slopes_15deg")
"""Default: flat, ripples, pushes, plus three original courses (rough ground, stairs, slopes)."""
SCENARIOS_CORE = BENCH_SCENARIOS + ("rough_5cm", "rough_10cm", "steps_10cm", "slopes_15deg",
                                    "push_recovery", "low_friction", "flat_tracking", "mixed_course")
"""The four built-in scenarios plus eight single-trial original environments."""
SCENARIOS_BENCH = BENCH_SCENARIOS
SCENARIOS_FULL = BENCH_SCENARIOS + tuple(ENV_IDS)
"""Everything: the four built-in scenarios and every original environment (very long)."""
PRESETS = {"quick": SCENARIOS_QUICK, "default": SCENARIOS_DEFAULT, "core": SCENARIOS_CORE,
           "bench": SCENARIOS_BENCH, "full": SCENARIOS_FULL}

DEFAULT_MAX_TRIALS = 3
"""Environments made of many trials (cmd_sweep_flat: 41, terrain_sweep_*: 17, ...) are sampled."""


def _is_dash(env_id: str) -> bool:
    return get_env(env_id).dash is not None


def _pick_trials(n: int, max_trials: int) -> list[int]:
    """Evenly spaced trial indices including the first and the last (all if ``max_trials`` <= 0)."""
    if max_trials <= 0 or n <= max_trials:
        return list(range(n))
    if max_trials == 1:
        return [0]
    return sorted({int(round(i * (n - 1) / (max_trials - 1))) for i in range(max_trials)})


def expand_scenarios(names, max_trials: int = DEFAULT_MAX_TRIALS,
                     include_dash: bool = False) -> tuple[list[str], dict]:
    """Turn preset names / environment ids / ``env:trial`` into concrete scenario keys.

    A key is a built-in scenario name, ``env_id`` (single-trial environment) or ``env_id:trial_name``.
    Dash environments (about 107 s each) are left out of presets unless ``include_dash``; an environment
    you name yourself is always kept. Returns ``(keys, notes)``; ``notes`` maps environment ids to what
    was sampled.
    """
    if isinstance(names, str):
        names = [n.strip() for n in names.split(",") if n.strip()]
    keys: list[str] = []
    notes: dict[str, str] = {}

    def add(name: str, from_preset: bool) -> None:
        if name in PRESETS:
            for n in PRESETS[name]:
                add(n, True)
            return
        if name in SCENARIO_BUILDERS:
            if name not in keys:
                keys.append(name)
            return
        env_id, _, tname = name.partition(":")
        if env_id not in ENV_IDS:
            raise ValueError(
                f"unknown scenario {name!r}. Use a preset ({', '.join(PRESETS)}), a built-in scenario "
                f"({', '.join(SCENARIO_BUILDERS)}), an original environment id (see `envsuite list`) "
                f"or env_id:trial_name.")
        env = get_env(env_id)
        if from_preset and not include_dash and env.dash is not None:
            notes[env_id] = "skipped (dash, ~107 s per trial; use --include-dash)"
            return
        names_t = [t.name for t in env.trials]
        if tname:
            if tname not in names_t:
                raise ValueError(f"{env_id} has no trial {tname!r}; trials: {', '.join(names_t)}")
            picked = [names_t.index(tname)]
        else:
            picked = _pick_trials(len(names_t), max_trials)
        if len(picked) < len(names_t) and not tname:
            notes[env_id] = f"sampled {len(picked)} of {len(names_t)} trials"
        for i in picked:
            k = env_id if len(names_t) == 1 else f"{env_id}:{names_t[i]}"
            if k not in keys:
                keys.append(k)

    for n in names:
        add(n, False)
    if not keys:
        raise ValueError("no scenarios selected")
    return keys, notes


def default_limits(profile=None) -> CommandLimits:
    from .suites import resolve_command_limits
    return resolve_command_limits(None, None, None, profile=profile)


def build_scenario(key: str, cmd_limits: CommandLimits | None = None, mrs: float | None = None):
    """``(env, trial)`` for a scenario key, with fractional commands converted to m/s.

    ``rc`` environments: fractions of ``cmd_limits`` (vx_max, vy_max, wz_max). ``mrs`` environments
    (dash, turn_at_speed): forward commands are fractions of ``mrs``; without one, ``cmd_limits.vx_max``
    is used (the same fallback the evaluation API uses when no top speed was measured).
    """
    if key in SCENARIO_BUILDERS:
        return SCENARIO_BUILDERS[key]()
    env_id, _, tname = key.partition(":")
    env = get_env(env_id)
    trial = next((t for t in env.trials if t.name == tname), None) if tname else env.trials[0]
    if trial is None:
        raise ValueError(f"{env_id} has no trial {tname!r}")
    limits = cmd_limits or default_limits()
    if env.command_mode == "mrs" and mrs is None:
        mrs = limits.vx_max
    return env, resolve_trial(env, trial, limits.scale(), mrs=mrs)
