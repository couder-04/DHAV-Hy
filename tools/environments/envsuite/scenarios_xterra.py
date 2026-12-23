"""xTerra farm scenarios: sim-to-real diagnostics that no suite isolates.

These builders are builtins (``envsuite.scenarios.builtin_env`` finds them and
they sit in ``envsuite.ENV_IDS_XTERRA``), but they belong to no frozen suite:
``farm_real`` and ``farm_speed`` reference them with ``uses:``. They run under
the farm's physics profile (``farm.yaml``: suite v1.2.2), so ``since="farm"``,
as the farm courses have.

* ``hard_stop_flat``   - how fast the robot stops from near top speed on flat
                         ground. ``dash_100m*`` runs a stop too, but its score
                         weights the 100 m time; here the stop is the point.
* ``cross_slope_5deg`` - yaw drift on a mild camber: 40 m at 2 m/s on ground
                         tilted 5 deg across the direction of travel.

Everything reuses ``Segment``, ``_stand`` and ``_cruise`` from
``envsuite.scenarios``; the scores are the default tracking score.
"""

from __future__ import annotations

from .scenarios import EnvSpec, Segment, Trial, _cruise
from .terrain import Terrain, cross_slope_hfield

HARD_STOP_VX = 3.0
"""Cruise speed the hard stop starts from, m/s (near the v1.2.2 wheel top speed)."""
HARD_STOP_S = 4.0
"""Length of the zero-command window after the step, s."""

CROSS_SLOPE_DEG = 5.0
CROSS_SLOPE_END = 40.0
CROSS_SLOPE_HW = 3.0
CROSS_SLOPE_VX = 2.0


def _hard_stop_flat() -> EnvSpec:
    # stand 1 s, ramp 2 s at 1.5 m/s, cruise 4 s at 3.0 m/s: 7 s, then the stop.
    sched = _cruise(HARD_STOP_VX, 7.0, ramp=(1.5,), ramp_seg=2.0)
    # settle=0 so the stop is measured from the command step itself: a robot
    # that stops faster has a smaller vx error over this window.
    sched.append(Segment(HARD_STOP_S, settle=0.0, label="stop"))
    return EnvSpec(
        "hard_stop_flat", "Hard stop from 3 m/s",
        "Flat ground. Stand 1 s, ramp 2 s, cruise 4 s at 3.0 m/s, then a step "
        "command to (0, 0, 0) held for 4 s with no settle window, so the speed "
        "error during the stop is what is scored. Ends on a fall or at 11 s.",
        Terrain(), [Trial("hard_stop", sched)], image_x=2.0, since="farm")


def _cross_slope() -> EnvSpec:
    hw = CROSS_SLOPE_HW
    hf = cross_slope_hfield(-2.0, CROSS_SLOPE_END, hw, CROSS_SLOPE_DEG)
    return EnvSpec(
        "cross_slope_5deg", "Cross slope, 5 deg",
        f"A {CROSS_SLOPE_END:g} m strip tilted {CROSS_SLOPE_DEG:g} deg across the direction "
        "of travel (left side high), the tilt ramping in over 2 m after a flat start "
        f"pad. Cruise command {CROSS_SLOPE_VX:g} m/s straight ahead; yaw and lateral "
        "tracking error show the camber drift. Finish line at the end of the strip.",
        Terrain(hfields=[hf], plane_z=-0.003), [Trial("cruise", _cruise(CROSS_SLOPE_VX, 26.0))],
        course_end=CROSS_SLOPE_END, half_width=hw - 0.5, image_x=4.0, since="farm")


BUILDERS_XTERRA = {
    "hard_stop_flat": _hard_stop_flat,
    "cross_slope_5deg": _cross_slope,
}
