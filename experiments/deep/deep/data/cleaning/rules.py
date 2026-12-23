"""Compute expected world labels, cuts, and correlation checks."""

from collections.abc import Mapping
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.stats import rankdata

from deep.data.collection.sensor_wrapper import timing_on
from deep.data.episodes import first_bad
from deep.s0.physics import surface_properties
from deep.s2 import targets

PREFIX = 50  # N3: ticks in a prefix fingerprint (1 s)


CLOCK_TOL_S = 1e-3  # clocks within 1 ms


POLICY_DT = 0.02  # nominal period; tick_s = POLICY_DT (1 + loop_rate) when the part json has none


SIGN_MIN_N = 10  # L2.6: fewer episodes with variation -> warn (insufficient)


COVER_MIN_OFF = 200  # L2.7: empty u-space bins FAIL only with at least this many off-nominal worlds


CONSTANTS = [
    "grip",
    "payload",
    "payload_z",
    "motor",
    "rolling",
    "stickiness",
    "air_drag",
    "cmd_delay_ms",
    "obs_delay_ms",
    "tick_s",
    "battery_r",
    "sinkage",
    "bus_sag",
]


SIGNS = {  # L2.6: (name, x from the world, y from the episode rows, expected sign of Spearman rho)
    "payload -> knee use": ("payload_kg", "knee_use", +1),
    "grip -> slip rate": ("surf_mu", "slip_rate", -1),
    "motor -> saturated share": ("motor", "sat_share", -1),
}


def check_status(is_pass: bool | np.bool_, has_warning: bool | np.bool_ = False) -> str:
    """Return the persisted pass, warn, or FAIL string."""
    return "pass" if is_pass and not has_warning else ("warn" if is_pass else "FAIL")


def episode_cut(truth: NDArray) -> tuple[int, bool, bool]:
    """Return the cut tick, blow-up flag, and fall flag for one episode."""
    first_bad_tick, is_fall = first_bad(truth)
    return (
        (len(truth) if first_bad_tick is None else first_bad_tick),
        first_bad_tick is not None and not is_fall,
        first_bad_tick is not None and is_fall,
    )


def effective_world(
    world_parameters: Mapping[str, float], settings: Mapping[str, object] | None
) -> dict[str, float]:
    """Return the episode world values with the folder's delay setting."""
    return timing_on(
        world_parameters, is_delay_always_enabled=bool((settings or {}).get("delays_always"))
    )


def expected_surface(world: Mapping[str, float]) -> dict[str, float]:
    """Use recorded surface values or reconstruct them from world parameters."""
    if all(
        name in world and np.isfinite(world[name])
        for name in ("surf_mu", "surf_c_r", "surf_stick_n")
    ):
        return dict(mu=world["surf_mu"], c_r=world["surf_c_r"], stick_n=world["surf_stick_n"])
    surface = surface_properties(world)
    return dict(mu=surface["mu"], c_r=surface["c_r"], stick_n=surface["stick_n"])


def world_rules(
    world: Mapping[str, float], timed_world: Mapping[str, float], period_s: float
) -> dict[str, float]:
    """Compute the expected world-fixed labels for L2.2 from the collect world row."""
    surface = expected_surface(world)
    delay_ticks = int(round(timed_world["obs_delay_ms"] / 1000 / period_s))
    return {
        "payload": world["payload_kg"],
        "payload_z": world["payload_z"] if world["payload_kg"] > 0 else 0.0,
        "motor": world["kt"] * world["voltage"],
        "battery_r": world["battery_r"],
        "air_drag": world["air_cda"],
        "rolling": surface["c_r"],
        "stickiness": surface["stick_n"],
        "tick_s": period_s,
        "cmd_delay_ms": timed_world["cmd_delay_ms"] + timed_world["jitter_ms"] / 2,
        "obs_delay_ms": 1000 * delay_ticks * period_s,
    }


def truth_tolerance(values: float) -> np.float64:
    """Return the numerical tolerance for a float32 truth value."""
    return 1e-5 * np.maximum(1.0, np.abs(values)) + 1e-6  # float32 storage


def grip_error(truth: NDArray, world: Mapping[str, float]) -> tuple[float, float]:
    """Measure deviation from the base or patch friction, starting at base friction."""
    surface_friction = expected_surface(world)["mu"]
    grip_values = truth[:, targets.RECORDED_COLUMN_BY_NAME["grip"]].astype(np.float64)
    allowed = np.array(
        [surface_friction]
        + (
            [
                surface_friction * (1 + world["patch_depth"]),
                surface_friction * (1 - world["patch_depth"]),
            ]
            if world["patch_count"] > 0
            else []
        )
    )
    errors = np.min(np.abs(grip_values[:, None] - allowed[None]), 1)
    errors[0] = abs(grip_values[0] - surface_friction)
    return float(np.nanmax(errors)) if len(errors) else 0.0, surface_friction


def _spearman(values: ArrayLike, outcomes: ArrayLike) -> tuple[float | None, int]:
    values, outcomes = np.asarray(values, np.float64), np.asarray(outcomes, np.float64)
    is_pass = np.isfinite(values) & np.isfinite(outcomes)
    values, outcomes = values[is_pass], outcomes[is_pass]
    if len(values) < 3 or np.ptp(values) == 0 or np.ptp(outcomes) == 0:
        return None, int(len(values))
    return float(np.corrcoef(rankdata(values), rankdata(outcomes))[0, 1]), int(len(values))


def sign_check(values: ArrayLike, outcomes: ArrayLike, expected_sign: int) -> dict[str, Any]:
    """Check whether an episode-level Spearman correlation has the expected sign.

    Warn when the magnitude of rho times sqrt(n - 1) is below two or the
    sample has too few varying episodes.
    """
    rho, episode_count = _spearman(values, outcomes)
    if rho is None or episode_count < SIGN_MIN_N:
        return dict(
            status="warn",
            rho=rho,
            n=episode_count,
            expected=expected_sign,
            note="insufficient variation",
        )
    score = rho * np.sqrt(episode_count - 1)
    return dict(
        status=check_status(np.sign(rho) == expected_sign, abs(score) < 2),
        rho=rho,
        n=episode_count,
        z=float(score),
        expected=expected_sign,
    )
