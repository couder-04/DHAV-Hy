"""Accepted-episode quotas outside the difficulty budget (D68)."""

import math
from collections.abc import Mapping

import numpy as np

from deep.s0.parameters import DELAY_PARAMETER_NAMES
from deep.s0.physics import world_feasibility_checks

AXIS_PARAMETERS = {
    "grip": ("mu",),
    "motor": ("kt", "voltage"),
    "slope": ("slope_deg",),
    "payload": ("payload_kg",),
    "delays": DELAY_PARAMETER_NAMES,
}


def draw_quotas(
    shares: Mapping[str, float], world_count: int, rng: np.random.Generator
) -> dict[str, np.ndarray]:
    """Assign at least ceil(share × world_count) accepted slots to each axis."""
    quotas = {}
    for axis, share in shares.items():
        if axis not in AXIS_PARAMETERS or not math.isfinite(share) or not 0 < share <= 1:
            raise ValueError(f"invalid guaranteed share {axis!r}: {share}")
        selected = np.zeros(world_count, bool)
        selected[rng.permutation(world_count)[: math.ceil(share * world_count)]] = True
        for name in AXIS_PARAMETERS[axis]:
            quotas[name] = selected
    return quotas


def grip_partner(
    parameters: dict[str, float], grip_bounds: tuple[float, float]
) -> dict[str, float] | None:
    """Return a feasible same-seed alternate coefficient within the sampler's bounds."""
    minimum, maximum = grip_bounds
    grip = parameters["mu"]
    for alternative in (math.sqrt(grip * maximum), math.sqrt(grip * minimum)):
        if alternative == grip:
            continue
        partner = {**parameters, "mu": alternative}
        if all(world_feasibility_checks(partner).values()):
            return partner
    return None
