"""CPU sampling checks for D68."""

import math
import traceback

import numpy as np

from deep.s0.parameters import WORLD_PARAMETERS_BY_NAME
from deep.s0.sampler import WorldSampler, WorldSamplerConfig
from deep.s0.share_axes import AXIS_PARAMETERS


def guaranteed_shares():
    """Count varied slots and verify that matched pairs share every non-grip parameter."""
    world_count = 10_000
    share = 0.5
    sampler = WorldSampler(
        WorldSamplerConfig(
            difficulty_budget=16,
            guaranteed_axis_shares=dict.fromkeys(AXIS_PARAMETERS, share),
            matched_grip_pairs=4,
            patch_changes=2,
        )
    )
    worlds, _ = sampler.draw_many(world_count, seed=482)
    tolerance = 3 * math.sqrt(world_count * share * (1 - share))
    counts = {}
    for axis, members in AXIS_PARAMETERS.items():
        count = sum(
            any(world[name] != WORLD_PARAMETERS_BY_NAME[name].nominal_value for name in members)
            for world in worlds
        )
        assert world_count * share <= count <= world_count * share + tolerance, (axis, count)
        counts[axis] = count
    for first, second in zip(worlds[:8:2], worlds[1:8:2], strict=True):
        assert first["mu"] != second["mu"]
        assert all(first[name] == second[name] for name in first if name != "mu")
    assert np.all([world["patch_count"] == 2 for world in worlds])
    return str(counts)


def run():
    """Run the CPU sampling checks."""
    try:
        detail = guaranteed_shares()
    except Exception:
        return [("guaranteed_shares", "FAIL", traceback.format_exc())]
    return [("guaranteed_shares", "pass", detail)]
