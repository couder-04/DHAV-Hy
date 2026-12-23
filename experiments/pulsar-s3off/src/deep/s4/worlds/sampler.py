"""Draw S4 training worlds: uniform over the feasible set F, reusing the S0 sampler (M1.7).

The S0 sampler already gives the design's draw shape: 20 % nominal per axis, log-uniform for
ratios (grip, gains), uniform otherwise, patches and mid-run ground changes, slopes to +-25 deg,
payload -1..20 kg with centre-of-mass offsets x, y +-0.10 m and z -0.03..0.21 m (covering the
organisers' 10 kg at +5, +5, +10 cm). Rejecting infeasible candidates leaves draws uniform
over F. S4 adds a left-right grip split (D102) and records every rejected candidate.
"""

import math
from dataclasses import dataclass, field

import numpy as np

from deep.s0.parameters import WORLD_PARAMETERS_BY_NAME
from deep.s0.physics import world_feasibility_checks
from deep.s0.sampler import World, WorldSampler, WorldSamplerConfig

GRIP_SPLIT_CHECK = "split_grip_holds"


@dataclass(frozen=True, kw_only=True)
class S4WorldConfig:
    """S4 additions to the S0 world draw.

    Attributes
    ----------
    grip_split_share : float
        Share of worlds whose left and right wheels see different grip. Required.
    grip_split_ratio_range : tuple[float, float]
        Range of mu_right / mu_left, drawn log-uniform (D102 draft 0.5-2). Required.
    base : WorldSamplerConfig
        The S0 sampler settings (defaults: 20 % nominal, independent axes).
    world_top_speed_m_s : float or None
        Nominal speed limit for S4 episode plans, scaled by the world's
        voltage and torque constant factors. None uses the S0 speed column.
    """

    grip_split_share: float
    grip_split_ratio_range: tuple[float, float]
    base: WorldSamplerConfig = field(default_factory=WorldSamplerConfig)
    use_s4_single_draw: bool = True
    terrain_geometry: bool = False
    world_top_speed_m_s: float | None = None

    def __post_init__(self) -> None:
        """Require a positive, finite nominal speed when configured."""
        speed_m_s = self.world_top_speed_m_s
        if speed_m_s is not None and (not math.isfinite(speed_m_s) or speed_m_s <= 0):
            raise ValueError("world_top_speed_m_s must be positive and finite")


def split_grip(mu: float, ratio: float) -> tuple[float, float]:
    """Return (mu_left, mu_right) with mu_right / mu_left = ratio and geometric mean mu."""
    root = math.sqrt(ratio)
    return mu / root, mu * root


def s4_feasibility_checks(parameters: dict[str, float]) -> dict[str, bool]:
    """Return the S0 checks plus the split check (both sides in range, weaker side holds)."""
    checks = {name: bool(passed) for name, passed in world_feasibility_checks(parameters).items()}
    mu_left, mu_right = split_grip(parameters["mu"], parameters.get("grip_split_ratio", 1.0))
    mu_parameter = WORLD_PARAMETERS_BY_NAME["mu"]
    is_in_range = all(
        mu_parameter.lower_bound <= side_mu <= mu_parameter.upper_bound
        for side_mu in (mu_left, mu_right)
    )
    weaker_side = {**parameters, "mu": min(mu_left, mu_right)}
    holds = all(world_feasibility_checks(weaker_side).values())
    checks[GRIP_SPLIT_CHECK] = is_in_range and bool(holds)
    return checks


class S4WorldSampler(WorldSampler):
    """S0 candidates plus a grip split, accepted only inside F."""

    def __init__(self, config: S4WorldConfig) -> None:
        super().__init__(config.base)
        self.s4_config = config

    def draw(self, seed: int = 0) -> World:
        """Draw one world, optionally using the S4 feasibility and grip split."""
        if self.s4_config.use_s4_single_draw:
            return self.draw_with_rejections(1, seed=seed)[0][0]
        return super().draw(seed)

    def _add_grip_split(self, parameters: dict[str, float], rng: np.random.Generator) -> None:
        ratio = 1.0
        if rng.random() < self.s4_config.grip_split_share:
            low, high = self.s4_config.grip_split_ratio_range
            ratio = float(np.exp(rng.uniform(np.log(low), np.log(high))))
        parameters["grip_split_ratio"] = ratio

    def draw_with_rejections(
        self, world_count: int, *, seed: int
    ) -> tuple[list[World], list[dict[str, float]]]:
        """Return ``world_count`` feasible worlds and every rejected candidate, in draw order."""
        rng = np.random.default_rng(seed)
        # No guaranteed-share axes (D68 option of the S0 sampler) in S4 draws: empty axis values.
        candidates = self._candidates(seed, rng, {})
        worlds: list[World] = []
        rejected: list[dict[str, float]] = []
        while len(worlds) < world_count:
            if len(rejected) > self.config.max_tries_per_world * world_count:
                raise RuntimeError(f"rejection too high: {len(worlds)} of {world_count} kept")
            parameters = next(candidates)
            self._add_grip_split(parameters, rng)
            if all(s4_feasibility_checks(parameters).values()):
                parameters["driver"] = float(WORLD_PARAMETERS_BY_NAME["driver"].nominal_value)
                parameters["seed"] = int(rng.integers(0, self.config.episode_seed_upper_bound))
                worlds.append(World.from_parameters(parameters))
            else:
                rejected.append(parameters)
        return worlds, rejected
