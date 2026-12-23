"""Sample feasible worlds and serialize them in the collection format."""

from collections.abc import Iterable, Iterator, Mapping
from dataclasses import asdict, dataclass, field
from types import MappingProxyType
from typing import Any, Self, TypedDict

import numpy as np
from numpy.random import Generator
from numpy.typing import NDArray
from scipy.stats import poisson, qmc

from deep.s0.parameters import (
    DELAY_PARAMETER_NAMES,
    DERIVED_COLUMN_NAMES,
    DIFFICULTY_SWITCH_NAMES,
    SOBOL_PARAMETERS,
    WORLD_PARAMETER_NAMES,
    WORLD_PARAMETERS_BY_NAME,
    WorldParameter,
)
from deep.s0.physics import (
    count_hard_settings,
    max_speed_m_s,
    surface_properties,
    world_feasibility_checks,
)
from deep.s0.share_axes import AXIS_PARAMETERS, draw_quotas, grip_partner


@dataclass(frozen=True)
class WorldSamplerConfig:
    """Configure nominal shares, difficulty, and the seeded draw streams.

    A positive difficulty budget draws a uniform count of non-nominal
    settings up to that budget. Always-drawn delays stay outside the pool.
    With a zero budget, parameters and switches use independent shares.
    """

    nominal_share: float = 0.2
    driver_count: int = 1
    probe_share: float = 0.0
    soil_share: float = 0.5
    errors_share: float = 0.5
    drop_share: float = 0.5
    max_tries_per_world: int = 50
    difficulty_budget: int = 0
    always_draw_delays: bool = False
    zero_payload_share: float = 0.2
    push_count_mean: float = 2.0
    sobol_block_size: int = 1024  # A power of two keeps the Sobol sequence balanced.
    episode_seed_upper_bound: int = 2**31 - 1  # Exclusive.
    patch_changes: int | None = None
    guaranteed_axis_shares: Mapping[str, float] | None = None
    matched_grip_pairs: int = 0

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-compatible copy of the sampler settings."""
        settings = asdict(self)
        if self.patch_changes is None:
            del settings["patch_changes"]
        if self.guaranteed_axis_shares is None:
            del settings["guaranteed_axis_shares"]
        if not self.matched_grip_pairs:
            del settings["matched_grip_pairs"]
        return settings

    @classmethod
    def from_dict(cls, settings: Mapping[str, Any]) -> Self:
        """Construct a configuration from JSON-compatible settings."""
        return cls(**settings)


@dataclass(frozen=True, eq=False)
class World(Mapping[str, float]):
    """Store one feasible world's parameters and generated episode seed.

    The values are kept as a tuple of (name, value) pairs so that a World pickles, copies and
    passes through `dataclasses.asdict` like any plain frozen dataclass.
    """

    parameter_items: tuple[tuple[str, float], ...]
    _values_by_name: dict[str, float] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        """Build the name lookup once from the stored pairs."""
        object.__setattr__(self, "_values_by_name", dict(self.parameter_items))

    @classmethod
    def from_parameters(cls, parameters: Mapping[str, float]) -> Self:
        """Take a snapshot of `parameters`, keeping their draw order."""
        return cls(tuple(parameters.items()))

    @property
    def parameters(self) -> Mapping[str, float]:
        """Read-only view of the values by name, in draw order."""
        return MappingProxyType(self._values_by_name)

    def __eq__(self, other: object) -> bool:
        """Two worlds are equal when they hold the same values, whatever their order."""
        if not isinstance(other, World):
            return NotImplemented
        return self._values_by_name == other._values_by_name

    def __hash__(self) -> int:
        """Hash parameter values independently of their insertion order."""
        return hash(frozenset(self.parameter_items))

    def __getitem__(self, name: str) -> float:
        """Look up a value by its persisted name."""
        return self._values_by_name[name]

    def __iter__(self) -> Iterator[str]:
        """Iterate over parameter names in draw order."""
        return iter(self._values_by_name)

    def __len__(self) -> int:
        """Return the number of recorded fields."""
        return len(self._values_by_name)

    def to_dict(self) -> dict[str, float]:
        """Return a writable copy using the persisted parameter names."""
        return dict(self._values_by_name)

    def to_matrix(self) -> tuple[NDArray[np.float64], list[str]]:
        """Return a float64 matrix of shape (1, column_count) and its names."""
        return worlds_to_matrix((self,))


class WorldSamplingReport(TypedDict):
    """Summarize candidates accepted and rejected in one batch."""

    kept: int
    drawn: int
    rejection_rate: float
    failed_by_check: dict[str, int]
    nominal_share: float


def _matrix_row(world: Mapping[str, float]) -> list[float]:
    surface = surface_properties(world)
    return [world[name] for name in WORLD_PARAMETER_NAMES] + [
        surface["mu"],
        surface["c_r"],
        surface["sink_m"],
        surface["stick_n"],
        surface["turf_m"],
        max_speed_m_s(world),
        world.get("k_hard", float(count_hard_settings(world))),
    ]


def worlds_to_matrix(
    worlds: Iterable[Mapping[str, float]],
) -> tuple[NDArray[np.float64], list[str]]:
    """Build the collection matrix and ordered column names.

    Returns
    -------
    matrix : ndarray
        Sampled and derived world columns as float64, of shape
        (world_count, column_count), or (0,) for empty input.
    column_names : list[str]
        Names in matrix order.
    """
    rows = [_matrix_row(world) for world in worlds]
    return np.asarray(rows, dtype=np.float64), [*WORLD_PARAMETER_NAMES, *DERIVED_COLUMN_NAMES]


class WorldSampler:
    """Draw feasible worlds from seeded Sobol and pseudorandom streams."""

    def __init__(self, config: WorldSamplerConfig | None = None) -> None:
        self.config = WorldSamplerConfig() if config is None else config

    def draw(self, seed: int = 0) -> World:
        """Draw one world, starting fresh streams for the given seed."""
        worlds, _ = self.draw_many(1, seed=seed)
        return worlds[0]

    def draw_many(
        self, world_count: int, *, seed: int = 0
    ) -> tuple[list[World], WorldSamplingReport]:
        """Draw a batch of feasible worlds and report rejection counts.

        Parameters
        ----------
        world_count : int
            Positive number of feasible worlds to draw.
        seed : int
            Seed for both draw streams.

        Returns
        -------
        tuple[list[World], WorldSamplingReport]
            Accepted worlds in draw order and their batch rejection report.

        Raises
        ------
        RuntimeError
            Too many candidates were rejected to fill the batch.
        """
        rng = np.random.default_rng(seed)
        quotas = draw_quotas(self.config.guaranteed_axis_shares or {}, world_count, rng)
        pairs_left = self.config.matched_grip_pairs
        if type(pairs_left) is not int or not 0 <= pairs_left <= world_count // 2:
            raise ValueError("matched_grip_pairs must fit in the requested world count")
        axis_values: dict[str, float] = {}
        candidates = self._candidates(seed, rng, axis_values)
        worlds: list[World] = []
        accepted_count = 0
        failed_by_check: dict[str, int] = {}
        tried = 0
        while len(worlds) < world_count:
            if tried > self.config.max_tries_per_world * world_count:
                raise RuntimeError(
                    f"rejection too high: {len(worlds)} of {world_count} after {tried} draws"
                )
            slot = len(worlds)
            is_pair = pairs_left > 0
            axis_values.clear()
            for name, selected in quotas.items():
                if selected[slot] or (is_pair and selected[slot + 1]):
                    parameter = WORLD_PARAMETERS_BY_NAME[name]
                    value = self._from_unit(parameter, rng.random())
                    while value == parameter.nominal_value:
                        value = self._from_unit(parameter, rng.random())
                    axis_values[name] = value
            parameters = next(candidates)
            tried += 1
            checks = world_feasibility_checks(parameters)
            partner = None
            if is_pair and all(checks.values()):
                grip = WORLD_PARAMETERS_BY_NAME["mu"]
                partner = grip_partner(parameters, (grip.lower_bound, grip.upper_bound))
                if (
                    partner is not None
                    and "mu" in axis_values
                    and partner["mu"] == grip.nominal_value
                ):
                    partner = None
            if all(checks.values()) and (not is_pair or partner is not None):
                # Cycle through drivers only when a candidate is accepted.
                parameters["driver"] = float(accepted_count % self.config.driver_count)
                accepted_count += 1
                parameters["seed"] = int(rng.integers(0, self.config.episode_seed_upper_bound))
                worlds.append(World.from_parameters(parameters))
                if partner is not None:
                    partner.update(driver=parameters["driver"], seed=parameters["seed"])
                    worlds.append(World.from_parameters(partner))
                    pairs_left -= 1
            for name, passed in checks.items():
                failed_by_check[name] = failed_by_check.get(name, 0) + int(not passed)
        return worlds, {
            "kept": world_count,
            "drawn": tried,
            "rejection_rate": 1 - (world_count - self.config.matched_grip_pairs) / tried,
            "failed_by_check": failed_by_check,
            "nominal_share": self.config.nominal_share,
        }

    def _candidates(
        self, seed: int, rng: Generator, axis_values: Mapping[str, float]
    ) -> Iterator[dict[str, float]]:
        sobol = qmc.Sobol(
            d=len(SOBOL_PARAMETERS),
            scramble=True,
            # Keep the original Sobol stream with the pinned SciPy.
            seed=seed,  # pyright: ignore[reportCallIssue]
        )
        delay_names = DELAY_PARAMETER_NAMES if self.config.always_draw_delays else ()
        difficulty_pool = [
            parameter.name
            for parameter in SOBOL_PARAMETERS
            if parameter.name not in delay_names
            and not any(
                parameter.name in names
                for axis, names in AXIS_PARAMETERS.items()
                if axis in (self.config.guaranteed_axis_shares or {})
            )
        ] + list(DIFFICULTY_SWITCH_NAMES)
        switch_shares = {
            "soil_on": self.config.soil_share,
            "errors_on": self.config.errors_share,
            "drop_on": self.config.drop_share,
            "probe_on": self.config.probe_share,
        }
        while True:
            for unit_values in sobol.random(self.config.sobol_block_size):
                if self.config.difficulty_budget > 0:
                    parameters = self._draw_budgeted(unit_values, rng, difficulty_pool, delay_names)
                else:
                    parameters = self._draw_independent(
                        unit_values, rng, switch_shares, delay_names
                    )
                if self.config.patch_changes is not None:
                    self._override_patch_count(parameters, rng, self.config.patch_changes)
                if (
                    parameters["payload_kg"] != 0.0
                    and rng.random() < self.config.zero_payload_share
                ):
                    parameters["payload_kg"] = 0.0
                parameters.update(axis_values)
                yield parameters

    @staticmethod
    def _override_patch_count(
        parameters: dict[str, float], rng: Generator, patch_changes: int
    ) -> None:
        parameters["patch_count"] = float(patch_changes)
        if patch_changes > 0 and parameters["patch_depth"] == 0:
            # A nominal zero depth would hide the requested changes.
            depth = WORLD_PARAMETERS_BY_NAME["patch_depth"]
            parameters["patch_depth"] = depth.upper_bound - rng.random() * (
                depth.upper_bound - depth.lower_bound
            )

    def _draw_budgeted(
        self,
        unit_values: NDArray[np.float64],
        rng: Generator,
        difficulty_pool: list[str],
        delay_names: tuple[str, ...],
    ) -> dict[str, float]:
        hard_count = int(rng.integers(0, self.config.difficulty_budget + 1))
        hard_names: set[str] = set()
        if hard_count:
            selection = rng.choice(
                difficulty_pool, size=min(hard_count, len(difficulty_pool)), replace=False
            )
            hard_names.update(selection.tolist())

        parameters = {}
        for parameter, unit_value in zip(SOBOL_PARAMETERS, unit_values, strict=True):
            is_drawn = parameter.name in hard_names or parameter.name in delay_names
            parameters[parameter.name] = (
                self._from_unit(parameter, unit_value) if is_drawn else parameter.nominal_value
            )
        for name in DIFFICULTY_SWITCH_NAMES:
            parameters[name] = float(name in hard_names)
        parameters["probe_on"] = float(rng.random() < self.config.probe_share)
        parameters["k_hard"] = float(hard_count)
        return parameters

    def _draw_independent(
        self,
        unit_values: NDArray[np.float64],
        rng: Generator,
        switch_shares: dict[str, float],
        delay_names: tuple[str, ...],
    ) -> dict[str, float]:
        parameters = {}
        for parameter, unit_value in zip(SOBOL_PARAMETERS, unit_values, strict=True):
            # Always consume the RNG draw, including for always-drawn delays.
            nominal_draw = rng.random()
            is_drawn = parameter.name in delay_names or nominal_draw >= self.config.nominal_share
            parameters[parameter.name] = (
                self._from_unit(parameter, unit_value) if is_drawn else parameter.nominal_value
            )
        for name, share in switch_shares.items():
            parameters[name] = float(rng.random() < share)
        return parameters

    def _from_unit(self, parameter: WorldParameter, unit_value: np.float64) -> float:
        lower_bound = parameter.lower_bound
        upper_bound = parameter.upper_bound
        distribution = parameter.distribution
        if distribution == "uniform":
            return float(lower_bound + unit_value * (upper_bound - lower_bound))
        if distribution == "loguniform":
            log_lower, log_upper = np.log(lower_bound), np.log(upper_bound)
            return float(np.exp(log_lower + unit_value * (log_upper - log_lower)))
        if distribution == "int":
            return float(
                min(
                    upper_bound,
                    np.floor(lower_bound + unit_value * (upper_bound - lower_bound + 1)),
                )
            )
        if distribution == "poisson":
            push_count = poisson.ppf(unit_value, self.config.push_count_mean)
            return float(min(upper_bound, max(0.0, push_count)))
        raise ValueError(f"Unsupported distribution {distribution!r} for {parameter.name}")
