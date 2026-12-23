"""Draw episode plans from the S0 feasible set and the D101 duration distribution."""

import numpy as np
import torch
from torch import Tensor

from deep.s0.parameters import DERIVED_COLUMN_NAMES, WORLD_PARAMETER_NAMES
from deep.s0.sampler import worlds_to_matrix
from deep.s4.env.robot_environment import EpisodePlan
from deep.s4.worlds.episodes import EPISODE_LENGTH_SHARES, EPISODE_LENGTHS_S
from deep.s4.worlds.sampler import S4WorldSampler
from deep.s4.worlds.terrain import TerrainPool

WORLD_COLUMNS = (*WORLD_PARAMETER_NAMES, *DERIVED_COLUMN_NAMES, "grip_split_ratio")
WORLD_INDEX = {name: index for index, name in enumerate(WORLD_COLUMNS)}


class FeasibleEpisodePlanner:
    """Keep one seeded feasible world pool on device and draw episodes with replacement."""

    def __init__(
        self,
        sampler: S4WorldSampler,
        pool_size: int,
        seed: int,
        device: str,
        robot_mass_kg: float = 0.0,
    ) -> None:
        if pool_size < 1:
            raise ValueError("world pool size must be positive")
        worlds, _ = sampler.draw_with_rejections(pool_size, seed=seed)
        values, _ = worlds_to_matrix(worlds)
        values = np.column_stack((values, [world["grip_split_ratio"] for world in worlds]))
        self.terrain_geometry = sampler.s4_config.terrain_geometry
        self.terrain = TerrainPool.from_worlds(worlds) if self.terrain_geometry else None
        world_top_speed_m_s = sampler.s4_config.world_top_speed_m_s
        if world_top_speed_m_s is not None:
            voltage_factor = values[:, WORLD_INDEX["voltage"]]
            torque_constant_factor = values[:, WORLD_INDEX["kt"]]
            # The plan and the critic's world columns share the same S4 speed limit.
            values[:, WORLD_INDEX["v_max"]] = world_top_speed_m_s * np.minimum(
                1.0, voltage_factor / torque_constant_factor
            )
        self.pool = torch.as_tensor(values, dtype=torch.float32, device=device)
        self.generator = torch.Generator(device=device).manual_seed(seed)
        self.robot_mass_kg = robot_mass_kg
        self.lengths_s = self.pool.new_tensor(EPISODE_LENGTHS_S)
        self.length_cutoffs = self.pool.new_tensor(EPISODE_LENGTH_SHARES).cumsum(0)[:-1]
        self.hard_settings = self.pool[:, WORLD_INDEX["k_hard"]]
        # A training curriculum opens S0 worlds up to this many hard settings; None = all.
        self.max_hard_settings: int | None = None
        # Share of robots that still draw from the whole pool while the curriculum filters it,
        # so PPO keeps practising the hard worlds the DAgger student already handles.
        self.full_pool_share = 0.0

    @property
    def pool_max_hard(self) -> int:
        """Largest number of hard settings any pool world combines."""
        return int(self.hard_settings.max().item())

    def _draw_indices_with_mask(self, count: int) -> tuple[Tensor, Tensor | None]:
        """Draw pool rows with replacement and track which draws came from the full pool."""
        device = self.pool.device
        anywhere = torch.randint(
            self.pool.shape[0], (count,), generator=self.generator, device=device
        )
        rows = None
        if self.max_hard_settings is not None:
            rows = (self.hard_settings <= self.max_hard_settings).nonzero().squeeze(1)
        if rows is None or rows.numel() == 0:  # nothing filtered, or no world that easy
            if self.full_pool_share <= 0.0:
                return anywhere, None
            is_full_pool = (
                torch.rand(count, generator=self.generator, device=device) < self.full_pool_share
            )
            return anywhere, is_full_pool
        picks = rows.index_select(
            0, torch.randint(rows.numel(), (count,), generator=self.generator, device=device)
        )
        if self.full_pool_share <= 0.0:
            return picks, torch.zeros(count, dtype=torch.bool, device=device)
        is_full_pool = (
            torch.rand(count, generator=self.generator, device=device) < self.full_pool_share
        )
        return torch.where(is_full_pool, anywhere, picks), is_full_pool

    def _draw_indices(self, count: int) -> Tensor:
        """Draw pool rows with replacement, only from worlds the curriculum has opened."""
        return self._draw_indices_with_mask(count)[0]

    def __call__(self, count: int) -> EpisodePlan:
        """Return a float32 plan for `count` robots on the simulator device."""
        indices, is_full_pool = self._draw_indices_with_mask(count)
        worlds = self.pool.index_select(0, indices)
        length_draw = torch.rand(count, generator=self.generator, device=self.pool.device)
        lengths = torch.bucketize(length_draw, self.length_cutoffs, right=True)
        return EpisodePlan(
            worlds,
            self.lengths_s.index_select(0, lengths),
            worlds[:, WORLD_INDEX["v_max"]],
            self.robot_mass_kg * world_column(worlds, "link_mass")
            + world_column(worlds, "payload_kg"),
            terrain_indices=indices if self.terrain_geometry else None,
            is_full_pool=is_full_pool,
        )


def world_column(values: Tensor, name: str) -> Tensor:
    """Return float (num_envs,) world values in the named S0 or S4 column."""
    return values[:, WORLD_INDEX[name]]
