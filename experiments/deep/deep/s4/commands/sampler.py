"""Draw joystick commands per robot: speed bands, reverse, standstill, sideways, turn, pose.

Forward speeds: a D77 band by `band_weights` among bands the growing region has opened, then
uniform inside the band (cut at the region top), then clipped to v_max(w) if configured.
Reverse and standstill do not depend on the world, so they also occur on slopes. Pose
commands are drawn on top of any velocity command ("also while moving", D88).
"""

from dataclasses import dataclass

import torch
from torch import Tensor

from deep.s4.commands.bands import (
    SPEED_BAND_COUNT,
    SPEED_BAND_LOWER_EDGES_M_S,
    band_bounds_m_s,
    speed_band_index,
)
from deep.s4.commands.config import COMMAND_KINDS, CommandConfig


@dataclass(frozen=True)
class CommandDraw:
    """One draw for every robot.

    Attributes
    ----------
    velocity_commands : Tensor
        float32 (num_envs, 3): vx, vy (m/s), wz (rad/s).
    pose_commands : Tensor
        float32 (num_envs, 3): height offset (m), pitch, roll (rad).
    speed_band_index : Tensor
        int64 (num_envs,): D77 band of |vx|.
    uses_heading_driver : Tensor
        bool (num_envs,): wz is set each tick by the heading driver of R7 instead.
    """

    velocity_commands: Tensor
    pose_commands: Tensor
    speed_band_index: Tensor
    uses_heading_driver: Tensor


class JoystickCommandSampler:
    """Seeded command draws for a batch of robots."""

    def __init__(self, config: CommandConfig, *, seed: int) -> None:
        self.config = config
        self.generator = torch.Generator().manual_seed(seed)

    def _uniform(self, count: int, lower: float, upper: float) -> Tensor:
        return lower + (upper - lower) * torch.rand(count, generator=self.generator)

    def _forward_speeds(self, count: int, region_top_m_s: float) -> Tensor:
        """Draw float32 (count,) forward speeds by band, inside the opened region."""
        top_m_s = min(region_top_m_s, self.config.top_speed_m_s)
        weights = torch.tensor(self.config.band_weights, dtype=torch.float64)
        is_open = torch.tensor(SPEED_BAND_LOWER_EDGES_M_S, dtype=torch.float64) < top_m_s
        weights = weights * is_open
        if float(weights.sum()) <= 0:
            raise ValueError("no forward band with weight is open in the current region")
        bands = torch.multinomial(weights, count, replacement=True, generator=self.generator)
        speeds_m_s = torch.empty(count)
        for band_index in range(SPEED_BAND_COUNT):
            is_band = bands == band_index
            lower_m_s, upper_m_s = band_bounds_m_s(band_index, self.config.top_speed_m_s)
            speeds_m_s[is_band] = self._uniform(
                int(is_band.sum()), lower_m_s, min(upper_m_s, top_m_s)
            )
        return speeds_m_s

    def _kinds(self, count: int) -> Tensor:
        shares = torch.tensor([self.config.kind_shares[kind] for kind in COMMAND_KINDS])
        return torch.multinomial(shares, count, replacement=True, generator=self.generator)

    def _optional(self, count: int, share: float, limit: float) -> Tensor:
        """Draw +-limit uniformly with probability ``share``, else exactly 0."""
        is_drawn = torch.rand(count, generator=self.generator) < share
        return torch.where(is_drawn, self._uniform(count, -limit, limit), 0.0)

    def _pose(self, count: int) -> Tensor:
        config = self.config
        stretch = 1.0 + config.pose_margin_fraction
        low_m, high_m = config.pose_height_range_m
        is_drawn = torch.rand(count, generator=self.generator) < config.pose_share
        pose = torch.stack(
            (
                self._uniform(count, low_m * stretch, high_m * stretch),
                self._uniform(count, -1.0, 1.0) * config.pose_pitch_limit_rad * stretch,
                self._uniform(count, -1.0, 1.0) * config.pose_roll_limit_rad * stretch,
            ),
            dim=1,
        )
        return pose * is_drawn.unsqueeze(1)

    def draw(self, max_speed_m_s: Tensor, region_top_m_s: float) -> CommandDraw:
        """Draw commands for robots whose worlds allow float32 (num_envs,) v_max(w) (m/s)."""
        count, config = max_speed_m_s.shape[0], self.config
        forward_m_s = self._forward_speeds(count, region_top_m_s)
        if config.is_capped_by_world:
            forward_m_s = torch.minimum(forward_m_s, max_speed_m_s.float())
        reverse_m_s = self._uniform(count, *config.reverse_range_m_s)
        kinds = self._kinds(count)
        speed_m_s = torch.where(kinds == 0, forward_m_s, torch.where(kinds == 1, reverse_m_s, 0.0))
        is_standing = kinds == 2
        sideways_m_s = self._optional(count, config.sideways_share, config.sideways_limit_m_s)
        turn_rad_s = self._optional(count, config.turn_share, config.turn_limit_rad_s)
        velocity = torch.stack((speed_m_s, sideways_m_s, turn_rad_s), dim=1)
        velocity[is_standing] = 0.0
        uses_driver = torch.rand(count, generator=self.generator) < config.heading_driver_share
        return CommandDraw(velocity, self._pose(count), speed_band_index(speed_m_s), uses_driver)

    def draw_interval_s(self, count: int) -> Tensor:
        """Draw float32 (count,) times until the next command change (s)."""
        return self._uniform(count, *self.config.resample_interval_s)


def heading_driver_turn_rate(heading_error_rad: Tensor, gain_per_s: float) -> Tensor:
    """R7 driver form: c_z = gain (psi_target - psi), float (num_envs,) rad/s."""
    return gain_per_s * heading_error_rad
