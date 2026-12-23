"""Clock inputs for chunks of a continuous stream."""

from dataclasses import dataclass

import torch
from torch import Tensor

from deep.s2.networks.age import TICK_PERIOD_S, age_seconds


@dataclass(frozen=True)
class ChunkClock:
    """Starting tick and optional recorded clock for a chunk.

    elapsed_s and periods_s are float32 seconds, (tick,) for one clock shared by the batch or
    (episode, tick) for padded stitched batches whose sequences have their own clocks.
    """

    start_tick: int = 0
    elapsed_s: Tensor | None = None
    periods_s: Tensor | None = None
    dropout_mask: Tensor | None = None
    episode_start_ticks: Tensor | None = None

    def times_s(self, channels: Tensor) -> Tensor:
        """Return (tick,) or (episode, tick) float32 seconds for (episode, tick, channel) input."""
        if self.elapsed_s is not None:
            return self.elapsed_s
        if self.episode_start_ticks is not None:
            offsets = torch.ones_like(channels[..., 0], dtype=torch.float32).cumsum(1) - 1
            return (self.episode_start_ticks.unsqueeze(1) + offsets) * TICK_PERIOD_S
        return (
            torch.arange(
                self.start_tick,
                self.start_tick + channels.shape[1],
                device=channels.device,
                dtype=torch.float32,
            )
            * TICK_PERIOD_S
        )

    def log_age(self, channels: Tensor, age_mode: str) -> Tensor:
        """Return unitless float32 log age (episode, tick, 1) for the chunk."""
        age = torch.log1p(age_seconds(self.times_s(channels), age_mode))
        if age.dim() == 2:  # one clock per sequence
            return age.unsqueeze(-1)
        return age.view(1, -1, 1).expand(channels.shape[0], -1, 1)
