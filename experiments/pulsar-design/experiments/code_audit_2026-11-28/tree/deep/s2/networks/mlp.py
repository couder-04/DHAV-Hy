"""Five-frame MLP baseline."""

import torch
from torch import Tensor

from deep.s2.networks.base import Base, rounded_width, scale_of
from deep.s2.networks.blocks import age_step, gather_rows, log_age, ring_rows
from deep.s2.networks.config import GuesserConfig
from deep.s2.networks.h1_parts import mlp


class MLP5(Base[Tensor]):
    """Read the five newest frames and log episode age."""

    FRAME_COUNT = 5
    row_age: Tensor

    def __init__(
        self, config: GuesserConfig, feature_width: int, width_scale: float | None = None
    ) -> None:
        width_scale = scale_of(config, width_scale)
        hidden_widths = tuple(rounded_width(width * width_scale) for width in config.hidden)
        super().__init__(config, feature_width, hidden_widths[-1])
        self.register_buffer("row_age", torch.arange(self.FRAME_COUNT, dtype=torch.float32))
        self.net = mlp(
            (self.FRAME_COUNT * config.n_ch + 1,) + hidden_widths,
            config.act,
            include_last_activation=True,
        )

    def trunk(self, channels: Tensor) -> Tensor:
        """Encode float (episode, tick, channel) using five-frame windows."""
        episode_count, tick_count, _ = channels.shape
        rows = gather_rows(channels, self.row_age).reshape(episode_count, tick_count, -1)
        age = log_age(
            episode_count, tick_count, channels.device, channels.dtype, age_mode=self.age_mode
        )
        return self.net(torch.cat([rows, age], -1))

    def zero_state(self, episode_count: int, reference: Tensor) -> Tensor:
        """Initialise the five-frame window with zero-valued history."""
        return reference.new_zeros(episode_count, self.FRAME_COUNT, self.config.n_ch)

    def trunk_step(self, channels: Tensor, state: Tensor, tick_index: int) -> tuple[Tensor, Tensor]:
        """Encode a float (episode, channel) tick and slide the history window."""
        ring, rows = ring_rows(state, channels, self.row_age, tick_index)
        age = age_step(
            channels.shape[0], tick_index, channels.device, channels.dtype, age_mode=self.age_mode
        )
        return self.net(torch.cat([rows.flatten(1).to(channels.dtype), age], -1)), ring
