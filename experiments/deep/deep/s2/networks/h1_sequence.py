"""Streaming H1 reference arm used by the Stage 2 trainer."""

import torch
from torch import Tensor

from deep.s1.history import HistoryConfig
from deep.s2.networks.base import Base
from deep.s2.networks.blocks import fades_step, gather_rows, ring_rows, slow_fades
from deep.s2.networks.config import GuesserConfig
from deep.s2.networks.h1_parts import mlp
from deep.s2.networks.tokens import HistoryState


class H1Sequence(Base[HistoryState]):
    """Run the H1 MLP on normalised history rows, slow averages and the history mask."""

    row_age: Tensor

    def __init__(self, config: GuesserConfig, feature_width: int) -> None:
        super().__init__(config, feature_width, tuple(config.hidden)[-1])
        ages_ticks = HistoryConfig(
            raw_frame_count=config.n_raw,
            thinned_frame_count=config.n_thin,
            thin_every_ticks=config.extra.get("thin_every", 5),
        ).frame_ages
        self.register_buffer("row_age", torch.tensor(ages_ticks, dtype=torch.float32))
        self.fades_s = tuple(float(fade_s) for fade_s in config.extra.get("fades_s", (1.0, 3.0)))
        self.history_depth_ticks = max(ages_ticks) + 1
        input_width = (
            len(ages_ticks) * config.n_ch + len(self.fades_s) * config.n_ch + len(ages_ticks)
        )
        self.net = mlp(
            (input_width,) + tuple(config.hidden), config.act, include_last_activation=True
        )

    def trunk(self, channels: Tensor) -> Tensor:
        """Encode float (episode, tick, channel) with the H1 history features."""
        episode_count, tick_count, _ = channels.shape
        rows = gather_rows(channels, self.row_age).reshape(episode_count, tick_count, -1)
        averages = slow_fades(channels, self.fades_s, is_scan_enabled=self.is_scan_enabled).to(
            channels.dtype
        )
        ticks = torch.arange(tick_count, device=channels.device, dtype=torch.float32).view(
            tick_count, 1
        )
        mask = (self.row_age.view(1, -1) <= ticks).to(channels.dtype)
        mask = mask.unsqueeze(0).expand(episode_count, tick_count, -1)
        return self.net(torch.cat([rows, averages, mask], -1))

    def zero_state(self, episode_count: int, reference: Tensor) -> HistoryState:
        """Create the empty frame ring for the given episodes."""
        return HistoryState(
            reference.new_zeros(episode_count, self.history_depth_ticks, self.config.n_ch)
        )

    def trunk_step(
        self, channels: Tensor, state: HistoryState, tick_index: int
    ) -> tuple[Tensor, HistoryState]:
        """Encode a float (episode, channel) tick and update history and fades."""
        ring, rows = ring_rows(state.ring, channels, self.row_age, tick_index)
        fades, averages = fades_step(state.fades, channels, tick_index, self.fades_s)
        mask = (
            (self.row_age <= tick_index)
            .to(channels.dtype)
            .view(1, -1)
            .expand(channels.shape[0], -1)
        )
        features = self.net(
            torch.cat([rows.flatten(1).to(channels.dtype), averages.to(channels.dtype), mask], -1)
        )
        return features, HistoryState(ring, fades)
