"""Per-tick attention over recent history rows and slow averages."""

from dataclasses import dataclass

import torch
from torch import Tensor, nn

from deep.s1.history import HistoryConfig
from deep.s2.networks.age import age_seconds
from deep.s2.networks.base import Base, rounded_width, scale_of
from deep.s2.networks.blocks import (
    FADES_S,
    TICK_PERIOD_S,
    Encoder,
    PreNormLayer,
    fades_step,
    gather_rows,
    mha,
    ring_rows,
    slow_fades,
)
from deep.s2.networks.config import GuesserConfig
from deep.s2.networks.h1_parts import mlp


@dataclass(frozen=True)
class HistoryState:
    """Frame ring and accumulated slow averages for streaming history arms."""

    ring: Tensor
    fades: Tensor | None = None


class Tokens(Base[HistoryState]):
    """Encode raw, thinned and averaged frame tokens, then read learned group queries."""

    row_age: Tensor

    def __init__(
        self,
        config: GuesserConfig,
        feature_width: int,
        width_scale: float | None = None,
        *,
        query_count: int = 8,
    ) -> None:
        width = rounded_width(96 * scale_of(config, width_scale), 4)
        super().__init__(config, feature_width, 128)
        ages_ticks = HistoryConfig(
            raw_frame_count=config.n_raw,
            thinned_frame_count=config.n_thin,
            thin_every_ticks=config.extra.get("thin_every", 5),
        ).frame_ages
        self.register_buffer("row_age", torch.tensor(ages_ticks, dtype=torch.float32))
        self.history_depth_ticks = max(ages_ticks) + 1
        self.tok = nn.Linear(config.n_ch, width)
        self.kind = nn.Parameter(torch.zeros(2 + len(FADES_S), width))
        self.step_age = nn.Linear(1, width)
        self.age_emb = nn.Linear(1, width)
        self.enc = Encoder(PreNormLayer(width, 4, 2 * width) for _ in range(2))
        self.q = nn.Parameter(torch.randn(query_count, width) * 0.02)
        self.cross = nn.MultiheadAttention(width, 4, batch_first=True)
        self.mix = PreNormLayer(width, 4, 2 * width)
        self.out = mlp((query_count * width, 128), "elu", include_last_activation=True)

    def _encode(self, rows: Tensor, slow: Tensor, ticks: Tensor) -> Tensor:
        sample_count, width = rows.shape[0], self.q.shape[1]
        tokens = self.tok(torch.cat([rows, slow.to(rows.dtype)], 1))
        kinds = torch.cat(
            [
                self.kind[0].expand(self.config.n_raw, width),
                self.kind[1].expand(self.config.n_thin, width),
                self.kind[2:],
            ],
            0,
        )
        ages_ticks = torch.cat([self.row_age, torch.zeros(len(FADES_S), device=rows.device)])
        tokens = tokens + kinds + self.age_emb(torch.log1p(ages_ticks).unsqueeze(-1))
        tokens = tokens + self.step_age(
            torch.log1p(age_seconds(ticks.float() * TICK_PERIOD_S, self.age_mode)).unsqueeze(-1)
        ).unsqueeze(1)
        # The ring pads pre-episode rows. Only real rows and fade reads may be attended to.
        is_visible = ages_ticks.view(1, -1) <= ticks.view(-1, 1).float()
        encoded = self.enc(tokens, is_visible)
        queries = self.q.unsqueeze(0).expand(sample_count, -1, -1).to(encoded.dtype)
        groups = mha(self.cross, queries, encoded, is_visible)
        return self.out(self.mix(groups).flatten(1))

    def trunk(self, channels: Tensor) -> Tensor:
        """Encode float (episode, tick, channel) as per-tick history tokens."""
        episode_count, tick_count, channel_count = channels.shape
        rows = gather_rows(channels, self.row_age)
        slow = slow_fades(channels, is_scan_enabled=self.is_scan_enabled).reshape(
            episode_count, tick_count, len(FADES_S), channel_count
        )
        ticks = torch.arange(tick_count, device=channels.device).repeat(episode_count)
        features = self._encode(
            rows.reshape(episode_count * tick_count, -1, channel_count),
            slow.reshape(episode_count * tick_count, -1, channel_count),
            ticks,
        )
        return features.reshape(episode_count, tick_count, -1)

    def zero_state(self, episode_count: int, reference: Tensor) -> HistoryState:
        """Create the empty frame ring for the given episodes."""
        return HistoryState(
            reference.new_zeros(episode_count, self.history_depth_ticks, self.config.n_ch)
        )

    def trunk_step(
        self, channels: Tensor, state: HistoryState, tick_index: int
    ) -> tuple[Tensor, HistoryState]:
        """Encode a float (episode, channel) tick and update the ring and fades."""
        episode_count, channel_count = channels.shape
        ring, rows = ring_rows(state.ring, channels, self.row_age, tick_index)
        fades, slow = fades_step(state.fades, channels, tick_index)
        features = self._encode(
            rows.to(channels.dtype),
            slow.view(episode_count, len(FADES_S), channel_count),
            torch.full((episode_count,), tick_index, device=channels.device),
        )
        return features, HistoryState(ring, fades)
