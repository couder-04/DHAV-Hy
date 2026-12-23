"""Whole-episode self-attention reference."""

import math
from collections.abc import Iterable
from dataclasses import dataclass
from typing import cast

import torch
from torch import Tensor, nn

from deep.s2.networks.age import age_seconds
from deep.s2.networks.base import Base, rounded_width, scale_of
from deep.s2.networks.blocks import TICK_PERIOD_S, KeyValueCache, PreNormLayer
from deep.s2.networks.chunk import ChunkClock
from deep.s2.networks.config import GuesserConfig
from deep.s2.networks.h1_parts import mlp


@dataclass(frozen=True)
class AttentionOptions:
    """Depth and head count for whole-episode attention."""

    layer_count: int = 3
    head_count: int = 4


_DEFAULT_ATTENTION_OPTIONS = AttentionOptions()


class AttnFull(Base[list[KeyValueCache | None]]):
    """Attend across the whole episode using log age and sinusoidal time features.

    The bidirectional configuration reads future ticks and is available in batch mode.
    """

    PERIODS_S = torch.logspace(math.log10(0.04), math.log10(100.0), 16)
    periods: Tensor

    def __init__(
        self,
        config: GuesserConfig,
        feature_width: int,
        width_scale: float | None = None,
        options: AttentionOptions = _DEFAULT_ATTENTION_OPTIONS,
    ) -> None:
        width = rounded_width(128 * scale_of(config, width_scale), options.head_count)
        super().__init__(config, feature_width, 128)
        self.is_causal = bool(config.extra.get("attn_causal", True))
        self.is_chunk_efficient = config.extra.get("attn_efficient_chunks", False)
        self.register_buffer("periods", self.PERIODS_S.clone())
        self.stem = nn.Linear(config.n_ch + 1, width)
        self.temb = nn.Linear(2 * len(self.PERIODS_S), width)
        self.layers = nn.ModuleList(
            PreNormLayer(width, options.head_count, 2 * width) for _ in range(options.layer_count)
        )
        self.norm = nn.LayerNorm(width)
        self.out = mlp((width, 128), "elu", include_last_activation=True)

    def _embed(self, channels: Tensor, elapsed_s: Tensor) -> Tensor:
        elapsed_s = age_seconds(elapsed_s, self.age_mode)
        if elapsed_s.dim() == 1:  # one clock for the batch: (1, tick)
            elapsed_s = elapsed_s.unsqueeze(0)
        phase_rad = 2 * math.pi * elapsed_s.unsqueeze(-1) / self.periods.view(1, 1, -1)
        time_features = torch.cat([phase_rad.sin(), phase_rad.cos()], -1)
        if self.age_mode == "none":
            time_features = torch.zeros_like(time_features)
        age = torch.log1p(elapsed_s).unsqueeze(-1).expand(channels.shape[0], -1, 1)
        return self.stem(torch.cat([channels, age.to(channels.dtype)], -1)) + self.temb(
            time_features.to(channels.dtype)
        )

    def trunk(self, channels: Tensor) -> Tensor:
        """Encode float (episode, tick, channel) with whole-episode attention."""
        ticks = torch.arange(channels.shape[1], device=channels.device, dtype=torch.float32)
        features = self._embed(channels, ticks * TICK_PERIOD_S)
        for layer in self.layers:
            features = layer(features, is_causal=self.is_causal)
        return self.out(self.norm(features))

    def zero_state(self, episode_count: int, reference: Tensor) -> list[KeyValueCache | None]:
        """Start an empty key/value cache for each attention layer."""
        if not self.is_causal:
            raise RuntimeError(
                "attn_full with attn_causal=False reads the future: it has no streaming form"
            )
        return [None] * len(self.layers)

    def trunk_step(
        self, channels: Tensor, state: list[KeyValueCache | None], tick_index: int
    ) -> tuple[Tensor, list[KeyValueCache | None]]:
        """Encode a float (episode, channel) tick and append its keys and values."""
        ticks = torch.full((1,), float(tick_index), device=channels.device)
        features = self._embed(channels.unsqueeze(1), ticks * TICK_PERIOD_S)
        caches: list[KeyValueCache | None] = []
        for layer, cache in zip(cast(Iterable[PreNormLayer], self.layers), state, strict=True):
            features, next_cache = layer.step(features, cache)
            caches.append(next_cache)
        return self.out(self.norm(features))[:, 0], caches

    @property
    def supports_chunks(self) -> bool:
        """Carry all earlier keys and values when attention is causal."""
        return self.is_causal

    def trunk_chunk(
        self, channels: Tensor, state: list[KeyValueCache | None], clock: ChunkClock
    ) -> tuple[Tensor, list[KeyValueCache | None]]:
        """Encode float (episode, tick, channel) and return detached key/value caches."""
        if not self.is_causal:
            raise NotImplementedError("stitched attn_full requires causal attention")
        features = self._embed(channels, clock.times_s(channels))
        caches: list[KeyValueCache | None] = []
        for layer, cache in zip(cast(Iterable[PreNormLayer], self.layers), state, strict=True):
            features, (keys, values) = layer.chunk(
                features, cache, is_efficient=self.is_chunk_efficient
            )
            caches.append((keys.detach(), values.detach()))
        return self.out(self.norm(features)), caches
