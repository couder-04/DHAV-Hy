"""Temporal convolutions with slow averages and optional evidence stores."""

from collections.abc import Iterable
from dataclasses import dataclass
from typing import cast

import torch
from torch import Tensor, nn
from torch.nn import functional

from deep.s2.networks.base import Base, rounded_width, scale_of
from deep.s2.networks.blocks import (
    FADES_S,
    CausalConv,
    _fade_log_keep,
    age_step,
    fades_chunk,
    fades_step,
    log_age,
    slow_fades,
)
from deep.s2.networks.chunk import ChunkClock
from deep.s2.networks.config import GuesserConfig
from deep.s2.networks.evidence import EvidenceStore
from deep.s2.networks.h1_parts import mlp
from deep.s2.networks.store_updates import CONSTANT_HEADS, EvidenceState, StoreState, StoreUpdates


@dataclass(frozen=True)
class TCNState:
    """Histories for convolutions, derivatives, fades and optional evidence."""

    convolution_histories: list[Tensor]
    derivative_history: Tensor
    fades: Tensor | None = None
    evidence: EvidenceState | None = None
    updated_evidence: StoreState | None = None


class TCN(Base[TCNState]):
    """Fuse dilated causal convolutions, derivatives and slow averages."""

    fade_log_keep: Tensor

    def __init__(
        self,
        config: GuesserConfig,
        feature_width: int,
        width_scale: float | None = None,
        *,
        store_count: int = 0,
    ) -> None:
        width_scale = scale_of(config, width_scale)
        trunk_width = rounded_width(144 * width_scale)
        slow_width = rounded_width(96 * width_scale)
        fusion_width = rounded_width(256 * width_scale)
        super().__init__(config, feature_width, fusion_width)
        self.stem = nn.Linear(config.n_ch, trunk_width)
        self.blocks = nn.ModuleList(
            CausalConv(trunk_width, trunk_width, 3, dilation=dilation) for dilation in (1, 2, 4, 8)
        )
        self.norms = nn.ModuleList(nn.LayerNorm(trunk_width) for _ in range(4))
        self.deriv = CausalConv(config.n_ch, 32, 3)
        self.slow = mlp((4 * config.n_ch + 1, 128, slow_width), "elu", include_last_activation=True)
        self.register_buffer("fade_log_keep", _fade_log_keep(FADES_S, "cpu"), persistent=False)
        store_heads = store_head_indices(config) if store_count else {}
        store_names = list(store_heads)
        if config.extra.get("store_per_constant", False) and store_count:
            store_count = len(store_names)
        settings = StoreUpdates.from_options(config.extra, store_names)
        self.store = EvidenceStore(trunk_width, store_count, settings) if store_count else None
        self.is_store_routed = bool(store_heads)
        read_width = 3 * store_count * (1 if settings.fast_s is None else 2)
        if self.is_store_routed:
            self.heads.add_store_reads(list(store_heads.values()), read_width)
        self.fuse = mlp(
            (
                trunk_width + 32 + slow_width + (0 if self.is_store_routed else read_width),
                fusion_width,
            ),
            "elu",
            include_last_activation=True,
        )

    def trunk(self, channels: Tensor) -> Tensor:
        """Encode float (episode, tick, channel) with convolutions and slow features."""
        features = self.stem(channels)
        for convolution, norm in zip(self.blocks, self.norms, strict=True):
            features = norm(features + functional.gelu(convolution(features)))
        slow = self.slow(
            torch.cat(
                [
                    slow_fades(channels, is_scan_enabled=self.is_scan_enabled),
                    log_age(
                        channels.shape[0],
                        channels.shape[1],
                        channels.device,
                        age_mode=self.age_mode,
                    ),
                ],
                -1,
            )
        )
        parts = [features, functional.gelu(self.deriv(channels)), slow]
        if self.store is not None:
            return self._fuse(parts, self.store(features))
        return self._fuse(parts)

    def _fuse(self, parts: list[Tensor], reads: Tensor | None = None) -> Tensor:
        if self.is_store_routed:
            return torch.cat((self.fuse(torch.cat(parts, -1)), reads), -1)
        if reads is not None:
            parts.append(reads)
        return self.fuse(torch.cat(parts, -1))

    def zero_state(self, episode_count: int, reference: Tensor) -> TCNState:
        """Clear the convolution, derivative, fade and evidence histories."""
        return TCNState(
            [
                block.zero_state(episode_count, reference)
                for block in cast(Iterable[CausalConv], self.blocks)
            ],
            self.deriv.zero_state(episode_count, reference),
        )

    def trunk_step(
        self, channels: Tensor, state: TCNState, tick_index: int
    ) -> tuple[Tensor, TCNState]:
        """Encode a float (episode, channel) tick and advance the temporal histories."""
        features = self.stem(channels)
        histories = []
        blocks = cast(Iterable[CausalConv], self.blocks)
        for convolution, norm, history in zip(
            blocks, self.norms, state.convolution_histories, strict=True
        ):
            convolved, updated_history = convolution.step(features, history)
            features = norm(features + functional.gelu(convolved))
            histories.append(updated_history)
        fades, slow_features = fades_step(state.fades, channels, tick_index)
        age = age_step(channels.shape[0], tick_index, channels.device, age_mode=self.age_mode)
        slow = self.slow(torch.cat([slow_features, age], -1))
        derivative, derivative_history = self.deriv.step(channels, state.derivative_history)
        parts = [features, functional.gelu(derivative), slow]
        evidence, updated_evidence, reading = None, None, None
        if self.store is not None:
            if self.store.has_updated_rule:
                reading, updated_evidence = self.store.updated_chunk(
                    features.unsqueeze(1), state.updated_evidence, None
                )
                reading = reading.squeeze(1)
            else:
                reading, evidence = self.store.step(features, state.evidence)
        return self._fuse(parts, reading), TCNState(
            histories, derivative_history, fades, evidence, updated_evidence
        )

    @property
    def supports_chunks(self) -> bool:
        """Allow causal chunks with convolution, fade and evidence histories."""
        return True

    def trunk_chunk(
        self, channels: Tensor, state: TCNState, clock: ChunkClock
    ) -> tuple[Tensor, TCNState]:
        """Encode float (episode, tick, channel) with detached outgoing histories."""
        features = self.stem(channels)
        histories = []
        blocks = cast(Iterable[CausalConv], self.blocks)
        for convolution, norm, history in zip(
            blocks, self.norms, state.convolution_histories, strict=True
        ):
            convolved, updated_history = convolution.chunk(features, history)
            features = norm(features + functional.gelu(convolved))
            histories.append(updated_history.detach().contiguous())
        start_tick = (
            clock.start_tick if clock.episode_start_ticks is None else clock.episode_start_ticks
        )
        averages, fades = fades_chunk(
            channels,
            state.fades,
            start_tick,
            is_scan_enabled=self.is_scan_enabled,
            log_keep=self.fade_log_keep.float(),
        )
        slow = self.slow(torch.cat([averages, clock.log_age(channels, self.age_mode)], -1))
        derivative, derivative_history = self.deriv.chunk(channels, state.derivative_history)
        parts = [features, functional.gelu(derivative), slow]
        evidence, updated_evidence, reading = None, None, None
        if self.store is not None:
            if self.store.has_updated_rule:
                reading, updated_evidence = self.store.updated_chunk(
                    features, state.updated_evidence, clock.periods_s
                )
            else:
                reading, evidence = self.store.chunk(features, state.evidence)
        return self._fuse(parts, reading), TCNState(
            histories,
            derivative_history.detach().contiguous(),
            fades.detach().clone(),
            evidence,
            updated_evidence,
        )


class TCNStore(TCN):
    """Temporal convolutions with learned evidence stores."""

    def __init__(
        self,
        config: GuesserConfig,
        feature_width: int,
        width_scale: float | None = None,
        *,
        store_count: int = 16,
    ) -> None:
        super().__init__(config, feature_width, width_scale, store_count=store_count)


def store_head_indices(config: GuesserConfig) -> dict[str, int]:
    """Map named class C/D constants to their Gaussian projection indices."""
    if not config.extra.get("store_per_constant", False):
        return {}
    names = config.extra.get("head_names")
    if names is None or len(names) != len(config.kinds):
        raise ValueError("net.store_per_constant requires the configured head names")
    gauss_names = (name for name, kind in zip(names, config.kinds, strict=True) if kind == "gauss")
    return {name: index for index, name in enumerate(gauss_names) if name in CONSTANT_HEADS}
