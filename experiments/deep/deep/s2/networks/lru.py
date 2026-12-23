"""Gated diagonal-recurrence arms."""

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import cast

import torch
from torch import Tensor, nn
from torch.nn import functional

from deep.s2.networks.base import Base, rounded_width, scale_of
from deep.s2.networks.blocks import TICK_PERIOD_S, CausalConv, age_step, log_age, no_amp, recurrence
from deep.s2.networks.chunk import ChunkClock
from deep.s2.networks.config import GuesserConfig
from deep.s2.networks.h1_parts import mlp
from deep.s2.networks.store_updates import positive_option


@dataclass(frozen=True)
class GateOptions:
    """Dimensionless input-gate exponent and initial reading."""

    exponent: float = 8.0
    initial_reading: float = 0.5


_DEFAULT_GATE_OPTIONS = GateOptions()


@dataclass(frozen=True)
class LRUState:
    """Convolution history and recurrent drive for a single block."""

    convolution_history: Tensor
    recurrent_hidden: Tensor | None = None


class LRUBlock(nn.Module):
    """Use an input gate to vary log-uniform initial time constants of 0.2 to 20 s."""

    def __init__(
        self,
        width: int,
        feedforward_width: int,
        gate: GateOptions = _DEFAULT_GATE_OPTIONS,
        *,
        keep_cap_s: float | None = None,
    ) -> None:
        super().__init__()
        self.conv = CausalConv(width, width, 4, groups=width)
        self.gate_a, self.gate_i = nn.Linear(width, width), nn.Linear(width, width)
        fades_s = torch.exp(torch.empty(width).uniform_(math.log(0.2), math.log(20.0)))
        keep = torch.exp(-TICK_PERIOD_S / fades_s) ** (1.0 / (gate.exponent * gate.initial_reading))
        self.log_lam = nn.Parameter(torch.log(keep / (1 - keep)))
        self.gate_exponent = gate.exponent
        self.keep_cap_s = keep_cap_s
        if gate.initial_reading != 0.5:
            with torch.no_grad():
                self.gate_a.bias.add_(math.log(gate.initial_reading / (1 - gate.initial_reading)))
        self.ffn = mlp((width, feedforward_width, width), "elu")
        self.n1, self.n2 = nn.LayerNorm(width), nn.LayerNorm(width)

    def log_coeffs(
        self, features: Tensor, *, periods_s: Tensor | None = None
    ) -> tuple[Tensor, Tensor]:
        """Return float32 log keep and drive, both shaped like the input (..., feature)."""
        with no_amp(features):
            features = features.float()
            log_keep = (
                self.gate_exponent
                * torch.sigmoid(self.gate_a(features))
                * functional.logsigmoid(self.log_lam.float())
            ).clamp(max=-1e-6)
            if self.keep_cap_s is not None:
                if periods_s is None:
                    raise ValueError("recorded tick periods are required for the LRU keep cap")
                log_keep = torch.minimum(log_keep, -periods_s.unsqueeze(-1) / self.keep_cap_s)
            # expm1 preserves the drive scale for keeps very close to one.
            drive = (
                torch.sqrt((-torch.expm1(2 * log_keep)).clamp_min(1e-12))
                * torch.sigmoid(self.gate_i(features))
                * features
            )
            return log_keep, drive

    def coeffs(self, features: Tensor, *, periods_s: Tensor | None = None) -> tuple[Tensor, Tensor]:
        """Return float32 keep and drive, both shaped like the input (..., feature)."""
        log_keep, drive = self.log_coeffs(features, periods_s=periods_s)
        return log_keep.exp(), drive

    def _feedforward(self, features: Tensor) -> Tensor:
        return features + self.ffn(self.n2(features))

    def forward(self, features: Tensor, *, is_scan_enabled: bool = True) -> Tensor:
        """Transform float (episode, tick, feature), preserving its axes."""
        log_keep, drive = self.log_coeffs(self.conv(self.n1(features)))
        return self._feedforward(
            features + recurrence(None, drive, log_keep=log_keep, is_scan_enabled=is_scan_enabled)
        )

    def zero_state(self, episode_count: int, reference: Tensor) -> LRUState:
        """Clear convolution and recurrence histories for the given episodes."""
        return LRUState(self.conv.zero_state(episode_count, reference))

    def step(self, features: Tensor, state: LRUState) -> tuple[Tensor, LRUState]:
        """Transform float (episode, feature) and return the updated histories."""
        convolved, history = self.conv.step(self.n1(features), state.convolution_history)
        log_keep, drive = self.log_coeffs(convolved)
        with no_amp(drive):
            # Updating by the change in the keep avoids rounding the keep to one.
            hidden = state.recurrent_hidden
            hidden = drive if hidden is None else hidden + torch.expm1(log_keep) * hidden + drive
        return self._feedforward(features + hidden), LRUState(history, hidden)

    def chunk(
        self,
        features: Tensor,
        state: LRUState,
        *,
        is_scan_enabled: bool,
        periods_s: Tensor | None = None,
    ) -> tuple[Tensor, LRUState]:
        """Transform float (episode, tick, feature), carrying detached histories."""
        convolved, history = self.conv.chunk(self.n1(features), state.convolution_history)
        log_keep, drive = self.log_coeffs(convolved, periods_s=periods_s)
        hidden = recurrence(
            None, drive, state.recurrent_hidden, log_keep=log_keep, is_scan_enabled=is_scan_enabled
        )
        return self._feedforward(features + hidden), LRUState(
            history.detach().contiguous(), hidden[:, -1].detach().clone()
        )


class LRU(Base[list[LRUState]]):
    """Three gated diagonal-recurrence blocks with a readout from the first and last."""

    def __init__(
        self,
        config: GuesserConfig,
        feature_width: int,
        width_scale: float | None = None,
        gate: GateOptions = _DEFAULT_GATE_OPTIONS,
    ) -> None:
        width_scale = scale_of(config, width_scale)
        width, feedforward_width = rounded_width(150 * width_scale), rounded_width(
            224 * width_scale
        )
        super().__init__(config, feature_width, 128)
        self.stem = nn.Linear(config.n_ch + 1, width)
        keep_cap_s = positive_option(config.extra.get("lru_keep_cap_s"), "lru_keep_cap_s")
        self.blocks = nn.ModuleList(
            LRUBlock(width, feedforward_width, gate, keep_cap_s=keep_cap_s) for _ in range(3)
        )
        self.out = mlp((2 * width, 128), "elu", include_last_activation=True)

    def trunk(self, channels: Tensor) -> Tensor:
        """Encode float (episode, tick, channel) with the diagonal recurrences."""
        features = self.stem(
            torch.cat(
                [
                    channels,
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
        first = self.blocks[0](features, is_scan_enabled=self.is_scan_enabled)
        middle = self.blocks[1](first, is_scan_enabled=self.is_scan_enabled)
        last = self.blocks[2](middle, is_scan_enabled=self.is_scan_enabled)
        return self.out(torch.cat([first, last], -1))

    def zero_state(self, episode_count: int, reference: Tensor) -> list[LRUState]:
        """Clear the recurrent and convolution histories for each block."""
        blocks = cast(Sequence[LRUBlock], self.blocks)
        return [block.zero_state(episode_count, reference) for block in blocks]

    def trunk_step(
        self, channels: Tensor, state: list[LRUState], tick_index: int
    ) -> tuple[Tensor, list[LRUState]]:
        """Encode a float (episode, channel) tick and advance the three blocks."""
        age = age_step(channels.shape[0], tick_index, channels.device, age_mode=self.age_mode)
        features = self.stem(torch.cat([channels, age], -1))
        blocks = cast(Sequence[LRUBlock], self.blocks)
        first, first_state = blocks[0].step(features, state[0])
        middle, middle_state = blocks[1].step(first, state[1])
        last, last_state = blocks[2].step(middle, state[2])
        return self.out(torch.cat([first, last], -1)), [first_state, middle_state, last_state]

    @property
    def supports_chunks(self) -> bool:
        """Allow causal chunks with convolution and diagonal recurrence histories."""
        return True

    def trunk_chunk(
        self, channels: Tensor, state: list[LRUState], clock: ChunkClock
    ) -> tuple[Tensor, list[LRUState]]:
        """Encode float (episode, tick, channel) with detached outgoing histories."""
        features = self.stem(torch.cat([channels, clock.log_age(channels, self.age_mode)], -1))
        blocks = cast(Sequence[LRUBlock], self.blocks)
        options = {"is_scan_enabled": self.is_scan_enabled, "periods_s": clock.periods_s}
        first, first_state = blocks[0].chunk(features, state[0], **options)
        middle, middle_state = blocks[1].chunk(first, state[1], **options)
        last, last_state = blocks[2].chunk(middle, state[2], **options)
        return self.out(torch.cat([first, last], -1)), [first_state, middle_state, last_state]


class LRUWide(LRU):
    """Allow the input gate to speed up the initial fades by up to a factor of four."""

    def __init__(
        self, config: GuesserConfig, feature_width: int, width_scale: float | None = None
    ) -> None:
        super().__init__(config, feature_width, width_scale, GateOptions(16.0, 0.25))
