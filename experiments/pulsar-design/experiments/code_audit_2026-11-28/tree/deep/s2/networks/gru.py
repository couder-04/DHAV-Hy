"""Multi-timescale GRU registry arms."""

import math
from dataclasses import dataclass

import torch
from torch import Tensor, nn
from torch.nn import functional

from deep.s2.networks.base import Base, rounded_width, scale_of
from deep.s2.networks.blocks import TICK_PERIOD_S, CausalConv, age_step, log_age, no_amp
from deep.s2.networks.config import GuesserConfig
from deep.s2.networks.h1_parts import mlp


@dataclass(frozen=True)
class GRUOptions:
    """Initial slow update-gate options in units of ticks."""

    slow_keep_ticks: float = 100.0
    is_spread: bool = False


_DEFAULT_GRU_OPTIONS = GRUOptions()


@dataclass(frozen=True)
class GRUState:
    """Convolution history and hidden states for the current episodes."""

    convolution_history: Tensor
    fast_hidden: Tensor | None = None
    slow_hidden: Tensor | None = None


class MTGRU(Base[GRUState]):
    """Run a fast GRU on convolution features and a slow GRU on their combination."""

    def __init__(
        self,
        config: GuesserConfig,
        feature_width: int,
        width_scale: float | None = None,
        options: GRUOptions = _DEFAULT_GRU_OPTIONS,
    ) -> None:
        width_scale = scale_of(config, width_scale)
        stem_width = rounded_width(96 * width_scale)
        fast_width = rounded_width(152 * width_scale)
        slow_width = rounded_width(152 * width_scale)
        super().__init__(config, feature_width, 128)
        self.stem = nn.Linear(config.n_ch + 1, stem_width)
        self.conv = CausalConv(stem_width, stem_width, 5)
        self.fast = nn.GRU(stem_width, fast_width, batch_first=True)
        self.slow = nn.GRU(stem_width + fast_width, slow_width, batch_first=True)
        self.out = mlp((fast_width + slow_width, 128), "elu", include_last_activation=True)
        self._initialise_slow_gate(slow_width, options)

    @torch.no_grad()
    def _initialise_slow_gate(self, slow_width: int, options: GRUOptions) -> None:
        if options.is_spread:
            fades_s = torch.exp(torch.linspace(math.log(0.2), math.log(20.0), slow_width))
            update_bias = torch.log(fades_s / TICK_PERIOD_S - 1.0)
        else:
            update_bias = torch.full((slow_width,), math.log(options.slow_keep_ticks - 1.0))
        # PyTorch adds both bias vectors to the update gate's preactivation.
        for name in ("bias_ih_l0", "bias_hh_l0"):
            bias = getattr(self.slow, name)
            bias[slow_width : 2 * slow_width].copy_(update_bias.to(bias) / 2)

    def _stem_features(self, channels: Tensor, age: Tensor) -> Tensor:
        return functional.gelu(self.stem(torch.cat([channels, age], -1)))

    def trunk(self, channels: Tensor) -> Tensor:
        """Encode float (episode, tick, channel) with both recurrent timescales."""
        age = log_age(channels.shape[0], channels.shape[1], channels.device, age_mode=self.age_mode)
        features = functional.gelu(self.conv(self._stem_features(channels, age)))
        with no_amp(features):
            # Slow update gates can be close enough to one to round up in reduced precision.
            features = features.float()
            fast, _ = self.fast(features)
            slow, _ = self.slow(torch.cat([features, fast], -1))
        return self.out(torch.cat([fast, slow], -1))

    def zero_state(self, episode_count: int, reference: Tensor) -> GRUState:
        """Clear the convolution history and both GRU hidden states."""
        return GRUState(self.conv.zero_state(episode_count, reference))

    def trunk_step(
        self, channels: Tensor, state: GRUState, tick_index: int
    ) -> tuple[Tensor, GRUState]:
        """Encode a float (episode, channel) tick and advance both GRUs."""
        age = age_step(channels.shape[0], tick_index, channels.device, age_mode=self.age_mode)
        convolved, history = self.conv.step(
            self._stem_features(channels, age), state.convolution_history
        )
        features = functional.gelu(convolved)
        with no_amp(features):
            features = features.float().unsqueeze(1)
            fast, fast_hidden = self.fast(features, state.fast_hidden)
            slow, slow_hidden = self.slow(torch.cat([features, fast], -1), state.slow_hidden)
        return self.out(torch.cat([fast, slow], -1)[:, 0]), GRUState(
            history, fast_hidden, slow_hidden
        )


class MTGRUSpread(MTGRU):
    """Initialise slow GRU fades evenly in log space from 0.2 to 20 seconds."""

    def __init__(
        self, config: GuesserConfig, feature_width: int, width_scale: float | None = None
    ) -> None:
        super().__init__(config, feature_width, width_scale, GRUOptions(is_spread=True))
