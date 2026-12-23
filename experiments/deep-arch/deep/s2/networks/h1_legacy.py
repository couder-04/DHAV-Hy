"""Retired H3 GRU and fade-method C models retained for existing checks."""

import math
from collections.abc import Sequence

import torch
from torch import Tensor, nn

from deep.s2.networks.config import GuesserConfig
from deep.s2.networks.h1 import Core
from deep.s2.networks.h1_parts import HeadOutputs, Predictions, Scalers, head_indices, to_units


class LearnedEMA(nn.Module):
    """Learn a bias-corrected exponential average per time constant and channel."""

    def __init__(
        self, channel_count: int, fades_s: Sequence[float], tick_period_s: float = 0.02
    ) -> None:
        super().__init__()
        keeps = torch.tensor([math.exp(-tick_period_s / fade_s) for fade_s in fades_s])
        keeps = keeps.unsqueeze(1).repeat(1, channel_count)
        self.theta = nn.Parameter(torch.log(keeps / (1 - keeps)))

    def fades_s(self, tick_period_s: float = 0.02) -> Tensor:
        """Return float time constants in seconds with shape (fade, channel)."""
        return -tick_period_s / torch.log(torch.sigmoid(self.theta))

    def forward(self, channels: Tensor) -> Tensor:
        """Average float (episode, tick, channel) into (episode, tick, fade * channel)."""
        keeps = torch.sigmoid(self.theta)
        state = torch.zeros(channels.shape[0], *keeps.shape, device=channels.device)
        averages = []
        keep_power = torch.ones_like(keeps)
        for tick_index in range(channels.shape[1]):
            state = keeps * state + (1 - keeps) * channels[:, tick_index].unsqueeze(1)
            keep_power = keep_power * keeps
            averages.append((state / (1 - keep_power)).flatten(1))
        return torch.stack(averages, 1)


class SequenceGuesser(nn.Module):
    """Retired H1 variant replacing F3 with a GRU (H3) or learned fades (method C).

    Existing size, guesser and P1 checks still instantiate this path.
    """

    ch_m: Tensor
    ch_s: Tensor

    def __init__(self, config: GuesserConfig, feature_width: int) -> None:
        super().__init__()
        self.config = config
        self.temporal: nn.GRU | LearnedEMA
        if config.temporal == "gru":
            self.temporal = nn.GRU(config.n_ch, config.gru_hidden, batch_first=True)
            temporal_width = config.gru_hidden
        elif config.temporal == "ema":
            self.temporal = LearnedEMA(config.n_ch, config.ema_fades)
            temporal_width = config.n_ch * len(config.ema_fades)
        else:
            raise ValueError(config.temporal)
        slices = dict(config.slices)
        slices["F3"] = (feature_width, feature_width + temporal_width)
        slices.pop("count", None)
        self.core = Core(
            GuesserConfig.from_dict(
                {**config.to_dict(), "n_in": feature_width + temporal_width, "slices": slices}
            )
        )
        self.sc = Scalers(feature_width, len(config.kinds), config.n_next, config.n_act)
        self.register_buffer("ch_m", torch.zeros(config.n_ch))
        self.register_buffer("ch_s", torch.ones(config.n_ch))
        self.gauss_indices = head_indices(config.kinds, "gauss")
        self.bern_indices = head_indices(config.kinds, "bern")

    def forward(
        self, features: Tensor, channels: Tensor, actions: Tensor | None = None
    ) -> HeadOutputs:
        """Predict standardised float heads (episode, tick, head) from episode histories."""
        episode_count, tick_count = features.shape[:2]
        normalised = ((features - self.sc.x_m) / self.sc.x_s).clamp(-10, 10)
        normalised_channels = (channels - self.ch_m) / self.ch_s
        if self.config.temporal == "gru":
            temporal, _ = self.temporal(normalised_channels)
        else:
            temporal = self.temporal(normalised_channels).clamp(-10, 10)
        joined = torch.cat([normalised, temporal], -1).reshape(episode_count * tick_count, -1)
        normalised_actions = (
            None
            if actions is None
            else ((actions - self.sc.a_m) / self.sc.a_s).reshape(episode_count * tick_count, -1)
        )
        output = self.core(joined, normalised_actions)
        return {
            name: value.reshape(episode_count, tick_count, *value.shape[1:])
            for name, value in output.items()
        }

    @torch.no_grad()
    def predict(
        self, features: Tensor, channels: Tensor, actions: Tensor | None = None
    ) -> Predictions:
        """Predict float (episode, tick, head) in physical units and unitless probabilities."""
        return to_units(self, self.forward(features, channels, actions))
