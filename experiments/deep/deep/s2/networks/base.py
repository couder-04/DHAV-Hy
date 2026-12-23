"""Shared channel normalisation, heads and streaming lifecycle for registry arms."""

from abc import abstractmethod
from typing import TYPE_CHECKING

import torch
from torch import Tensor, nn

from deep.s2.networks.age import AGE_MODES, update_age_columns
from deep.s2.networks.blocks import Device, no_amp
from deep.s2.networks.chunk import ChunkClock
from deep.s2.networks.config import GuesserConfig
from deep.s2.networks.driver_judge import DriverJudge
from deep.s2.networks.h1_parts import (
    HeadOutputs,
    Heads,
    Predictions,
    Scalers,
    head_indices,
    to_units,
)

if TYPE_CHECKING:
    import numpy as np
    from numpy.typing import NDArray


def scale_of(config: GuesserConfig, width_scale: float | None = None) -> float:
    """Prefer the explicit width scale, then the saved scale, then the original sizes."""
    return float(config.extra.get("scale", 1.0) if width_scale is None else width_scale)


def rounded_width(width: float, multiple: int = 1) -> int:
    """Round to a positive width divisible by the required multiple."""
    return max(multiple, int(round(width / multiple)) * multiple)


class Base[StreamState](nn.Module):
    """Run an arm's trunk and shared heads over episodes or consecutive frames."""

    ch_m: Tensor
    ch_s: Tensor
    base_rate: "NDArray[np.floating]"

    def __init__(self, config: GuesserConfig, feature_width: int, trunk_width: int) -> None:
        super().__init__()
        self.config = config
        self.age_mode = str(config.extra.get("age_mode", "default"))
        if self.age_mode not in AGE_MODES:
            raise ValueError(f"net.age_mode {self.age_mode!r}: one of {AGE_MODES}")
        self.age_columns: list[int] = config.extra.get("age_columns", [])
        self.is_scan_enabled = bool(config.extra.get("scan", True))
        self.spike_positions = config.spike_positions
        self.loss_clip_nats: float | None = None
        self.sc = Scalers(
            feature_width,
            len(config.kinds),
            config.n_next,
            config.n_act,
            has_spike_heads=bool(self.spike_positions),
        )
        self.register_buffer("ch_m", torch.zeros(config.n_ch))
        self.register_buffer("ch_s", torch.ones(config.n_ch))
        self.gauss_indices = head_indices(config.kinds, "gauss")
        self.bern_indices = head_indices(config.kinds, "bern")
        self.heads = Heads(
            trunk_width, config.kinds, config.mdn, spike_count=len(self.spike_positions)
        )
        self.trunk_width = trunk_width
        self.dropout_probability = float(config.extra.get("trunk_dropout", 0.0))
        if not 0 <= self.dropout_probability < 1:
            raise ValueError("net.trunk_dropout must be in [0, 1)")
        self.needs_tick_periods = any(
            config.extra.get(key) is not None
            for key in ("store_leak_s", "store_fast_s", "lru_keep_cap_s")
        )
        judge = config.extra.get("driver_adversary")
        self.driver_judge = DriverJudge(trunk_width, judge) if judge is not None else None
        self._stream_state: StreamState | None = None
        self._tick_index = 0

    def normalise_channels(self, channels: Tensor, *, elapsed_s: Tensor | None = None) -> Tensor:
        """Standardise float (..., channel) input, replacing missing values with zero."""
        if self.age_columns:
            channels = update_age_columns(
                channels, self.age_columns, self.ch_m, self.age_mode, elapsed_s=elapsed_s
            )
        return torch.nan_to_num((channels - self.ch_m) / self.ch_s, nan=0.0).clamp(-10, 10)

    def dropout_mask(self, episode_count: int, reference: Tensor) -> Tensor | None:
        """Sample one inverted-dropout float32 mask (episode, 1, trunk feature)."""
        if not self.training or not self.dropout_probability:
            return None
        keep = 1.0 - self.dropout_probability
        shape = (episode_count, 1, self.trunk_width)
        return torch.rand(shape, device=reference.device).lt(keep).float() / keep

    def _apply_heads(
        self, features: Tensor, mask: Tensor | None = None, *, is_training_output: bool = False
    ) -> HeadOutputs:
        with no_amp(features):
            features = features.float()
            if mask is not None:
                trunk = features[..., : self.trunk_width] * mask
                features = torch.cat((trunk, features[..., self.trunk_width :]), -1)
            outputs = self.heads(features)
            if is_training_output and self.training and self.driver_judge is not None:
                outputs["driver_logits"] = self.driver_judge(features[..., : self.trunk_width])
            return outputs

    @abstractmethod
    def trunk(self, channels: Tensor) -> Tensor:
        """Encode float (episode, tick, channel) to (episode, tick, trunk feature)."""
        raise NotImplementedError

    @abstractmethod
    def zero_state(self, episode_count: int, reference: Tensor) -> StreamState:
        """Create stream state for the given episode count on the reference device."""
        raise NotImplementedError

    @abstractmethod
    def trunk_step(
        self, channels: Tensor, state: StreamState, tick_index: int
    ) -> tuple[Tensor, StreamState]:
        """Encode float (episode, channel), returning trunk features and updated state."""
        raise NotImplementedError

    def forward(
        self,
        features: Tensor | None,
        channels: Tensor,
        actions: Tensor | None = None,
        *,
        periods_s: Tensor | None = None,
    ) -> HeadOutputs:
        """Predict float32 (..., head) from float (episode, tick, channel).

        The features and actions parameters share the episode-model calling
        convention. Registry trunks only read channels.
        """
        trunk = self._encode_episode(channels, periods_s)
        return self._apply_heads(
            trunk, self.dropout_mask(channels.shape[0], channels), is_training_output=True
        )

    def _encode_episode(self, channels: Tensor, periods_s: Tensor | None) -> Tensor:
        normalised = self.normalise_channels(channels)
        if self.needs_tick_periods:
            if periods_s is None:
                raise ValueError("recorded tick periods are required for this network")
            state = self.zero_state(channels.shape[0], channels)
            trunk, _ = self.trunk_chunk(normalised, state, ChunkClock(periods_s=periods_s))
            return trunk
        return self.trunk(normalised)

    @property
    def supports_chunks(self) -> bool:
        """Whether this arm can carry causal state between training chunks."""
        return False

    def trunk_chunk(
        self, channels: Tensor, state: StreamState, clock: ChunkClock
    ) -> tuple[Tensor, StreamState]:
        """Encode float (episode, tick, channel) and return detached stream state."""
        raise NotImplementedError(f"{type(self).__name__} does not support stitched training")

    def forward_chunk(
        self, channels: Tensor, state: StreamState, clock: ChunkClock
    ) -> tuple[HeadOutputs, Tensor, StreamState]:
        """Return float32 head outputs, trunk features and detached stream state."""
        elapsed_s = clock.times_s(channels) if self.age_columns else None
        features, next_state = self.trunk_chunk(
            self.normalise_channels(channels, elapsed_s=elapsed_s), state, clock
        )
        mask = clock.dropout_mask if self.training else None
        if self.training and self.dropout_probability and mask is None:
            raise ValueError("training with trunk dropout requires a sequence mask")
        return self._apply_heads(features, mask, is_training_output=True), features, next_state

    def reset(self, episode_count: int, device: Device | None = None) -> None:
        """Start new streaming episodes, clearing runtime histories."""
        parameter = next(self.parameters())
        reference = torch.zeros((), device=device or parameter.device, dtype=torch.float32)
        self._stream_state = self.zero_state(episode_count, reference)
        self._tick_index = 0

    def step(
        self, channels: Tensor, actions: Tensor | None = None, *, periods_s: Tensor | None = None
    ) -> HeadOutputs:
        """Consume float (episode, channel) and return float32 (episode, head)."""
        if self._stream_state is None:
            raise RuntimeError("call reset(B) before step()")
        normalised = self.normalise_channels(channels)
        if self.needs_tick_periods:
            if periods_s is None:
                raise ValueError("recorded tick periods are required for this network")
            clock = ChunkClock(self._tick_index, periods_s=periods_s.unsqueeze(-1))
            features, self._stream_state = self.trunk_chunk(
                normalised.unsqueeze(1), self._stream_state, clock
            )
            features = features.squeeze(1)
        else:
            features, self._stream_state = self.trunk_step(
                normalised, self._stream_state, self._tick_index
            )
        self._tick_index += 1
        return self._apply_heads(features)

    @torch.no_grad()
    def predict(
        self,
        features: Tensor | None,
        channels: Tensor,
        actions: Tensor | None = None,
        *,
        periods_s: Tensor | None = None,
    ) -> Predictions:
        """Predict (episode, tick, head) in original units from float episode channels."""
        return to_units(self, self._apply_heads(self._encode_episode(channels, periods_s)))

    @torch.no_grad()
    def predict_step(
        self, channels: Tensor, actions: Tensor | None = None, *, periods_s: Tensor | None = None
    ) -> Predictions:
        """Consume float (episode, channel) and predict (episode, head) in original units."""
        return to_units(self, self.step(channels, actions, periods_s=periods_s))
