"""Causal scans, histories, convolutions and attention for sequence networks."""

from collections.abc import Iterable, Sequence

import torch
from torch import Tensor, nn
from torch.nn import functional

from deep.s2.networks.age import (
    TICK_PERIOD_S,
    age_step,  # noqa: F401 - retained as a public helper
    log_age,  # noqa: F401 - retained as a public helper
)

FADES_S = (0.25, 1.0, 2.5, 5.0)

type Device = torch.device | str
type KeyValueCache = tuple[Tensor, Tensor]


def no_amp(reference: Tensor) -> torch.autocast:
    """Suspend autocast on the reference tensor's device."""
    return torch.autocast(device_type=reference.device.type, enabled=False)


def linear_scan_loop(keep: Tensor, drive: Tensor, initial: Tensor | None = None) -> Tensor:
    """Run the recurrence one tick at a time in float32.

    Parameters
    ----------
    keep, drive : Tensor
        Tensors broadcastable to (episode, tick, channel). Keep is unitless
        and drive is in the units of the recurrence state.
    initial : Tensor, optional
        State at tick -1, broadcastable to (episode, channel). Defaults to zero.

    Returns
    -------
    Tensor
        Float32 states (episode, tick, channel), in drive units.
    """
    with no_amp(drive):
        keep, drive = torch.broadcast_tensors(keep.float(), drive.float())
        state = (
            torch.zeros_like(drive[:, 0])
            if initial is None
            else initial.float().expand_as(drive[:, 0])
        )
        states = []
        for tick_index in range(drive.shape[1]):
            state = keep[:, tick_index] * state + drive[:, tick_index]
            states.append(state)
        return torch.stack(states, 1)


def linear_scan(
    keep: Tensor | None,
    drive: Tensor,
    initial: Tensor | None = None,
    *,
    log_keep: Tensor | None = None,
) -> Tensor:
    """Run the diagonal recurrence with an associative float32 scan.

    Parameters
    ----------
    keep, drive : Tensor
        Tensors broadcastable to (episode, tick, channel). Keep is unitless
        and drive is in state units. Pass None for keep when using log_keep.
    initial : Tensor, optional
        State at tick -1, broadcastable to (episode, channel).
    log_keep : Tensor, optional
        Natural log of keep. Summing logs reduces roundoff for slow fades.

    Returns
    -------
    Tensor
        Float32 states (episode, tick, channel), in drive units.
    """
    with no_amp(drive):
        if log_keep is not None:
            coefficients, drive = torch.broadcast_tensors(log_keep.float(), drive.float())
            coefficients = coefficients.contiguous()
        else:
            assert keep is not None
            coefficients, drive = torch.broadcast_tensors(keep.float(), drive.float())
        if initial is not None:
            first_keep = coefficients[:, :1]
            if log_keep is not None:
                first_keep = first_keep.exp()
            drive = torch.cat(
                [drive[:, :1] + first_keep * initial.float().unsqueeze(1), drive[:, 1:]], 1
            )

        tick_count, offset = drive.shape[1], 1
        while offset < tick_count:
            suffix = coefficients[:, offset:]
            prefix = coefficients[:, :-offset]
            factor = suffix.exp() if log_keep is not None else suffix
            drive = torch.cat(
                [drive[:, :offset], drive[:, offset:] + factor * drive[:, :-offset]], 1
            )
            if 2 * offset < tick_count:
                # The last pass consumes the drives without composing more coefficients.
                combined = suffix + prefix if log_keep is not None else suffix * prefix
                coefficients = torch.cat([coefficients[:, :offset], combined], 1)
            offset *= 2
        return drive


def recurrence(
    keep: Tensor | None,
    drive: Tensor,
    initial: Tensor | None = None,
    *,
    log_keep: Tensor | None = None,
    is_scan_enabled: bool = True,
) -> Tensor:
    """Apply keeps broadcastable to the float32 drive.

    Supply keeps in product or log form. The drive and result have shape
    (episode, tick, channel) and use the units of the recurrence state.
    """
    if is_scan_enabled:
        return linear_scan(keep, drive, initial, log_keep=log_keep)
    if keep is None:
        assert log_keep is not None
        keep = log_keep.exp()
    return linear_scan_loop(keep, drive, initial)


def _fade_log_keep(fades_s: Sequence[float], device: Device) -> Tensor:
    return torch.tensor(
        [-TICK_PERIOD_S / fade_s for fade_s in fades_s], device=device, dtype=torch.float32
    )


def slow_fades(
    channels: Tensor, fades_s: Sequence[float] = FADES_S, *, is_scan_enabled: bool = True
) -> Tensor:
    """Return bias-corrected exponential averages in fade-major order.

    Parameters
    ----------
    channels : Tensor
        Float input (episode, tick, channel), in normalised channel units.
    fades_s : sequence of float
        Time constants in seconds.
    is_scan_enabled : bool
        Use the parallel scan. False selects the G0 sequential fallback.

    Returns
    -------
    Tensor
        Float32 (episode, tick, fade * channel), in input units.
    """
    averages, _ = fades_chunk(channels, None, 0, fades_s, is_scan_enabled=is_scan_enabled)
    return averages


def fades_chunk(  # noqa: PLR0913 - the traced path supplies the precomputed log keeps
    channels: Tensor,
    initial: Tensor | None,
    start_tick: int | Tensor,
    fades_s: Sequence[float] = FADES_S,
    *,
    is_scan_enabled: bool = True,
    log_keep: Tensor | None = None,
) -> tuple[Tensor, Tensor]:
    """Return float32 averages and the last uncorrected state in channel units.

    Channels are (episode, tick, channel). Averages are (episode, tick,
    fade * channel) and the initial and last state are (episode, fade * channel).
    The starting tick can be shared or given as one integer tensor entry per episode.
    """
    with no_amp(channels):
        channels = channels.float()
        episode_count, tick_count, channel_count = channels.shape
        if log_keep is None:
            log_keep = _fade_log_keep(fades_s, channels.device)
        fade_count = len(fades_s)
        width = fade_count * channel_count
        drive = (-torch.expm1(log_keep)).view(1, 1, fade_count, 1) * channels.unsqueeze(2)
        state = recurrence(
            None,
            drive.reshape(episode_count, tick_count, width),
            initial,
            # expand, not repeat_interleave: a traced export keeps no CPU size tensor (2 Dec).
            log_keep=log_keep.view(fade_count, 1)
            .expand(fade_count, channel_count)
            .reshape(1, 1, width),
            is_scan_enabled=is_scan_enabled,
        )
        if isinstance(start_tick, Tensor):
            offsets = torch.ones_like(channels[..., :1]).cumsum(1)
            ticks = start_tick.view(-1, 1, 1) + offsets
        else:
            ticks = torch.arange(
                start_tick + 1,
                start_tick + tick_count + 1,
                device=channels.device,
                dtype=torch.float32,
            ).view(1, tick_count, 1)
        correction = -torch.expm1(log_keep * ticks)
        averages = (
            state.view(episode_count, tick_count, fade_count, channel_count)
            / correction.unsqueeze(-1)
        ).reshape(episode_count, tick_count, width)
        return averages, state[:, -1]


def fades_step(
    state: Tensor | None, channels: Tensor, tick_index: int, fades_s: Sequence[float] = FADES_S
) -> tuple[Tensor, Tensor]:
    """Advance the fade bank for float channels (episode, channel).

    Return state and corrected averages, both float32 tensors with shape
    (episode, fade * channel) and the same units as the input.
    """
    with no_amp(channels):
        channels = channels.float()
        log_keep = _fade_log_keep(fades_s, channels.device)
        channel_count = channels.shape[1]
        update_weight = (-torch.expm1(log_keep)).repeat_interleave(channel_count)
        repeated_channels = channels.repeat(1, len(fades_s))
        # Updating the difference avoids rounding the keep of slow fades.
        state = (
            update_weight * repeated_channels
            if state is None
            else state + update_weight * (repeated_channels - state)
        )
        correction = (-torch.expm1(log_keep * (tick_index + 1))).repeat_interleave(channel_count)
        return state, state / correction


class CausalConv(nn.Module):
    """One-dimensional convolution with zero history at each episode start."""

    def __init__(
        self,
        input_width: int,
        output_width: int,
        kernel_ticks: int,
        *,
        dilation: int = 1,
        groups: int = 1,
    ) -> None:
        super().__init__()
        self.padding_ticks = (kernel_ticks - 1) * dilation
        self.conv = nn.Conv1d(
            input_width, output_width, kernel_ticks, dilation=dilation, groups=groups
        )

    def forward(self, channels: Tensor) -> Tensor:
        """Convolve float (episode, tick, input channel) to (episode, tick, output channel)."""
        convolved = self.conv(functional.pad(channels.transpose(1, 2), (self.padding_ticks, 0)))
        return convolved.transpose(1, 2)

    def zero_state(self, episode_count: int, reference: Tensor) -> Tensor:
        """Clear float history (episode, input channel, padding tick) on the reference device."""
        return reference.new_zeros(episode_count, self.conv.in_channels, self.padding_ticks)

    def step(self, channels: Tensor, history: Tensor) -> tuple[Tensor, Tensor]:
        """Convolve float (episode, input channel) and return the output and next history."""
        window = torch.cat([history.to(channels.dtype), channels.unsqueeze(-1)], -1)
        return self.conv(window)[..., 0], window[..., 1:]

    def chunk(self, channels: Tensor, history: Tensor) -> tuple[Tensor, Tensor]:
        """Convolve float (episode, tick, input channel) with the carried history."""
        window = torch.cat([history.to(channels.dtype), channels.transpose(1, 2)], -1)
        history_start = window.shape[-1] - self.padding_ticks
        return self.conv(window).transpose(1, 2), window[..., history_start:]


def gather_rows(channels: Tensor, ages_ticks: Tensor) -> Tensor:
    """Gather (episode, tick, age, channel) from float (episode, tick, channel).

    Ages are a vector of tick offsets. The result keeps the input units
    and dtype, with zero history before the episode start.
    """
    tick_count = channels.shape[1]
    indices = torch.arange(tick_count, device=channels.device).view(tick_count, 1)
    indices = indices - ages_ticks.long().view(1, -1)
    return channels[:, indices.clamp_min(0)] * (indices >= 0).view(1, tick_count, -1, 1).to(
        channels.dtype
    )


def ring_rows(
    history: Tensor, channels: Tensor, ages_ticks: Tensor, tick_index: int
) -> tuple[Tensor, Tensor]:
    """Advance float (episode, depth, channel) history and read (episode, age, channel).

    The history dtype and input units are preserved. Ages are tick offsets.
    """
    history = torch.cat([history[:, 1:], channels.unsqueeze(1).to(history.dtype)], 1)
    depth_ticks = history.shape[1]
    is_available = (ages_ticks.long() <= tick_index).to(history.dtype).view(1, -1, 1)
    return history, history[:, depth_ticks - 1 - ages_ticks.long()] * is_available


def mha(
    attention: nn.MultiheadAttention,
    queries: Tensor,
    keys_values: Tensor,
    is_visible: Tensor | None = None,
    *,
    is_causal: bool = False,
) -> Tensor:
    """Apply attention projections to float (episode, token, embedding) tensors.

    The boolean mask (episode, key token) is True for visible keys.
    Return (episode, query token, embedding) in the projection dtype.
    """
    width, head_count = attention.embed_dim, attention.num_heads
    weight, bias = attention.in_proj_weight, attention.in_proj_bias
    assert bias is not None
    query = functional.linear(queries, weight[:width], bias[:width])
    key = functional.linear(keys_values, weight[width : 2 * width], bias[width : 2 * width])
    value = functional.linear(keys_values, weight[2 * width :], bias[2 * width :])
    episode_count, query_count, key_count = queries.shape[0], queries.shape[1], keys_values.shape[1]
    query, key, value = (
        tensor.reshape(episode_count, -1, head_count, width // head_count).transpose(1, 2)
        for tensor in (query, key, value)
    )
    mask = None if is_visible is None else is_visible.view(episode_count, 1, 1, key_count)
    attended = functional.scaled_dot_product_attention(
        query, key, value, attn_mask=mask, is_causal=is_causal and mask is None
    )
    return attention.out_proj(attended.transpose(1, 2).reshape(episode_count, query_count, width))


class PreNormLayer(nn.Module):
    """Pre-norm attention and ReLU feed-forward layer with PyTorch state keys."""

    def __init__(self, width: int, head_count: int, feedforward_width: int) -> None:
        super().__init__()
        self.self_attn = nn.MultiheadAttention(width, head_count, batch_first=True)
        self.linear1, self.linear2 = nn.Linear(width, feedforward_width), nn.Linear(
            feedforward_width, width
        )
        self.norm1, self.norm2 = nn.LayerNorm(width), nn.LayerNorm(width)

    def _feedforward(self, features: Tensor) -> Tensor:
        return features + self.linear2(functional.relu(self.linear1(self.norm2(features))))

    def forward(
        self, features: Tensor, is_visible: Tensor | None = None, *, is_causal: bool = False
    ) -> Tensor:
        """Transform float (episode, token, embedding), with an optional visible-key mask."""
        normalised = self.norm1(features)
        return self._feedforward(
            features + mha(self.self_attn, normalised, normalised, is_visible, is_causal=is_causal)
        )

    def step(self, features: Tensor, cache: KeyValueCache | None) -> tuple[Tensor, KeyValueCache]:
        """Advance float (episode, 1, embedding) and its causal key/value cache.

        Each cache tensor has shape (episode, head, ticks cached, head width).
        """
        return self.chunk(features, cache)

    def chunk(
        self, features: Tensor, cache: KeyValueCache | None, *, is_efficient: bool = False
    ) -> tuple[Tensor, KeyValueCache]:
        """Advance float (episode, tick, embedding) with a causal key/value cache."""
        attention = self.self_attn
        width, head_count = attention.embed_dim, attention.num_heads
        episode_count, tick_count = features.shape[:2]
        normalised = self.norm1(features)
        query, key, value = functional.linear(
            normalised, attention.in_proj_weight, attention.in_proj_bias
        ).chunk(3, -1)
        query, key, value = (
            tensor.reshape(episode_count, tick_count, head_count, width // head_count).transpose(
                1, 2
            )
            for tensor in (query, key, value)
        )
        if cache is not None:
            key, value = torch.cat([cache[0], key], 2), torch.cat([cache[1], value], 2)
        # A rectangular causal mask must align the queries with the newest keys.
        mask = None
        if tick_count > 1 and cache is not None:
            mask = _cached_attention_mask(query, key, is_efficient=is_efficient)
        attended = functional.scaled_dot_product_attention(
            query, key, value, attn_mask=mask, is_causal=tick_count > 1 and cache is None
        )
        attended = attention.out_proj(
            attended.transpose(1, 2).reshape(episode_count, tick_count, width)
        )
        return self._feedforward(features + attended), (key, value)


def _cached_attention_mask(query: Tensor, key: Tensor, *, is_efficient: bool) -> Tensor:
    """Align float queries with the newest keys without a dense GPU mask when enabled."""
    if is_efficient:
        from torch.nn.attention.bias import causal_lower_right  # noqa: PLC0415

        return causal_lower_right(query.shape[2], key.shape[2])
    key_ticks = torch.arange(key.shape[2], device=key.device)
    return key_ticks.unsqueeze(0) <= key_ticks[-query.shape[2] :].unsqueeze(1)


class Encoder(nn.Module):
    """Stack attention layers under the original TransformerEncoder key path."""

    def __init__(self, layers: Iterable[PreNormLayer]) -> None:
        super().__init__()
        self.layers = nn.ModuleList(layers)

    def forward(
        self, features: Tensor, is_visible: Tensor | None = None, *, is_causal: bool = False
    ) -> Tensor:
        """Transform float (episode, token, embedding), preserving its axes."""
        for layer in self.layers:
            features = layer(features, is_visible, is_causal=is_causal)
        return features
