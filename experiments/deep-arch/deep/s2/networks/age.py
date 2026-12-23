"""Sequence age features for batch and streaming episode networks."""

import math

import torch
from torch import Tensor

TICK_PERIOD_S = 0.02
AGE_CAP_S = 12.0
AGE_MODES = ("default", "capped_12s", "none")


def age_seconds(elapsed_s: Tensor, age_mode: str) -> Tensor:
    """Apply the configured age mode to floating elapsed seconds of any shape."""
    if age_mode == "none":
        return torch.zeros_like(elapsed_s)
    if age_mode == "capped_12s":
        return elapsed_s.clamp_max(AGE_CAP_S)
    return elapsed_s


def log_age(
    episode_count: int,
    tick_count: int,
    device: torch.device | str,
    dtype: torch.dtype = torch.float32,
    *,
    age_mode: str = "default",
) -> Tensor:
    """Return unitless log age (episode, tick, 1) in the requested dtype."""
    elapsed_s = torch.arange(tick_count, device=device, dtype=dtype) * TICK_PERIOD_S
    return (
        torch.log1p(age_seconds(elapsed_s, age_mode))
        .view(1, tick_count, 1)
        .expand(episode_count, tick_count, 1)
    )


def age_step(
    episode_count: int,
    tick_index: int,
    device: torch.device | str,
    dtype: torch.dtype = torch.float32,
    *,
    age_mode: str = "default",
) -> Tensor:
    """Return unitless log age for one tick, (episode, 1) in the requested dtype."""
    elapsed_s = tick_index * TICK_PERIOD_S
    if age_mode == "none":
        elapsed_s = 0.0
    elif age_mode == "capped_12s":
        elapsed_s = min(elapsed_s, AGE_CAP_S)
    return torch.full((episode_count, 1), math.log1p(elapsed_s), device=device, dtype=dtype)


def update_age_columns(
    channels: Tensor,
    columns: list[int],
    means: Tensor,
    age_mode: str,
    *,
    elapsed_s: Tensor | None = None,
) -> Tensor:
    """Apply the clock to raw age columns of float (..., channel) inputs.

    Columns hold seconds and unitless log age, respectively. The optional
    float32 (tick,) elapsed seconds replace the episode clock during stitching.
    """
    if not columns or (elapsed_s is None and age_mode == "default"):
        return channels
    seconds_column, log_column = columns
    channels = channels.clone()
    if age_mode == "none":
        # Encoding the channel mean makes both normalized inputs exactly zero.
        channels[..., columns] = means[columns].to(channels.dtype)
    elif elapsed_s is not None:
        elapsed_s = age_seconds(elapsed_s, age_mode)
        channels[..., seconds_column] = elapsed_s
        channels[..., log_column] = torch.log1p(elapsed_s)
    else:
        channels[..., seconds_column].clamp_max_(AGE_CAP_S)
        channels[..., log_column].clamp_max_(math.log1p(AGE_CAP_S))
    return channels
