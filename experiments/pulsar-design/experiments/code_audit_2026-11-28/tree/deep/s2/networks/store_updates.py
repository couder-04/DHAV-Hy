"""Learned evidence sums with optional decay and surprise updates."""

from dataclasses import dataclass
from math import isfinite

import torch
from torch import Tensor

from deep.s2.networks.blocks import recurrence

type EvidenceState = tuple[Tensor, Tensor]
type StoreState = tuple[EvidenceState, EvidenceState | None]

CONSTANT_HEADS = (
    "rolling",
    "resistance",
    "air_drag",
    "cmd_delay_ms",
    "obs_delay_ms",
    "payload_z",
    "grip",
    "motor",
    "payload",
    "stickiness",
    "battery_r",
    "tick_s",
)
GROUND_HEADS = ("grip", "rolling", "resistance", "sinkage", "slope", "side_slope", "stickiness")


def positive_option(value: float | None, name: str) -> float | None:
    """Check an optional positive, finite network setting."""
    if value is not None and (type(value) not in (int, float) or not isfinite(value) or value <= 0):
        raise ValueError(f"net.{name} must be positive and finite or null")
    return value


@dataclass(frozen=True)
class StoreUpdates:
    """Decay constants in seconds and dimensionless surprise threshold."""

    leak_s: float | None = None
    fast_s: float | None = None
    surprise_k: float | None = None
    leak_columns: tuple[bool, ...] = ()

    @classmethod
    def from_options(cls, extra: dict, store_names: list[str]) -> "StoreUpdates":
        """Read learning rules and the mask for the slow-store decay."""
        scope = extra.get("store_leak_scope", "all")
        if scope not in ("all", "ground_heads") or (scope == "ground_heads" and not store_names):
            raise ValueError("net.store_leak_scope must be all, or ground_heads with W4")
        return cls(
            positive_option(extra.get("store_leak_s"), "store_leak_s"),
            positive_option(extra.get("store_fast_s"), "store_fast_s"),
            positive_option(extra.get("store_surprise_k"), "store_surprise_k"),
            tuple(name in GROUND_HEADS for name in store_names) if scope == "ground_heads" else (),
        )


def evidence_sums(
    weight: Tensor,
    reading: Tensor,
    state: EvidenceState | None,
    periods_s: Tensor | None,
    settings: StoreUpdates,
) -> EvidenceState:
    """Return float32 precision and weighted sum, each (episode, tick, store)."""
    initial = (
        state
        if state is not None
        else (torch.ones_like(weight[:, 0]), torch.zeros_like(weight[:, 0]))
    )
    weighted_reading = weight * reading
    if settings.leak_s is None and settings.surprise_k is None:
        return (
            initial[0].unsqueeze(1) + weight.cumsum(1),
            initial[1].unsqueeze(1) + weighted_reading.cumsum(1),
        )
    keep = torch.ones_like(weight[..., :1])
    if settings.leak_s is not None:
        if periods_s is None:
            raise ValueError("recorded tick periods are required for store decay")
        keep = torch.exp(-periods_s.unsqueeze(-1) / settings.leak_s)
        if settings.leak_columns:
            columns = torch.tensor(settings.leak_columns, device=weight.device)
            keep = torch.where(columns, keep, 1.0)
    keep = keep.expand_as(weight)
    if settings.surprise_k is None:
        joint = recurrence(
            torch.cat([keep, keep], -1),
            torch.cat([weight, weighted_reading], -1),
            torch.cat(initial, -1),
        )
        precision, weighted_sum = joint.chunk(2, -1)
        return precision, weighted_sum
    return surprise_sums(weight, reading, keep, initial, settings.surprise_k)


def surprise_sums(
    weight: Tensor, reading: Tensor, keep: Tensor, state: EvidenceState, threshold: float
) -> EvidenceState:
    """Read the prior before decay and shrink both sums before adding new evidence."""
    precision, weighted_sum = state
    precision_steps, weighted_steps = [], []
    for tick_weight, tick_reading, tick_keep in zip(
        weight.unbind(1), reading.unbind(1), keep.unbind(1), strict=True
    ):
        safe_precision = precision.clamp_min(torch.finfo(precision.dtype).tiny)
        is_surprise = (tick_reading - weighted_sum / safe_precision).abs() > (
            threshold * safe_precision.rsqrt()
        )
        carry = tick_keep * torch.where(is_surprise, 0.25, 1.0)
        precision = carry * precision + tick_weight
        weighted_sum = carry * weighted_sum + tick_weight * tick_reading
        precision_steps.append(precision)
        weighted_steps.append(weighted_sum)
    return torch.stack(precision_steps, 1), torch.stack(weighted_steps, 1)
