"""Learned evidence sums with optional decay and surprise updates."""

from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from math import isfinite

import numpy as np
import torch
from torch import Tensor

from deep.s2.networks.blocks import recurrence

SURPRISE_RULES = ("round2", "fixed")
SURPRISE_SHRINK = 0.25  # D34: P <- P/4, b <- b/4 on a surprise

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
    surprise_rule: str = "round2"
    is_surprise_fused: bool = False

    @classmethod
    def from_options(cls, extra: dict, store_names: list[str]) -> "StoreUpdates":
        """Read learning rules and the mask for the slow-store decay."""
        scope = extra.get("store_leak_scope", "all")
        if scope not in ("all", "ground_heads") or (scope == "ground_heads" and not store_names):
            raise ValueError("net.store_leak_scope must be all, or ground_heads with W4")
        rule = extra.get("store_surprise_rule", "round2")
        if rule not in SURPRISE_RULES:
            raise ValueError(f"net.store_surprise_rule must be one of {SURPRISE_RULES}")
        is_fused = extra.get("store_surprise_fused", False)
        if type(is_fused) is not bool:
            raise ValueError("net.store_surprise_fused must be true or false")
        return cls(
            positive_option(extra.get("store_leak_s"), "store_leak_s"),
            positive_option(extra.get("store_fast_s"), "store_fast_s"),
            positive_option(extra.get("store_surprise_k"), "store_surprise_k"),
            tuple(name in GROUND_HEADS for name in store_names) if scope == "ground_heads" else (),
            rule,
            is_fused,
        )


def evidence_sums(  # noqa: PLR0913 - streaming supplies the device-local mask
    weight: Tensor,
    reading: Tensor,
    state: EvidenceState | None,
    periods_s: Tensor | None,
    settings: StoreUpdates,
    *,
    leak_columns: Tensor | None = None,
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
            if leak_columns is None:
                leak_columns = torch.tensor(settings.leak_columns, device=weight.device)
            keep = torch.where(leak_columns, keep, 1.0)
    keep = keep.expand_as(weight)
    if settings.surprise_k is None:
        joint = recurrence(
            torch.cat([keep, keep], -1),
            torch.cat([weight, weighted_reading], -1),
            torch.cat(initial, -1),
        )
        precision, weighted_sum = joint.chunk(2, -1)
        return precision, weighted_sum
    if settings.is_surprise_fused:
        return fused_surprise_sums(
            weight,
            reading,
            keep,
            initial,
            SurpriseTest(settings.surprise_k, settings.surprise_rule),
        )
    return surprise_sums(
        weight, reading, keep, initial, SurpriseTest(settings.surprise_k, settings.surprise_rule)
    )


@dataclass(frozen=True)
class SurpriseTest:
    """Dimensionless surprise threshold k and the test rule ("round2" or "fixed", D34)."""

    threshold: float
    rule: str = "round2"


def _surprise_bound(threshold: float, rule: str, precision, weight):  # noqa: ANN001, ANN202
    """Return the reading-distance bound of the surprise test (torch or numpy arrays).

    round2: k / sqrt(P). fixed (D34): k sqrt(1/w + 1/P), the spread of reading minus mean.
    """
    if rule == "fixed":
        return threshold * (1.0 / weight + 1.0 / precision) ** 0.5
    return threshold * precision**-0.5


def surprise_sums(
    weight: Tensor, reading: Tensor, keep: Tensor, state: EvidenceState, test: SurpriseTest
) -> EvidenceState:
    """Read the prior before decay and shrink both sums before adding new evidence.

    The per-tick reference loop: precision and weighted sum (episode, tick, store), float32.
    """
    precision, weighted_sum = state
    precision_steps, weighted_steps = [], []
    for tick_weight, tick_reading, tick_keep in zip(
        weight.unbind(1), reading.unbind(1), keep.unbind(1), strict=True
    ):
        safe_precision = precision.clamp_min(torch.finfo(precision.dtype).tiny)
        safe_weight = tick_weight.clamp_min(torch.finfo(tick_weight.dtype).tiny)
        is_surprise = (tick_reading - weighted_sum / safe_precision).abs() > _surprise_bound(
            test.threshold, test.rule, safe_precision, safe_weight
        )
        carry = tick_keep * torch.where(is_surprise, SURPRISE_SHRINK, 1.0)
        precision = carry * precision + tick_weight
        weighted_sum = carry * weighted_sum + tick_weight * tick_reading
        precision_steps.append(precision)
        weighted_steps.append(weighted_sum)
    return torch.stack(precision_steps, 1), torch.stack(weighted_steps, 1)


def surprise_mask(
    weight: Tensor, reading: Tensor, keep: Tensor, state: EvidenceState, test: SurpriseTest
) -> Tensor:
    """Return the bool reset mask (episode, tick, store) of the surprise test, without gradient.

    A float32 numpy scan over ticks (the loop's dtype and order of operations, so borderline
    readings get the same decision), vectorised over (episode, store): a few ms per 600-tick chunk
    where the autograd loop took most of an update (round 2: 1.1 updates/s).
    """
    weights, readings, keeps = (
        values.detach().float().cpu().numpy() for values in (weight, reading, keep)
    )
    precision = state[0].detach().float().cpu().numpy().copy()
    weighted_sum = state[1].detach().float().cpu().numpy().copy()
    tiny = np.finfo(np.float32).tiny
    mask = np.zeros(weights.shape, bool)
    for tick in range(weights.shape[1]):
        safe_precision = np.maximum(precision, tiny)
        safe_weight = np.maximum(weights[:, tick], tiny)
        bound = _surprise_bound(test.threshold, test.rule, safe_precision, safe_weight)
        is_surprise = np.abs(readings[:, tick] - weighted_sum / safe_precision) > bound
        carry = keeps[:, tick] * np.where(is_surprise, np.float32(SURPRISE_SHRINK), np.float32(1))
        precision = carry * precision + weights[:, tick]
        weighted_sum = carry * weighted_sum + weights[:, tick] * readings[:, tick]
        mask[:, tick] = is_surprise
    return torch.from_numpy(mask).to(weight.device)


_SURPRISE_MASKS: ContextVar[list[Tensor] | None] = ContextVar("surprise_masks", default=None)


@contextmanager
def collect_surprise_masks() -> Iterator[list[Tensor]]:
    """Capture fused W2 decisions for diagnostic inference, in episode/tick/store order."""
    masks: list[Tensor] = []
    token = _SURPRISE_MASKS.set(masks)
    try:
        yield masks
    finally:
        _SURPRISE_MASKS.reset(token)


def fused_surprise_sums(
    weight: Tensor, reading: Tensor, keep: Tensor, state: EvidenceState, test: SurpriseTest
) -> EvidenceState:
    """Return the same sums as `surprise_sums`: mask by a no-grad scan, values by `recurrence`.

    The loop passes no gradient through the comparison, so with the mask fixed the sums are a
    linear recurrence with carry = keep x (1/4 on a surprise) and the gradients agree.
    """
    mask = surprise_mask(weight, reading, keep, state, test)
    captured = _SURPRISE_MASKS.get()
    if captured is not None:
        captured.append(mask)
    carry = keep * torch.where(mask, SURPRISE_SHRINK, 1.0).to(keep.dtype)
    joint = recurrence(
        torch.cat([carry, carry], -1),
        torch.cat([weight, weight * reading], -1),
        torch.cat(state, -1),
    )
    precision, weighted_sum = joint.chunk(2, -1)
    return precision, weighted_sum
