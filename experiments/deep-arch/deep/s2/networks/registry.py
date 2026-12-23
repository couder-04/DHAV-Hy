"""Stage 2 registry and parameter-budget solver."""

import json
from collections.abc import Callable, Iterable
from dataclasses import dataclass, replace
from functools import lru_cache
from typing import Any

import torch

from deep.s2.networks.attention import AttnFull
from deep.s2.networks.base import Base
from deep.s2.networks.config import GuesserConfig
from deep.s2.networks.gru import MTGRU, MTGRUSpread
from deep.s2.networks.lru import LRU, LRUWide
from deep.s2.networks.mlp import MLP5
from deep.s2.networks.tcn import TCN, TCNStore
from deep.s2.networks.tokens import Tokens

TARGET, TOL = 400_000, 0.05


@dataclass(frozen=True)
class ArchSpec:
    """Arm class and its participation in the screen and streaming parity gate."""

    model_class: Callable[[GuesserConfig, int, float], Base[Any]]
    is_screened: bool
    requires_parity: bool
    note: str


ARCHS = {
    "tcn": ArchSpec(TCN, True, True, "A: dilated causal convs + 4 slow averages"),
    "tcn_store": ArchSpec(
        TCNStore, True, True, "A + learned evidence stores (b/P, 1/sqrt P, log P)"
    ),
    "mtgru": ArchSpec(MTGRU, True, True, "B: fast GRU -> slow GRU, slow keep 2 s at the start"),
    "mtgru_spread": ArchSpec(MTGRUSpread, True, True, "B with slow fades log-spaced 0.2-20 s"),
    "lru": ArchSpec(LRU, True, True, "C: 3 gated diagonal recurrences (scan), gate range 2x"),
    "lru_wide": ArchSpec(LRUWide, True, True, "C with the gate range doubled (4x)"),
    "tok": ArchSpec(Tokens, True, True, "D: 22 tokens per step, 2 attention layers, 8 queries"),
    "mlp5": ArchSpec(MLP5, False, True, "baseline: 5 newest frames -> MLP (listed apart)"),
    "attn_full": ArchSpec(
        AttnFull, False, False, "offline reference: whole-episode causal attention (listed apart)"
    ),
}


def _weight_count(name: str, config: GuesserConfig, feature_width: int, scale: float) -> int:
    # Losses import the network types during initialisation.
    from deep.s2.losses import parameter_count  # noqa: PLC0415

    with torch.device("meta"):
        return parameter_count(ARCHS[name].model_class(config, feature_width, scale))


@lru_cache(maxsize=256)
def _solve(name: str, config_key: str, feature_width: int) -> float:
    config = GuesserConfig.from_dict(json.loads(config_key))
    lower, upper = 0.05, 8.0
    for _ in range(40):
        # Width rounding makes the weight count a step function of the scale.
        midpoint = 0.5 * (lower + upper)
        if _weight_count(name, config, feature_width, midpoint) < TARGET:
            lower = midpoint
        else:
            upper = midpoint
    return min(
        (lower, upper),
        key=lambda scale: abs(_weight_count(name, config, feature_width, scale) - TARGET),
    )


def solve_scale(config: GuesserConfig, feature_width: int = 0, name: str | None = None) -> float:
    """Return the width scale whose parameter count is closest to the screen budget."""
    name = name or config.extra["arch"]
    saved = config.to_dict()
    saved["extra"] = {key: value for key, value in saved["extra"].items() if key != "scale"}
    return _solve(name, json.dumps(saved, sort_keys=True, default=str), feature_width)


def build(config: GuesserConfig, feature_width: int) -> Base[Any]:
    """Build the configured arm and write the resolved scale back for checkpointing."""
    name = config.extra["arch"]
    spec = ARCHS[name]
    scale = config.extra.get("scale")
    if scale is None:
        scale = solve_scale(config, feature_width, name) if spec.is_screened else 1.0
    # Preserve the original caller-visible write-back and leave prior extra dict aliases intact.
    object.__setattr__(config, "extra", {**config.extra, "scale": float(scale)})
    return spec.model_class(config, feature_width, float(scale))


def weight_counts(
    config: GuesserConfig, feature_width: int = 0, names: Iterable[str] | None = None
) -> dict[str, tuple[int, float, bool]]:
    """Return (parameters, width scale, screened) per arm using the meta device."""
    counts = {}
    for name in names or ARCHS:
        extra = {key: value for key, value in config.extra.items() if key != "scale"} | {
            "arch": name
        }
        arm_config = replace(config, extra=extra)
        is_screened = ARCHS[name].is_screened
        scale = solve_scale(arm_config, feature_width, name) if is_screened else 1.0
        counts[name] = (_weight_count(name, arm_config, feature_width, scale), scale, is_screened)
    return counts
