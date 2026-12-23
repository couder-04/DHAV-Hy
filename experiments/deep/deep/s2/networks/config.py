"""Network configuration with the field names stored in Stage 2 checkpoints."""

import math
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from typing import Any, Self

from torch import nn

ACTIVATIONS = {"elu": nn.ELU, "relu": nn.ReLU, "silu": nn.SiLU, "tanh": nn.Tanh}
LOG_SIGMA_RANGE = (-7.0, 5.0)


@dataclass(frozen=True)
class GuesserConfig:
    """Feature, head and architecture options shared by Stage 2 models."""

    n_in: int
    n_ch: int
    kinds: list[str]
    slices: dict[str, tuple[int, int]]
    n_raw: int = 10
    n_thin: int = 8
    hidden: tuple[int, ...] = (256, 128)
    act: str = "elu"
    arch: str = "mlp"
    h2_filters: int = 0
    h2_kernels: tuple[int, ...] = (2, 3, 5)
    h5_summary: int = 0
    h5_hidden: int = 128
    h5_weight: float = 0.5
    mdn: int = 0
    learned_fill: bool = False
    attn_d: int = 64
    attn_head_hidden: int = 64
    temporal: str = ""
    gru_hidden: int = 64
    ema_fades: tuple[float, ...] = (1.0, 3.0)
    n_next: int = 38
    n_act: int = 16
    sigma_floor: list[float] | None = None
    extra: dict[str, Any] = field(default_factory=dict)
    spike_heads: list[str] | str | None = None
    sigma_floor_fraction: float | None = None
    spike_positions: tuple[int, ...] = ()

    def __post_init__(self) -> None:
        """Validate optional head settings and the resolved Gaussian positions."""
        validate_spike_heads(self.spike_heads)
        fraction = self.sigma_floor_fraction
        if fraction is not None and (
            type(fraction) not in (int, float) or not math.isfinite(fraction) or fraction <= 0
        ):
            raise ValueError("net.sigma_floor_fraction must be positive and finite")
        positions = tuple(self.spike_positions)
        if positions != tuple(sorted(set(positions))) or any(
            type(position) is not int or not 0 <= position < self.kinds.count("gauss")
            for position in positions
        ):
            raise ValueError("spike_positions must be sorted, distinct Gaussian output positions")
        if self.mdn and (self.spike_heads or positions):
            raise ValueError("net.mdn cannot be combined with spike heads")
        object.__setattr__(self, "spike_positions", positions)

    @classmethod
    def from_dict(cls, saved_fields: Mapping[str, Any]) -> Self:
        """Read the original checkpoint fields, using defaults for omitted fields."""
        return cls(**saved_fields)

    def to_dict(self) -> dict[str, Any]:
        """Return a detached copy of the fields under their checkpoint names."""
        saved = asdict(self)
        for name in ("spike_heads", "sigma_floor_fraction", "spike_positions"):
            if not saved[name]:
                saved.pop(name)
        return saved


def validate_spike_heads(requested: list[str] | str | None) -> None:
    """Check the public spike selection format before resolving it against labels."""
    if requested is None or requested == "auto":
        return
    if (
        not isinstance(requested, list)
        or any(not isinstance(name, str) or not name for name in requested)
        or len(set(requested)) != len(requested)
    ):
        raise ValueError("net.spike_heads must be null, 'auto', or a list of distinct head names")
