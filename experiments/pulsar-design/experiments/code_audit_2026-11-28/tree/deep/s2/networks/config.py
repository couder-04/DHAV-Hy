"""Network configuration with the field names stored in Stage 2 checkpoints."""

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

    @classmethod
    def from_dict(cls, saved_fields: Mapping[str, Any]) -> Self:
        """Read the original checkpoint fields, using defaults for omitted fields."""
        return cls(**saved_fields)

    def to_dict(self) -> dict[str, Any]:
        """Return a detached copy of the fields under their checkpoint names."""
        return asdict(self)
