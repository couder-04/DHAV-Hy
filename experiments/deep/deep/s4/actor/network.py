"""B0 actor: MLP 512-256-128 ELU (D100) feeding a tanh-squashed Gaussian with capped spread.

The spread is a free value per action in action units (sigma_a), held between a floor and
the group cap of `SpreadCapSchedule`; the Gaussian of z uses sigma_z = sigma_a / B, so
B sigma_z, the spread G21 reads, never exceeds the cap.
"""

import math
from collections.abc import Sequence
from dataclasses import dataclass

import torch
from torch import Tensor, nn

from deep.s4.actor.distribution import TanhGaussian
from deep.s4.critic.network import build_mlp

ACTOR_HIDDEN_SIZES = (512, 256, 128)  # D100: B0 actor MLP 512-256-128, ELU


@dataclass(frozen=True)
class ActionLayout:
    """Per-action bound (action units) and group (wheel or leg), in policy order.

    Attributes
    ----------
    action_bounds : tuple[float, ...]
        Bound B of each action: a = B tanh(z).
    is_wheel : tuple[bool, ...]
        True for wheel actions (wheel cap), False for leg actions (leg cap).
    """

    action_bounds: tuple[float, ...]
    is_wheel: tuple[bool, ...]

    def __post_init__(self) -> None:
        """Check one bound and one group per action."""
        if len(self.action_bounds) != len(self.is_wheel) or min(self.action_bounds) <= 0:
            raise ValueError("need one positive bound and one group flag per action")

    @property
    def action_count(self) -> int:
        """Number of actions."""
        return len(self.action_bounds)


@dataclass(frozen=True, kw_only=True)
class ActorConfig:
    """Actor settings.

    Attributes
    ----------
    initial_action_std : float
        Spread of every action at initialisation, action units. Required.
    action_std_floor : float
        Smallest spread, so exploration never collapses (s4-st-q5 section 3). Required.
    hidden_sizes : tuple[int, ...]
        MLP widths; D100 sets 512-256-128 (arm 5-3 tests 512-512-256).
    """

    initial_action_std: float
    action_std_floor: float
    hidden_sizes: tuple[int, ...] = ACTOR_HIDDEN_SIZES


class SquashedGaussianActor(nn.Module):
    """MLP mean of z, a free per-action log spread, and per-group spread caps (buffers)."""

    def __init__(self, observation_size: int, layout: ActionLayout, config: ActorConfig) -> None:
        super().__init__()
        self.trunk = build_mlp(observation_size, config.hidden_sizes)
        self.mean_head = nn.Linear(config.hidden_sizes[-1], layout.action_count)
        self.log_action_std = nn.Parameter(
            torch.full((layout.action_count,), math.log(config.initial_action_std))
        )
        self.action_std_floor = config.action_std_floor
        self.register_buffer("action_bounds", torch.tensor(layout.action_bounds))
        self.register_buffer("is_wheel", torch.tensor(layout.is_wheel))
        self.register_buffer("action_std_caps", torch.full((layout.action_count,), torch.inf))

    def set_spread_caps(self, leg_cap: float, wheel_cap: float) -> None:
        """Set the per-action spread caps (action units) from the two group caps."""
        caps = torch.where(self.is_wheel, wheel_cap, leg_cap).to(self.action_std_caps)
        self.action_std_caps.copy_(caps)

    def action_std(self) -> Tensor:
        """Return float32 (action_count,) spread in action units, between floor and cap."""
        capped = torch.minimum(self.log_action_std.exp(), self.action_std_caps)
        return capped.clamp(min=self.action_std_floor)

    def forward(self, observations: Tensor) -> TanhGaussian:
        """Return the action distribution for float32 (batch, observation_size) inputs."""
        mean = self.mean_head(self.trunk(observations))
        pre_squash_std = (self.action_std() / self.action_bounds).expand_as(mean)
        return TanhGaussian(mean, pre_squash_std, self.action_bounds)

    def latent(self, observations: Tensor) -> Tensor:
        """Return float32 (batch, hidden_sizes[-1]) trunk output, the input of the mean head.

        Arm 4-1 (Aux-PPO, D97) puts its auxiliary heads here, so their loss trains the trunk.
        """
        return self.trunk(observations)

    def act_deterministic(self, observations: Tensor) -> Tensor:
        """Return the exported (mean) actions, float32 (batch, action_count)."""
        return self(observations).deterministic_actions()


def parameter_count(module: nn.Module, *, skip_prefixes: Sequence[str] = ()) -> int:
    """Count trainable parameters, e.g. to check the actor stays under ~1 M (D98)."""
    return sum(
        parameter.numel()
        for name, parameter in module.named_parameters()
        if not name.startswith(tuple(skip_prefixes))
    )
