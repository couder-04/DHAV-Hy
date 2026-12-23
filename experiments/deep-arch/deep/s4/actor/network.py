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
    mean_head_in_action_units : bool
        When True, ``mean_head`` outputs action units and is divided by ``action_bounds``
        before ``TanhGaussian``, decoupling KL sensitivity from ``action_bounds``.
    mean_head_init_scale : float or None
        When set, scale initial ``mean_head.weight`` by this positive factor and zero
        ``mean_head.bias`` so initial actions start near zero.
    """

    initial_action_std: float
    action_std_floor: float
    hidden_sizes: tuple[int, ...] = ACTOR_HIDDEN_SIZES
    project_action_std: bool = True
    mean_head_in_action_units: bool = False
    mean_head_init_scale: float | None = None

    def __post_init__(self) -> None:
        """Validate actor output scaling options."""
        if not isinstance(self.mean_head_in_action_units, bool):
            raise ValueError("actor.mean_head_in_action_units must be boolean")
        if self.mean_head_init_scale is not None and (
            not math.isfinite(self.mean_head_init_scale) or self.mean_head_init_scale <= 0.0
        ):
            raise ValueError("actor.mean_head_init_scale must be finite and positive")


class SquashedGaussianActor(nn.Module):
    """MLP mean of z, a free per-action log spread, and per-group spread caps (buffers)."""

    action_bounds: Tensor
    is_wheel: Tensor
    action_std_caps: Tensor
    input_scale: Tensor

    def __init__(self, observation_size: int, layout: ActionLayout, config: ActorConfig) -> None:
        super().__init__()
        self.trunk = build_mlp(observation_size, config.hidden_sizes)
        self.mean_head = nn.Linear(config.hidden_sizes[-1], layout.action_count)
        self.mean_head_in_action_units = config.mean_head_in_action_units
        if config.mean_head_init_scale is not None:
            with torch.no_grad():
                self.mean_head.weight.mul_(config.mean_head_init_scale)
                self.mean_head.bias.zero_()
        self.log_action_std = nn.Parameter(
            torch.full((layout.action_count,), math.log(config.initial_action_std))
        )
        self.action_std_floor = config.action_std_floor
        self.project_action_std = config.project_action_std
        if self.project_action_std and not 0 < self.action_std_floor < math.inf:
            raise ValueError("action_std_floor must be finite and positive")
        self.register_buffer("action_bounds", torch.tensor(layout.action_bounds))
        self.register_buffer("is_wheel", torch.tensor(layout.is_wheel))
        self.register_buffer("action_std_caps", torch.full((layout.action_count,), torch.inf))
        # Per-input factor applied before the trunk (5 Dec 2026): S2 hands some estimates over in
        # raw units (ms, kg, deg, N); scaling them to ~1 keeps one Adam step from moving those
        # robots' actions far more than the rest (the KL tail). Ones = the original network.
        self.register_buffer("input_scale", torch.ones(observation_size))
        self.project_spread()

    def _load_from_state_dict(
        self, state_dict: dict[str, Tensor], prefix: str, *args: object, **kwargs: object
    ) -> None:
        """Load checkpoints saved before `input_scale` existed as the unscaled network."""
        key = prefix + "input_scale"
        if key not in state_dict:
            state_dict[key] = torch.ones_like(self.input_scale)
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)

    @torch.no_grad()
    def rescale_inputs(self, scale: Tensor) -> None:
        """Multiply the input scale by ``scale`` and keep every output unchanged.

        Parameters
        ----------
        scale : Tensor
            float32 (observation_size,) positive factors. The first trunk layer's weight
            columns are divided by them, so W' (x s) = W x for every input x.
        """
        first_layer = self.trunk[0]
        scale = scale.to(self.input_scale)
        if scale.shape != self.input_scale.shape or not bool((scale > 0).all()):
            raise ValueError("scale must be positive with one factor per actor input")
        first_layer.weight.div_(scale[None, :])
        self.input_scale.mul_(scale)

    def set_spread_caps(self, leg_cap: float, wheel_cap: float) -> None:
        """Set the per-action spread caps (action units) from the two group caps."""
        caps = torch.where(self.is_wheel, wheel_cap, leg_cap).to(self.action_std_caps)
        if self.project_action_std and not bool((caps > self.action_std_floor).all()):
            raise ValueError("the action spread caps must exceed action_std_floor")
        self.action_std_caps.copy_(caps)
        self.project_spread()

    @torch.no_grad()
    def reset_action_std(self, action_std: float) -> None:
        """Set the learned spread in action units, respecting the floor and active caps."""
        self.log_action_std.fill_(math.log(max(action_std, self.action_std_floor)))
        self.project_spread()

    @torch.no_grad()
    def project_spread(self) -> None:
        """Keep the learned log spread inside the current scheduled interval."""
        if self.project_action_std:
            lower = math.log(self.action_std_floor)
            projected = torch.minimum(
                self.log_action_std.clamp_min(lower), self.action_std_caps.log()
            )
            self.log_action_std.copy_(projected)

    def action_std(self) -> Tensor:
        """Return float32 (action_count,) spread in action units, between floor and cap."""
        if self.project_action_std:
            return self.log_action_std.exp()
        capped = torch.minimum(self.log_action_std.exp(), self.action_std_caps)
        return capped.clamp(min=self.action_std_floor)

    def forward(self, observations: Tensor) -> TanhGaussian:
        """Return the action distribution for float32 (batch, observation_size) inputs."""
        mean = self.mean_head(self.trunk(observations * self.input_scale))
        if self.mean_head_in_action_units:
            mean = mean / self.action_bounds
        pre_squash_std = (self.action_std() / self.action_bounds).expand_as(mean)
        return TanhGaussian(mean, pre_squash_std, self.action_bounds)

    def latent(self, observations: Tensor) -> Tensor:
        """Return float32 (batch, hidden_sizes[-1]) trunk output, the input of the mean head.

        Arm 4-1 (Aux-PPO, D97) puts its auxiliary heads here, so their loss trains the trunk.
        """
        return self.trunk(observations * self.input_scale)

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
