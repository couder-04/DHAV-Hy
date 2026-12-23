"""Arch 3 stateless history-stacked MLP actor with TanhGaussian output.

Accepts ``history_ticks * 60`` flattened S1 frames (default ``H = 10``,
600 inputs) through an ELU MLP trunk and tanh-squashed Gaussian head,
matching ``SquashedGaussianActor``'s training interface while keeping the
parameter count strictly under 1,000,000.
"""

import math
from copy import deepcopy
from dataclasses import dataclass

import torch
from torch import Tensor, nn

from deep.s1.frame_layout import FRAME_SIZE, FRAME_SLICES
from deep.s4.actor.distribution import TanhGaussian
from deep.s4.actor.network import ActionLayout
from deep.s4.critic.network import build_mlp

DEFAULT_HISTORY_TICKS = 10
HISTORY_ACTOR_HIDDEN_SIZES = (512, 256, 128)
HISTORY_ACTOR_WIDE_HIDDEN_SIZES = (768, 512, 256)
HISTORY_ACTOR_PARAMETER_LIMIT = 1_000_000


def _build_pose_mask(
    history_ticks: int, *, mask_pose_slots: bool, is_term_major_input: bool
) -> Tensor:
    """Return float32 ``(history_ticks * 60,)`` mask with zeros on pose-command slots."""
    observation_size = history_ticks * FRAME_SIZE
    mask = torch.ones(observation_size, dtype=torch.float32)
    if not mask_pose_slots:
        return mask
    pose_slice = FRAME_SLICES["pose_command"]
    pose_start, pose_stop = pose_slice.start, pose_slice.stop
    if is_term_major_input:
        mask[history_ticks * pose_start : history_ticks * pose_stop] = 0.0
        return mask
    for tick_index in range(history_ticks):
        offset = tick_index * FRAME_SIZE
        mask[offset + pose_start : offset + pose_stop] = 0.0
    return mask


@dataclass(frozen=True, kw_only=True)
class HistoryActorConfig:
    """Architecture and exploration settings for ``HistoryMlpActor``.

    Attributes
    ----------
    history_ticks : int
        Number of stacked 60-d S1 observation frames (default 10 -> 600 inputs).
    hidden_sizes : tuple[int, ...]
        ELU MLP hidden layer widths. Defaults to ``(512, 256, 128)``
        (474,000 exported params); ``(768, 512, 256)`` yields 990,736 params.
    initial_action_std : float
        Initial per-action spread in action units.
    action_std_floor : float
        Minimum allowed per-action spread in action units.
    project_action_std : bool
        When True, project ``log_action_std`` into ``[floor, cap]`` in place.
    mask_pose_slots : bool
        When True, zero-mask the 3 pose-command channels in every history frame.
    is_term_major_input : bool
        Layout of the flattened input used for pose-slot masking when True
        (term-major oldest-first vs canonical step-major).
    """

    history_ticks: int = DEFAULT_HISTORY_TICKS
    hidden_sizes: tuple[int, ...] = HISTORY_ACTOR_HIDDEN_SIZES
    initial_action_std: float = 0.5
    action_std_floor: float = 0.05
    project_action_std: bool = True
    mask_pose_slots: bool = False
    is_term_major_input: bool = False

    def __post_init__(self) -> None:
        """Validate history length, MLP widths, and spread settings."""
        if self.history_ticks < 1:
            raise ValueError("history_ticks must be at least 1")
        if not self.hidden_sizes or any(width < 1 for width in self.hidden_sizes):
            raise ValueError("hidden_sizes must be non-empty positive integers")
        if not 0.0 < self.initial_action_std < math.inf:
            raise ValueError("initial_action_std must be finite and positive")
        if self.project_action_std and not 0.0 < self.action_std_floor < math.inf:
            raise ValueError("action_std_floor must be finite and positive")

    @property
    def observation_size(self) -> int:
        """Total flattened observation width ``history_ticks * 60``."""
        return self.history_ticks * FRAME_SIZE


class DeterministicHistoryActor(nn.Module):
    """TorchScript-exportable mean policy ``B * tanh(mu)`` for ``HistoryMlpActor``."""

    action_bounds: Tensor
    input_mask: Tensor

    def __init__(self, actor: "HistoryMlpActor") -> None:
        super().__init__()
        self.trunk = actor.trunk
        self.mean_head = actor.mean_head
        self.history_ticks = actor.history_ticks
        self.observation_size = actor.observation_size
        self.mask_pose_slots = actor.mask_pose_slots
        self.is_term_major_input = actor.is_term_major_input
        self.register_buffer("action_bounds", actor.action_bounds.detach().clone())
        self.register_buffer("input_mask", actor.input_mask.detach().clone())

    def forward(self, observations: Tensor) -> Tensor:
        """Return deterministic actions ``B * tanh(mu)``, float32 ``(batch, action_count)``."""
        if self.mask_pose_slots:
            observations = observations * self.input_mask
        return self.action_bounds * torch.tanh(self.mean_head(self.trunk(observations)))


class HistoryMlpActor(nn.Module):
    """Stateless history-stacked ELU MLP actor with ``SquashedGaussianActor`` interface."""

    action_bounds: Tensor
    is_wheel: Tensor
    action_std_caps: Tensor
    input_mask: Tensor

    def __init__(self, layout: ActionLayout, config: HistoryActorConfig | None = None) -> None:
        super().__init__()
        resolved = HistoryActorConfig() if config is None else config
        self.config = resolved
        self.history_ticks = resolved.history_ticks
        self.observation_size = resolved.observation_size
        self.mask_pose_slots = resolved.mask_pose_slots
        self.is_term_major_input = resolved.is_term_major_input
        self.trunk = build_mlp(self.observation_size, resolved.hidden_sizes)
        self.mean_head = nn.Linear(resolved.hidden_sizes[-1], layout.action_count)
        self.log_action_std = nn.Parameter(
            torch.full((layout.action_count,), math.log(resolved.initial_action_std))
        )
        self.action_std_floor = resolved.action_std_floor
        self.project_action_std = resolved.project_action_std
        self.register_buffer(
            "action_bounds", torch.tensor(layout.action_bounds, dtype=torch.float32)
        )
        self.register_buffer("is_wheel", torch.tensor(layout.is_wheel, dtype=torch.bool))
        self.register_buffer("action_std_caps", torch.full((layout.action_count,), torch.inf))
        self.register_buffer(
            "input_mask",
            _build_pose_mask(
                resolved.history_ticks,
                mask_pose_slots=resolved.mask_pose_slots,
                is_term_major_input=resolved.is_term_major_input,
            ),
        )
        self.project_spread()

    def set_spread_caps(self, leg_cap: float, wheel_cap: float) -> None:
        """Set per-action spread caps (action units) from leg and wheel group caps."""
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
        """Keep the learned log spread inside the active ``[floor, cap]`` interval."""
        if self.project_action_std:
            lower = math.log(self.action_std_floor)
            projected = torch.minimum(
                self.log_action_std.clamp_min(lower), self.action_std_caps.log()
            )
            self.log_action_std.copy_(projected)

    def action_std(self) -> Tensor:
        """Return float32 ``(action_count,)`` spread in action units, between floor and cap."""
        if self.project_action_std:
            return self.log_action_std.exp()
        capped = torch.minimum(self.log_action_std.exp(), self.action_std_caps)
        return capped.clamp(min=self.action_std_floor)

    def _prepare_observations(self, observations: Tensor) -> Tensor:
        if self.mask_pose_slots:
            return observations * self.input_mask
        return observations

    def latent(self, observations: Tensor) -> Tensor:
        """Return float32 ``(batch, hidden_sizes[-1])`` trunk output before the mean head."""
        return self.trunk(self._prepare_observations(observations))

    def forward(self, observations: Tensor) -> TanhGaussian:
        """Return the ``TanhGaussian`` distribution for float32 ``(batch, H*60)`` inputs."""
        mean = self.mean_head(self.latent(observations))
        pre_squash_std = (self.action_std() / self.action_bounds).expand_as(mean)
        return TanhGaussian(mean, pre_squash_std, self.action_bounds)

    def act_deterministic(self, observations: Tensor) -> Tensor:
        """Return deterministic exported actions ``B * tanh(mu)``, float32 ``(batch, 16)``."""
        return self(observations).deterministic_actions()

    def export_deterministic(self) -> DeterministicHistoryActor:
        """Return a TorchScript-scriptable deterministic wrapper sharing this actor's weights."""
        return DeterministicHistoryActor(self).eval()

    def fold_observation_norm(
        self, mean: Tensor, std: Tensor, *, eps: float = 1e-8
    ) -> "HistoryMlpActor":
        """Return a copy of this actor with ``(obs - mean) / clamp(std, min=eps)`` folded in."""
        return fold_observation_norm(self, mean, std, eps=eps)


def fold_observation_norm(
    actor: HistoryMlpActor, mean: Tensor, std: Tensor, *, eps: float = 1e-8
) -> HistoryMlpActor:
    """Fold affine observation normalisation into the actor's first ``nn.Linear`` layer.

    Produces a deep copy of ``actor`` whose first linear layer computes the
    same affine map on raw observations ``x`` as the original layer computes
    on ``(x - mean) / clamp(std, min=eps)``, with zero runtime overhead.

    Parameters
    ----------
    actor : HistoryMlpActor
        Source actor trained on normalised observations (left unmodified).
    mean : Tensor
        1-D tensor ``(observation_size,)`` of per-channel observation means.
    std : Tensor
        1-D tensor ``(observation_size,)`` of per-channel observation standard
        deviations.
    eps : float, optional
        Lower clamp applied to ``std`` before division.

    Returns
    -------
    HistoryMlpActor
        New actor instance with folded first-layer weights and bias.
    """
    if eps <= 0.0:
        raise ValueError("eps must be positive")
    expected_shape = (actor.observation_size,)
    if tuple(mean.shape) != expected_shape or tuple(std.shape) != expected_shape:
        raise ValueError(
            f"mean and std must have shape {expected_shape}, got {tuple(mean.shape)} and "
            f"{tuple(std.shape)}"
        )
    folded = deepcopy(actor)
    first_layer = folded.trunk[0]
    if not isinstance(first_layer, nn.Linear):
        raise TypeError("expected actor.trunk[0] to be nn.Linear")
    with torch.no_grad():
        weight_f64 = first_layer.weight.to(dtype=torch.float64)
        bias_f64 = first_layer.bias.to(dtype=torch.float64)
        mean_f64 = mean.to(dtype=torch.float64, device=weight_f64.device)
        safe_std_f64 = std.to(dtype=torch.float64, device=weight_f64.device).clamp_min(eps)
        if folded.mask_pose_slots:
            mask_f64 = folded.input_mask.to(dtype=torch.float64, device=weight_f64.device)
            weight_f64 = weight_f64 * mask_f64.unsqueeze(0)
        folded_weight = weight_f64 / safe_std_f64.unsqueeze(0)
        folded_bias = bias_f64 - folded_weight @ mean_f64
        first_layer.weight.copy_(folded_weight.to(dtype=first_layer.weight.dtype))
        first_layer.bias.copy_(folded_bias.to(dtype=first_layer.bias.dtype))
    return folded
