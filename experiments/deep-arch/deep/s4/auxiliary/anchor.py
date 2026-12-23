"""Teacher-guided PPO: a fading pull towards a frozen anchor policy (D97 arm 4-2, D60).

L_anchor = w(training) mean_batch[ s_t g_t d(pi_theta(.|o_t), pi_anchor(.|o_t)) ], with

- d = "mean_l2": mean over actions of (mu_theta - mu_anchor)^2 on the pre-squash means, as
  the team's aux_ppo self-anchor; or
- d = "kl": KL(pi_anchor || pi_theta), the kickstarting direction (the student must cover
  what the teacher does). Both policies squash z by the same B tanh, so the KL of the
  squashed actions equals the KL of the Gaussians of z (a shared bijection leaves KL
  unchanged): sum_i [log(s_i / s_a,i) + (s_a,i^2 + (m_a,i - m_i)^2) / (2 s_i^2) - 1/2].
- g_t = 1[A_t < gate] when ``advantage_gate`` is set (the team's advantage-gated anchor drops
  the pull where the new action is clearly better), else 1. A_t is the normalised mixed
  advantage of the minibatch.
- s_t >= 0 is an optional per-sample regime weight (default 1.0 everywhere), enabling
  Phase A speed-unlock anchoring and Phase B safety-hardening sprint freeze.

w fades to 0 (DAPG-style, D71 / D97), so the final policy stands without the anchor.
"""

import math
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Literal

import torch
from torch import Tensor, nn

from deep.s4.actor.distribution import TanhGaussian
from deep.s4.actor.network import SquashedGaussianActor
from deep.s4.fading import FadeSchedule, FadingWeight

AnchorDistance = Literal["mean_l2", "kl"]
AnchorInput = Literal["actor_observations", "critic_observations"]
AnchorRegimeMode = Literal["uniform", "phase_a_speed", "phase_b_safety"]


@dataclass(frozen=True, kw_only=True)
class RegimeAnchorConfig:
    """Thresholds and multipliers for regime-selective KL anchoring.

    Attributes
    ----------
    phase_a_speed_threshold_m_s : float
        Forward-speed cutoff (m/s) above which flat unperturbed samples get
        ``phase_a_sprint_weight`` in ``"phase_a_speed"`` mode.
    phase_a_anchor_weight : float
        Multiplier applied to ``vx <= phase_a_speed_threshold_m_s``, slopes, pushes, and stairs
        in ``"phase_a_speed"`` mode.
    phase_a_sprint_weight : float
        Multiplier applied to flat unperturbed ``vx > phase_a_speed_threshold_m_s`` in
        ``"phase_a_speed"`` mode (default 0.0 to unlock skating).
    phase_b_speed_threshold_m_s : float
        Forward-speed cutoff (m/s) above which flat unperturbed samples get
        ``phase_b_sprint_weight`` in ``"phase_b_safety"`` mode.
    phase_b_sprint_weight : float
        Multiplier applied to flat unperturbed ``vx > phase_b_speed_threshold_m_s`` in
        ``"phase_b_safety"`` mode (default 2.0x sprint freeze).
    phase_b_other_weight : float
        Multiplier applied to all other regimes in ``"phase_b_safety"`` mode (default 1.0x).
    flat_slope_max_deg : float
        Maximum |slope| angle (deg) still considered flat ground.
    """

    phase_a_speed_threshold_m_s: float = 5.0
    phase_a_anchor_weight: float = 1.0
    phase_a_sprint_weight: float = 0.0
    phase_b_speed_threshold_m_s: float = 5.5
    phase_b_sprint_weight: float = 2.0
    phase_b_other_weight: float = 1.0
    flat_slope_max_deg: float = 3.0

    def __post_init__(self) -> None:
        """Validate that thresholds and multipliers are finite and non-negative."""
        values = (
            self.phase_a_speed_threshold_m_s,
            self.phase_a_anchor_weight,
            self.phase_a_sprint_weight,
            self.phase_b_speed_threshold_m_s,
            self.phase_b_sprint_weight,
            self.phase_b_other_weight,
            self.flat_slope_max_deg,
        )
        if any(not math.isfinite(value) or value < 0.0 for value in values):
            raise ValueError("RegimeAnchorConfig values must be finite and non-negative")


@dataclass(frozen=True, kw_only=True)
class AnchorConfig:
    """Arm 4-2 settings (core fields required; regime weighting defaults to uniform).

    Attributes
    ----------
    distance : AnchorDistance
        "mean_l2" or "kl" (see module docstring).
    fade : FadeSchedule
        Weight w over training; reaches 0 (D71).
    advantage_gate : float | None
        Anchor only samples with normalised advantage below this; None anchors all (the team
        used 0.25 on its own advantages).
    anchor_input : AnchorInput
        What the anchor reads: the actor inputs (a frozen B0 checkpoint) or the critic
        inputs (a privileged teacher, arm 4-3's teacher).
    regime_mode : AnchorRegimeMode
        Optional regime weighting mode (``"uniform"`` preserves default uniform weight).
    regime_config : RegimeAnchorConfig | None
        Optional threshold/multiplier overrides for ``regime_mode``.
    """

    distance: AnchorDistance
    fade: FadeSchedule
    advantage_gate: float | None
    anchor_input: AnchorInput
    regime_mode: AnchorRegimeMode = "uniform"
    regime_config: RegimeAnchorConfig | None = None

    def __post_init__(self) -> None:
        """Validate regime_mode."""
        if self.regime_mode not in ("uniform", "phase_a_speed", "phase_b_safety"):
            raise ValueError(f"unknown anchor regime_mode {self.regime_mode!r}")


def anchor_distance(policy: TanhGaussian, anchor: TanhGaussian, distance: AnchorDistance) -> Tensor:
    """Return float32 (batch,) distance of the policy from the anchor (see module docstring)."""
    if distance == "mean_l2":
        return (policy.mean - anchor.mean).square().mean(dim=1)
    if distance == "kl":
        variance_ratio = (anchor.pre_squash_std / policy.pre_squash_std).square()
        mean_term = ((anchor.mean - policy.mean) / policy.pre_squash_std).square()
        per_action = 0.5 * (variance_ratio + mean_term - 1.0) - torch.log(
            anchor.pre_squash_std / policy.pre_squash_std
        )
        return per_action.sum(dim=1)
    raise ValueError(f"unknown anchor distance {distance!r}")


# Keep the optional regime masks as separate keyword-only tensors.
def regime_anchor_weights(  # noqa: PLR0913
    commands: Tensor,
    *,
    mode: AnchorRegimeMode = "uniform",
    slope_deg: Tensor | None = None,
    is_pushed: Tensor | None = None,
    is_stair: Tensor | None = None,
    config: RegimeAnchorConfig | None = None,
) -> Tensor:
    """Return float32 (batch,) per-sample anchor multipliers for a training phase.

    Parameters
    ----------
    commands : Tensor
        float32 (batch,) forward command ``vx`` (m/s) or (batch, >=1) command tensor whose
        column 0 is ``vx`` (m/s).
    mode : AnchorRegimeMode
        ``"uniform"`` (all 1.0), ``"phase_a_speed"`` (strong weight on ``vx <= 5.0`` / slopes /
        pushes / stairs, low or zero weight on flat ``vx > 5.0``), or ``"phase_b_safety"``
        (2.0x weight on flat ``vx > 5.5``, 1.0x elsewhere).
    slope_deg : Tensor or None
        Optional float32 (batch,) terrain slope magnitude/angle in degrees; omitted assumes 0.
    is_pushed : Tensor or None
        Optional bool (batch,) external push indicator; omitted assumes False.
    is_stair : Tensor or None
        Optional bool (batch,) stair terrain indicator; omitted assumes False.
    config : RegimeAnchorConfig or None
        Optional thresholds and multipliers; defaults to ``RegimeAnchorConfig()``.
    """
    if commands.ndim == 1:
        vx_m_s = commands
    elif commands.ndim == 2 and commands.shape[1] >= 1:
        vx_m_s = commands[:, 0]
    else:
        raise ValueError("commands must have shape (batch,) or (batch, >=1)")
    batch_size = vx_m_s.shape[0]
    device = vx_m_s.device
    cfg = RegimeAnchorConfig() if config is None else config

    if mode == "uniform":
        return torch.ones(batch_size, dtype=torch.float32, device=device)

    is_flat_calm = torch.ones(batch_size, dtype=torch.bool, device=device)
    if slope_deg is not None:
        if slope_deg.shape != (batch_size,):
            raise ValueError("slope_deg must have shape (batch,)")
        is_flat_calm = is_flat_calm & (slope_deg.to(device).abs() <= cfg.flat_slope_max_deg)
    if is_pushed is not None:
        if is_pushed.shape != (batch_size,):
            raise ValueError("is_pushed must have shape (batch,)")
        is_flat_calm = is_flat_calm & (~is_pushed.to(device=device, dtype=torch.bool))
    if is_stair is not None:
        if is_stair.shape != (batch_size,):
            raise ValueError("is_stair must have shape (batch,)")
        is_flat_calm = is_flat_calm & (~is_stair.to(device=device, dtype=torch.bool))

    if mode == "phase_a_speed":
        is_free_sprint = is_flat_calm & (vx_m_s > cfg.phase_a_speed_threshold_m_s)
        return torch.where(
            is_free_sprint,
            torch.full_like(vx_m_s, cfg.phase_a_sprint_weight, dtype=torch.float32),
            torch.full_like(vx_m_s, cfg.phase_a_anchor_weight, dtype=torch.float32),
        )
    if mode == "phase_b_safety":
        is_flat_sprint = is_flat_calm & (vx_m_s > cfg.phase_b_speed_threshold_m_s)
        return torch.where(
            is_flat_sprint,
            torch.full_like(vx_m_s, cfg.phase_b_sprint_weight, dtype=torch.float32),
            torch.full_like(vx_m_s, cfg.phase_b_other_weight, dtype=torch.float32),
        )
    raise ValueError(f"unknown anchor regime mode {mode!r}")


# Keep advantage gating and per-sample weights as explicit keyword-only options.
def anchor_loss(  # noqa: PLR0913
    policy: TanhGaussian,
    anchor: TanhGaussian,
    distance: AnchorDistance,
    *,
    advantages: Tensor | None = None,
    advantage_gate: float | None = None,
    sample_weights: Tensor | None = None,
) -> Tensor:
    """Return scalar mean anchor loss with optional advantage gate and per-sample weights."""
    distances = anchor_distance(policy, anchor, distance)
    if advantage_gate is not None:
        if advantages is None:
            raise ValueError("advantages are required when advantage_gate is set")
        is_anchored = advantages < advantage_gate
        distances = distances * is_anchored.to(distances.dtype)
    if sample_weights is not None:
        if sample_weights.shape != distances.shape:
            raise ValueError("sample_weights must have shape (batch,)")
        weights = sample_weights.to(device=distances.device, dtype=distances.dtype)
        if not bool(torch.isfinite(weights).all()) or bool((weights < 0.0).any()):
            raise ValueError("sample_weights must be finite and non-negative")
        distances = distances * weights
    return distances.mean()


class AnchorLoss:
    """The arm 4-2 extra loss for `PpoLearner` (an `ExtraLoss`); the anchor is frozen."""

    def __init__(self, anchor_policy: nn.Module, config: AnchorConfig) -> None:
        self.anchor_policy = anchor_policy.eval()
        for parameter in self.anchor_policy.parameters():
            parameter.requires_grad_(False)
        self.config = config
        self.weight = FadingWeight(config.fade)

    def parameters(self) -> Iterable[nn.Parameter]:
        """Return no parameters: the anchor never trains."""
        return ()

    def _resolve_sample_weights(
        self, minibatch: dict[str, Tensor], sample_weights: Tensor | None
    ) -> Tensor | None:
        if sample_weights is not None:
            return sample_weights
        if "anchor_sample_weights" in minibatch:
            return minibatch["anchor_sample_weights"]
        if self.config.regime_mode == "uniform":
            return None
        commands = minibatch.get("commands")
        if commands is None:
            commands = minibatch["actor_observations"][:, :3]
        return regime_anchor_weights(
            commands,
            mode=self.config.regime_mode,
            slope_deg=minibatch.get("slope_deg"),
            is_pushed=minibatch.get("is_pushed"),
            is_stair=minibatch.get("is_stair"),
            config=self.config.regime_config,
        )

    def __call__(
        self,
        minibatch: dict[str, Tensor],
        distribution: TanhGaussian,
        actor: SquashedGaussianActor,
        *,
        sample_weights: Tensor | None = None,
    ) -> dict[str, Tensor]:
        """Return {"anchor": w mean(s g d)} for one minibatch (exactly 0 once w is 0)."""
        del actor
        if self.weight.value == 0.0:
            return {"anchor": distribution.mean.new_zeros(())}
        with torch.no_grad():
            anchor = self.anchor_policy(minibatch[self.config.anchor_input])
        if not torch.equal(anchor.action_bounds, distribution.action_bounds):
            raise ValueError("anchor and actor must share action bounds")
        resolved_weights = self._resolve_sample_weights(minibatch, sample_weights)
        loss = anchor_loss(
            distribution,
            anchor,
            self.config.distance,
            advantages=minibatch.get("advantages"),
            advantage_gate=self.config.advantage_gate,
            sample_weights=resolved_weights,
        )
        return {"anchor": self.weight.value * loss}
