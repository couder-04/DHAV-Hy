"""Teacher-guided PPO: a fading pull towards a frozen anchor policy (D97 arm 4-2, D60).

L_anchor = w(training) mean_batch[ g_t d(pi_theta(.|o_t), pi_anchor(.|o_t)) ], with

- d = "mean_l2": mean over actions of (mu_theta - mu_anchor)^2 on the pre-squash means, as
  the team's aux_ppo self-anchor; or
- d = "kl": KL(pi_anchor || pi_theta), the kickstarting direction (the student must cover
  what the teacher does). Both policies squash z by the same B tanh, so the KL of the
  squashed actions equals the KL of the Gaussians of z (a shared bijection leaves KL
  unchanged): sum_i [log(s_i / s_a,i) + (s_a,i^2 + (m_a,i - m_i)^2) / (2 s_i^2) - 1/2].
- g_t = 1[A_t < gate] when ``advantage_gate`` is set (the team's advantage-gated anchor drops
  the pull where the new action is clearly better), else 1. A_t is the normalised mixed
  advantage of the minibatch.

w fades to 0 (DAPG-style, D71 / D97), so the final policy stands without the anchor.
"""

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


@dataclass(frozen=True, kw_only=True)
class AnchorConfig:
    """Arm 4-2 settings (all required: the design gives no values).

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
    """

    distance: AnchorDistance
    fade: FadeSchedule
    advantage_gate: float | None
    anchor_input: AnchorInput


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

    def __call__(
        self,
        minibatch: dict[str, Tensor],
        distribution: TanhGaussian,
        actor: SquashedGaussianActor,
    ) -> dict[str, Tensor]:
        """Return {"anchor": w mean(g d)} for one minibatch (exactly 0 once w is 0)."""
        del actor
        if self.weight.value == 0.0:
            return {"anchor": distribution.mean.new_zeros(())}
        with torch.no_grad():
            anchor = self.anchor_policy(minibatch[self.config.anchor_input])
        if not torch.equal(anchor.action_bounds, distribution.action_bounds):
            raise ValueError("anchor and actor must share action bounds")
        distances = anchor_distance(distribution, anchor, self.config.distance)
        if self.config.advantage_gate is not None:
            is_anchored = minibatch["advantages"] < self.config.advantage_gate
            distances = distances * is_anchored.to(distances.dtype)
        return {"anchor": self.weight.value * distances.mean()}
