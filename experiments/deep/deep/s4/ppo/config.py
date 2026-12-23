"""PPO settings for S4 (Pipeline page s4-st-4c).

The page lists B0's values as "rsl-rl defaults from memory, to check" (4096 robots x 24 steps,
5 epochs, 4 minibatches, clip 0.2, gamma 0.99, lambda 0.95, learning rate 1e-3, adaptive KL
0.01, entropy 0.01 -> 0), so every value is required here and the job config states it.
"""

from collections.abc import Mapping
from dataclasses import dataclass

from deep.s4.actor.schedules import EntropySchedule, SpreadCapSchedule


@dataclass(frozen=True, kw_only=True)
class PpoConfig:
    """Every setting of one PPO run.

    Attributes
    ----------
    env_count, steps_per_update : int
        Robots in parallel and ticks per robot between updates.
    epoch_count, minibatch_count : int
        Passes over a rollout and minibatches per pass.
    clip_ratio : float
        PPO clip epsilon.
    discount : float
        gamma for every head unless `head_discounts` names the head.
    head_discounts : Mapping[str, float]
        gamma per term name where it differs (s4-st-critic: costs may need a longer horizon).
    gae_lambda : float
        GAE lambda.
    learning_rate : float
        Adam learning rate (start value when `desired_kl` adapts it).
    desired_kl : float | None
        Adaptive learning rate target (rsl-rl's rule), or None for a fixed rate.
    value_loss_weight, value_clip : float
        Weight of the per-head value loss and its clip, in PopArt-normalised units.
    max_grad_norm : float
        Gradient norm clip.
    reward_weights : Mapping[str, float]
        w_k per reward term name (D70: tuned by the outer loop; required).
    entropy : EntropySchedule
        Entropy bonus decaying to 0 (G21).
    spread_caps : SpreadCapSchedule
        Action-spread caps per group decaying below 0.3 (G21, D96).
    """

    env_count: int
    steps_per_update: int
    epoch_count: int
    minibatch_count: int
    clip_ratio: float
    discount: float
    head_discounts: Mapping[str, float]
    gae_lambda: float
    learning_rate: float
    desired_kl: float | None
    value_loss_weight: float
    value_clip: float
    max_grad_norm: float
    reward_weights: Mapping[str, float]
    entropy: EntropySchedule
    spread_caps: SpreadCapSchedule

    def __post_init__(self) -> None:
        """Reject settings that cannot run."""
        batch_size = self.env_count * self.steps_per_update
        if self.minibatch_count <= 0 or batch_size % self.minibatch_count:
            raise ValueError("env_count x steps_per_update must split into equal minibatches")
        if not 0.0 < self.discount <= 1.0 or not 0.0 <= self.gae_lambda <= 1.0:
            raise ValueError("discount must be in (0, 1] and gae_lambda in [0, 1]")
