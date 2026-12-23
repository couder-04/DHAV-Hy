"""PPO settings for S4 (Pipeline page s4-st-4c).

The page lists B0's values as "rsl-rl defaults from memory, to check" (4096 robots x 24 steps,
5 epochs, 4 minibatches, clip 0.2, gamma 0.99, lambda 0.95, learning rate 1e-3, adaptive KL
0.01, entropy 0.01 -> 0), so every value is required here and the job config states it.
"""

from collections.abc import Mapping
from dataclasses import dataclass
from math import isfinite
from typing import Literal

from deep.s4.actor.schedules import EntropySchedule, SpreadCapSchedule


@dataclass(frozen=True, kw_only=True)
class ActorWarmup:
    """Hold the actor fixed, then ramp its Adam rate from the PPO entry update.

    Attributes
    ----------
    hold_updates, ramp_updates : int
        Critic-only updates followed by actor ramp updates.
    start_learning_rate : float
        Rate on the first ramp update. With a one-update ramp, the target
        rate takes effect on the following update.
    """

    hold_updates: int = 0
    ramp_updates: int = 0
    start_learning_rate: float = 0.0

    def __post_init__(self) -> None:
        """Validate the warmup counts and initial rate."""
        for name in ("hold_updates", "ramp_updates"):
            count = getattr(self, name)
            if type(count) is not int or count < 0:
                raise ValueError(f"actor_warmup.{name} must be a nonnegative integer")
        _validate_nonnegative("actor_warmup.start_learning_rate", self.start_learning_rate)


def _validate_nonnegative(name: str, value: float | None) -> None:
    if value is not None and (not isfinite(value) or value < 0):
        raise ValueError(f"{name} must be finite and nonnegative")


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
    critic_warmup_updates : int
        Critic-only updates at the start of each PPO run.
    drop_nonfinite_samples : bool
        Exclude all samples from any robot stopped by the guard during the rollout.
    reset_action_std : float | None
        Action spread to set after checkpoint resume or distillation, in action units.
    fit_input_scale_ticks : int | None
        Before PPO (or before DAgger when ``fit_input_scale_before_distill`` is True), drive the
        current actor this many ticks, then scale every actor input whose 99th-percentile magnitude
        exceeds 1 down to 1 (outputs unchanged, see `SquashedGaussianActor.rescale_inputs`). None
        keeps the inputs as they are.
    fit_input_scale_before_distill : bool
        When True and ``fit_input_scale_ticks`` is set on a fresh distillation run, fit the input
        scale before `_distill` rather than after so DAgger sees scaled actor inputs directly.
    actor_learning_rate, critic_learning_rate : float | None
        Optional Adam rates. An omitted rate falls back to `learning_rate`.
        With either override or active actor warmup, only the actor rate adapts.
    actor_warmup : ActorWarmup | None
        Entry schedule restarted on resume. A longer legacy critic warmup extends the hold.
    kl_adaptation : {"minibatch", "update", "off"}
        Frequency of learning-rate adaptation from `desired_kl`.
    kl_early_stop : float | None
        Running mean KL limit checked before applying each minibatch step.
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
    adapt_only_on_positive_kl: bool = True
    use_unmirrored_kl: bool = True
    log_raw_term_values: bool = True
    critic_warmup_updates: int = 0
    drop_nonfinite_samples: bool = False
    reset_action_std: float | None = None
    fit_input_scale_ticks: int | None = None
    fit_input_scale_before_distill: bool = False
    actor_learning_rate: float | None = None
    critic_learning_rate: float | None = None
    actor_warmup: ActorWarmup | None = None
    kl_adaptation: Literal["minibatch", "update", "off"] = "minibatch"
    kl_early_stop: float | None = None
    popart_init_from_first_batch: bool = False
    use_value_clip: bool = True
    kl_early_stop_actor_only: bool = False
    kl_estimator: Literal["schulman", "analytic"] = "schulman"
    recompute_mirrored_old_log_probs: bool = False
    apply_spread_caps_during_warmup: bool = False
    action_std_penalty_weight: float = 0.0
    action_std_penalty_target: float = 0.3

    def __post_init__(self) -> None:
        """Reject settings that cannot run."""
        batch_size = self.env_count * self.steps_per_update
        if self.minibatch_count <= 0 or batch_size % self.minibatch_count:
            raise ValueError("env_count x steps_per_update must split into equal minibatches")
        if not 0.0 < self.discount <= 1.0 or not 0.0 <= self.gae_lambda <= 1.0:
            raise ValueError("discount must be in (0, 1] and gae_lambda in [0, 1]")
        if any(not 0.0 < discount <= 1.0 for discount in self.head_discounts.values()):
            raise ValueError("head discounts must be in (0, 1]")
        if type(self.critic_warmup_updates) is not int or self.critic_warmup_updates < 0:
            raise ValueError("critic_warmup_updates must be a nonnegative integer")
        spread = self.reset_action_std
        if spread is not None and (not isfinite(spread) or spread <= 0):
            raise ValueError("reset_action_std must be finite and positive")
        _validate_nonnegative("actor_learning_rate", self.actor_learning_rate)
        _validate_nonnegative("critic_learning_rate", self.critic_learning_rate)
        _validate_nonnegative("kl_early_stop", self.kl_early_stop)
        _validate_nonnegative("action_std_penalty_weight", self.action_std_penalty_weight)
        if not isfinite(self.action_std_penalty_target) or self.action_std_penalty_target <= 0.0:
            raise ValueError("action_std_penalty_target must be finite and positive")
        if self.kl_adaptation not in ("minibatch", "update", "off"):
            raise ValueError("kl_adaptation must be minibatch, update, or off")
        if self.kl_estimator not in ("schulman", "analytic"):
            raise ValueError("kl_estimator must be schulman or analytic")

    @property
    def has_actor_warmup(self) -> bool:
        """Return whether an entry hold or ramp is configured."""
        warmup = self.actor_warmup
        return warmup is not None and (warmup.hold_updates > 0 or warmup.ramp_updates > 0)

    @property
    def actor_hold_updates(self) -> int:
        """Return the number of critic-only updates from PPO entry."""
        hold_updates = self.actor_warmup.hold_updates if self.actor_warmup is not None else 0
        return max(self.critic_warmup_updates, hold_updates)

    @property
    def initial_actor_learning_rate(self) -> float:
        """Return the configured Adam rate that the warmup ramps towards."""
        return self.learning_rate if self.actor_learning_rate is None else self.actor_learning_rate

    def actor_warmup_rate_at(self, update_offset: int) -> float | None:
        """Return the hold or ramp rate at a zero-based offset from PPO entry."""
        warmup = self.actor_warmup
        if warmup is None or not self.has_actor_warmup:
            return None
        ramp_index = update_offset - self.actor_hold_updates
        if ramp_index < 0:
            return 0.0
        if ramp_index >= warmup.ramp_updates:
            return None
        target = self.initial_actor_learning_rate
        if ramp_index == warmup.ramp_updates - 1 and ramp_index > 0:
            return target
        fraction = ramp_index / max(warmup.ramp_updates - 1, 1)
        return warmup.start_learning_rate + fraction * (target - warmup.start_learning_rate)
