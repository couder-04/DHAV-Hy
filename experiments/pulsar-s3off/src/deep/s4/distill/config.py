"""Settings of arm 4-3: privileged teacher -> DAgger student -> PPO fine-tune (D97, D62 C).

Every number is required: the design names the method, not its settings. For reference, the
team's fast_aux/train_dagger.py mixed with beta = max(0.15, 0.50 - 0.12 r) from round 1, after
pure-teacher rounds.
"""

import math
from dataclasses import dataclass
from typing import Literal

LossSpace = Literal["pre_squash_mse", "action_mse", "action_huber"]
MixingMode = Literal["tick", "burst", "episode"]


@dataclass(frozen=True, kw_only=True)
class DaggerGateConfig:
    """Settings for repeated, paired, deterministic student and teacher rollouts."""

    min_round_count: int = 4
    evaluation_ticks: int = 300
    event_rate_ratio: float = 1.2
    tracking_tolerance_m_s: float = 0.2
    episode_length_ratio: float = 0.8
    imitation_plateau_rounds: int = 3
    imitation_relative_tolerance: float = 0.01
    evaluation_seed: int = 1_000_001
    # Absolute caps over the student's evaluation (user 4 Dec: 0 falls, 0 self contact); None = off.
    max_student_falls: int | None = None
    max_student_self_contacts: int | None = None

    def __post_init__(self) -> None:
        """Check the rollout budget and the gate's numerical tolerances."""
        counts = (self.min_round_count, self.evaluation_ticks, self.imitation_plateau_rounds)
        if any(type(count) is not int or count < 1 for count in counts):
            raise ValueError("DAgger gate counts must be positive integers")
        if type(self.evaluation_seed) is not int or not 0 <= self.evaluation_seed < 2**63:
            raise ValueError("DAgger gate evaluation_seed must be in [0, 2**63)")
        if not math.isfinite(self.event_rate_ratio) or self.event_rate_ratio < 0:
            raise ValueError("DAgger gate event_rate_ratio must be finite and nonnegative")
        if not math.isfinite(self.tracking_tolerance_m_s) or self.tracking_tolerance_m_s < 0:
            raise ValueError("DAgger gate tracking_tolerance_m_s must be finite and nonnegative")
        if not 0 < self.episode_length_ratio <= 1:
            raise ValueError("DAgger gate episode_length_ratio must be in (0, 1]")
        if not 0 <= self.imitation_relative_tolerance < 1:
            raise ValueError("DAgger gate imitation_relative_tolerance must be in [0, 1)")
        for cap in (self.max_student_falls, self.max_student_self_contacts):
            if cap is not None and (type(cap) is not int or cap < 0):
                raise ValueError("DAgger gate absolute caps must be nonnegative integers or None")


@dataclass(frozen=True, kw_only=True)
class BetaSchedule:
    """DAgger mixing probability per round: beta_r = max(floor, start - decay r).

    With probability beta_r a tick executes the teacher's action, otherwise the student's
    (pi_r = beta_r pi* + (1 - beta_r) pi_student, Ross et al. 2011).

    Attributes
    ----------
    start_beta : float
        beta in round 0 (1.0 = the first round is pure teacher). Required.
    decay_per_round : float
        Linear decrease per round. Required.
    floor_beta : float
        Lowest beta. Required.
    """

    start_beta: float
    decay_per_round: float
    floor_beta: float

    def __post_init__(self) -> None:
        """Keep every beta a probability."""
        if not 0.0 <= self.floor_beta <= self.start_beta <= 1.0 or self.decay_per_round < 0:
            raise ValueError("need 0 <= floor_beta <= start_beta <= 1 and decay >= 0")

    def beta_at(self, round_index: int) -> float:
        """Return beta of round ``round_index`` (0-based)."""
        return max(self.floor_beta, self.start_beta - self.decay_per_round * round_index)


@dataclass(frozen=True, kw_only=True)
class DaggerConfig:
    """DAgger rounds and the supervised fit of each round (core fields required).

    Attributes
    ----------
    round_count : int
        Collect-aggregate-fit rounds.
    ticks_per_round : int
        Ticks per environment collected each round.
    epochs_per_round : int
        Passes over the whole aggregated dataset after each round.
    minibatch_size : int
        Samples per gradient step.
    learning_rate : float
        Adam learning rate of the student fit.
    beta : BetaSchedule
        Teacher-action probability per round.
    max_sample_count : int or None
        D109 Q35: the aggregated dataset keeps the newest this many samples (FIFO); None
        keeps all (the earlier behaviour).
    labelled_robot_count : int or None
        Only the first this many robots run the DAgger mix and are labelled; the others execute
        the student and add no samples. None labels every robot (the earlier behaviour).
    loss_space : LossSpace
        ``"pre_squash_mse"`` (legacy default) matches pre-squash means; ``"action_mse"`` and
        ``"action_huber"`` store bounded actions directly (no ``atanh``) and fit against
        ``policy.deterministic_actions()``.
    huber_delta : float
        Huber transition delta when ``loss_space == "action_huber"``.
    joint_weights : tuple[float, ...] or None
        Optional per-joint loss weights (e.g. 1.5x hip weights). None keeps uniform weights.
    filter_unsafe_episodes : bool
        When True, buffer transitions per episode/window and drop any episode that experienced
        a fall, self-contact, or non-finite value before committing to the replay buffer.
    mixing_mode : MixingMode
        ``"tick"`` (legacy default) draws teacher vs student every tick; ``"burst"`` holds the
        choice for ``burst_ticks`` ticks (or until episode end); ``"episode"`` holds the choice
        for each entire episode.
    burst_ticks : int
        Consecutive ticks held per teacher/student draw when ``mixing_mode == "burst"``.
    use_mirror_augmentation : bool
        When True, append exact left-right mirrored ``(obs, label)`` pairs during fit epochs.
    symmetry_loss_weight : float
        Weight of left-right equivariance consistency penalty during fit epochs (0.0 disables).
    fk_clearance_loss_weight : float
        Weight of differentiable planar FK self-clearance penalty during fit epochs (0.0 disables).
    fk_clearance_target_m : float
        Minimum ipsilateral wheel separation target in meters for FK clearance penalty.
    """

    round_count: int
    ticks_per_round: int
    epochs_per_round: int
    minibatch_size: int
    learning_rate: float
    beta: BetaSchedule
    max_sample_count: int | None = None  # D109 Q35 sets DAGGER_SAMPLE_CAP (2 M)
    labelled_robot_count: int | None = None
    loss_space: LossSpace = "pre_squash_mse"
    huber_delta: float = 0.5
    joint_weights: tuple[float, ...] | None = None
    filter_unsafe_episodes: bool = False
    mixing_mode: MixingMode = "tick"
    burst_ticks: int = 80
    use_mirror_augmentation: bool = False
    symmetry_loss_weight: float = 0.0
    fk_clearance_loss_weight: float = 0.0
    fk_clearance_target_m: float = 0.215

    def __post_init__(self) -> None:
        """Reject settings that cannot run."""
        counts = (self.round_count, self.ticks_per_round, self.epochs_per_round)
        if min(counts) <= 0 or self.minibatch_size <= 0 or self.learning_rate <= 0.0:
            raise ValueError("DAgger counts, minibatch size and learning rate must be positive")
        if self.labelled_robot_count is not None and self.labelled_robot_count <= 0:
            raise ValueError("DAgger labelled_robot_count must be positive")
        if self.loss_space not in ("pre_squash_mse", "action_mse", "action_huber"):
            raise ValueError(f"unknown DAgger loss_space {self.loss_space!r}")
        if not math.isfinite(self.huber_delta) or self.huber_delta <= 0.0:
            raise ValueError("DAgger huber_delta must be finite and positive")
        if self.joint_weights is not None:
            if not self.joint_weights:
                raise ValueError("DAgger joint_weights must be non-empty when provided")
            if any(not math.isfinite(w) or w < 0.0 for w in self.joint_weights):
                raise ValueError("DAgger joint_weights must be finite and non-negative")
            if max(self.joint_weights) <= 0.0:
                raise ValueError("DAgger joint_weights must include at least one positive weight")
        if self.mixing_mode not in ("tick", "burst", "episode"):
            raise ValueError(f"unknown DAgger mixing_mode {self.mixing_mode!r}")
        if self.burst_ticks <= 0:
            raise ValueError("DAgger burst_ticks must be positive")
        if not math.isfinite(self.symmetry_loss_weight) or self.symmetry_loss_weight < 0.0:
            raise ValueError("DAgger symmetry_loss_weight must be finite and non-negative")
        if (
            not math.isfinite(self.fk_clearance_loss_weight)
            or self.fk_clearance_loss_weight < 0.0
            or not math.isfinite(self.fk_clearance_target_m)
            or self.fk_clearance_target_m <= 0.0
        ):
            raise ValueError("DAgger fk_clearance_* settings must be finite and valid")
