"""Settings of arm 4-3: privileged teacher -> DAgger student -> PPO fine-tune (D97, D62 C).

Every number is required: the design names the method, not its settings. For reference, the
team's fast_aux/train_dagger.py mixed with beta = max(0.15, 0.50 - 0.12 r) from round 1, after
pure-teacher rounds.
"""

from dataclasses import dataclass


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
    """DAgger rounds and the supervised fit of each round (all required).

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
    """

    round_count: int
    ticks_per_round: int
    epochs_per_round: int
    minibatch_size: int
    learning_rate: float
    beta: BetaSchedule

    def __post_init__(self) -> None:
        """Reject settings that cannot run."""
        counts = (self.round_count, self.ticks_per_round, self.epochs_per_round)
        if min(counts) <= 0 or self.minibatch_size <= 0 or self.learning_rate <= 0.0:
            raise ValueError("DAgger counts, minibatch size and learning rate must be positive")
