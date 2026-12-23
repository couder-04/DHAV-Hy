"""The interface a training environment offers to the S4 PPO runner.

Both the mjlab robot environment (GPU) and the toy point mass (CPU, tests and dry runs)
implement it, so the runner never knows which one it drives.
"""

from dataclasses import dataclass
from typing import Protocol

from torch import Tensor


@dataclass(frozen=True)
class EnvironmentStep:
    """What one tick of every environment returns.

    Attributes
    ----------
    actor_observations : Tensor
        float32 (num_envs, actor_size) actor inputs after the tick (after resets).
    critic_observations : Tensor
        float32 (num_envs, critic_size) privileged critic inputs after the tick.
    term_values : Tensor
        float32 (num_envs, term_count) per-term reward and cost values of the tick.
    dones : Tensor
        bool (num_envs,): the episode ended this tick (fall, other termination or time-out).
    time_outs : Tensor
        bool (num_envs,): the episode ended only because its time ran out.
    """

    actor_observations: Tensor
    critic_observations: Tensor
    term_values: Tensor
    dones: Tensor
    time_outs: Tensor


class TrainingEnvironment(Protocol):
    """A batch of environments stepped together at the policy rate."""

    term_names: tuple[str, ...]
    reward_term_count: int
    actor_observation_size: int
    critic_observation_size: int

    def reset(self) -> tuple[Tensor, Tensor]:
        """Reset every environment; return (actor_observations, critic_observations)."""
        ...

    def step(self, actions: Tensor, action_std: Tensor) -> EnvironmentStep:
        """Apply float32 (num_envs, action_count) actions; ``action_std`` feeds C13."""
        ...
