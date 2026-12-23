"""Rollout storage for S4 PPO: one tick per row, per-term values kept apart."""

from dataclasses import dataclass

import torch
from torch import Tensor


@dataclass
class Rollout:
    """Tensors of one rollout, all with (tick_count, num_envs) leading axes.

    Attributes
    ----------
    actor_observations, critic_observations : Tensor
        float32 (..., actor_size) and (..., critic_size) inputs at each tick.
    pre_squash : Tensor
        float32 (..., action_count) sampled z (actions are B tanh z).
    log_probs : Tensor
        float32 (...) log pi(a|s) at collection time.
    values : Tensor
        float32 (..., term_count) per-term values at collection time (return units).
    term_values : Tensor
        float32 (..., term_count) per-term rewards and costs, time-out bootstraps added.
    dones : Tensor
        bool (...) episode ended at this tick.
    """

    actor_observations: Tensor
    critic_observations: Tensor
    pre_squash: Tensor
    log_probs: Tensor
    values: Tensor
    term_values: Tensor
    dones: Tensor

    @classmethod
    def empty(cls, tick_count: int, env_count: int, sizes: dict[str, int]) -> "Rollout":
        """Allocate zeros; ``sizes`` names actor, critic, action and term counts."""
        leading = (tick_count, env_count)
        return cls(
            actor_observations=torch.zeros(*leading, sizes["actor"]),
            critic_observations=torch.zeros(*leading, sizes["critic"]),
            pre_squash=torch.zeros(*leading, sizes["action"]),
            log_probs=torch.zeros(leading),
            values=torch.zeros(*leading, sizes["term"]),
            term_values=torch.zeros(*leading, sizes["term"]),
            dones=torch.zeros(leading, dtype=torch.bool),
        )

    def flatten(self, advantages: Tensor, returns: Tensor) -> dict[str, Tensor]:
        """Return every per-sample tensor with (tick, env) merged into one batch axis.

        ``advantages`` is float (tick, env) mixed advantage; ``returns`` and the per-term
        cost advantages are carried as float (tick, env, term_count).
        """
        sample_count = self.log_probs.numel()
        return {
            "actor_observations": self.actor_observations.reshape(sample_count, -1),
            "critic_observations": self.critic_observations.reshape(sample_count, -1),
            "pre_squash": self.pre_squash.reshape(sample_count, -1),
            "old_log_probs": self.log_probs.reshape(sample_count),
            "old_values": self.values.reshape(sample_count, -1),
            "advantages": advantages.reshape(sample_count),
            "returns": returns.reshape(sample_count, -1),
        }
