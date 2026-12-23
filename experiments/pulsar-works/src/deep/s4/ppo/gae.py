"""Per-term generalised advantage estimation and the advantage mix (Pipeline page s4-st-2a).

Each reward and cost term k has its own value head, so GAE runs per term:
delta_k,t = r_k,t + gamma_k (1 - done_t) V_k,t+1 - V_k,t,
A_k,t = delta_k,t + gamma_k lambda (1 - done_t) A_k,t+1.
Because advantages are linear in the reward, the mix A = sum_k w_k A_k - sum_j l_j A_cj equals
the advantage of the mixed reward, which keeps group values exact (D72).
"""

import torch
from torch import Tensor


# Keep the public tensor arguments explicit at rollout and test call sites.
def per_term_gae(  # noqa: PLR0913
    term_values: Tensor,
    values: Tensor,
    last_values: Tensor,
    dones: Tensor,
    discounts: Tensor,
    *,
    gae_lambda: float,
) -> tuple[Tensor, Tensor]:
    """Return (advantages, returns) per term.

    Parameters
    ----------
    term_values : Tensor
        float (tick_count, num_envs, term_count) per-tick reward or cost values, with
        time-out bootstraps already added.
    values : Tensor
        float (tick_count, num_envs, term_count) value estimates V_k(s_t).
    last_values : Tensor
        float (num_envs, term_count) V_k of the state after the last tick.
    dones : Tensor
        bool (tick_count, num_envs): the episode ended at tick t (fall or time-out).
    discounts : Tensor
        float (term_count,) gamma_k per head.
    gae_lambda : float
        GAE lambda.

    Returns
    -------
    tuple[Tensor, Tensor]
        Advantages and returns (advantages + values), both float (tick_count, num_envs,
        term_count).
    """
    tick_count = term_values.shape[0]
    advantages = torch.zeros_like(term_values)
    running_advantage = torch.zeros_like(last_values)
    next_values = last_values
    for tick_index in reversed(range(tick_count)):
        is_continuing = (~dones[tick_index]).to(term_values.dtype).unsqueeze(-1)
        delta = (
            term_values[tick_index] + discounts * is_continuing * next_values - values[tick_index]
        )
        running_advantage = delta + discounts * gae_lambda * is_continuing * running_advantage
        advantages[tick_index] = running_advantage
        next_values = values[tick_index]
    return advantages, advantages + values


def mix_advantages(term_advantages: Tensor, reward_weights: Tensor, cost_weights: Tensor) -> Tensor:
    """Return A = sum_k w_k A_k - sum_j lambda_j A_cj over the last axis (rewards first).

    Parameters
    ----------
    term_advantages : Tensor
        float (..., reward_count + cost_count) per-term advantages in registry order.
    reward_weights : Tensor
        float (reward_count,) weights w_k.
    cost_weights : Tensor
        float (cost_count,) weights lambda_j (barrier weights or multipliers).
    """
    reward_count = reward_weights.shape[0]
    reward_part = term_advantages[..., :reward_count] @ reward_weights.to(term_advantages)
    cost_part = term_advantages[..., reward_count:] @ cost_weights.to(term_advantages)
    return reward_part - cost_part
