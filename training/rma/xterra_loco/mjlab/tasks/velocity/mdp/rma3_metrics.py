"""RMA3 training metrics required by the policy-benchmark document."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from mjlab.envs.manager_based_rl_env import ManagerBasedRlEnv

_LEGS = ("FL", "FR", "RL", "RR")


def wheel_command_saturation(
    env: "ManagerBasedRlEnv",
    limit: float = 36.0,
    threshold: float = 0.98,
) -> torch.Tensor:
    """Share of wheel velocity targets at or above the realistic speed cap."""
    targets = []
    am = env.action_manager
    for leg in _LEGS:
        term = am.get_term(f"Vel_{leg}")
        targets.append(term._processed_actions.reshape(env.num_envs, -1))
    t = torch.cat(targets, dim=1).abs()
    return (t >= threshold * limit).float().mean(dim=1)


def done_rate(env: "ManagerBasedRlEnv") -> torch.Tensor:
    """1 for envs that terminated/timed out on this step, else 0."""
    return env.termination_manager.dones.float()
