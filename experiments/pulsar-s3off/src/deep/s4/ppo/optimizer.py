"""Build PPO's Adam groups and restore moments across group layouts."""

from collections.abc import Sequence
from typing import Any

import torch
from torch import Tensor

from deep.s4.ppo.config import PpoConfig


def build_optimizer(
    config: PpoConfig,
    actor_parameters: Sequence[Tensor],
    critic_parameters: Sequence[Tensor],
    loss_parameters: Sequence[Tensor],
) -> torch.optim.Adam:
    """Build Adam with either the legacy shared rate or independent rates."""
    critic_rate = config.critic_learning_rate
    if not config.has_actor_warmup and config.actor_learning_rate is None and critic_rate is None:
        parameters = [*actor_parameters, *critic_parameters, *loss_parameters]
        return torch.optim.Adam(parameters, lr=config.learning_rate)
    actor_rate = config.initial_actor_learning_rate
    critic_rate = config.learning_rate if critic_rate is None else critic_rate
    return torch.optim.Adam(
        [
            {
                "params": [*actor_parameters, *loss_parameters],
                "lr": actor_rate,
                "configured_learning_rate": actor_rate,
            },
            {
                "params": critic_parameters,
                "lr": critic_rate,
                "configured_learning_rate": critic_rate,
            },
        ]
    )


def restore_optimizer(
    optimizer: torch.optim.Adam,
    actor_parameter_count: int,
    saved: dict[str, Any] | None,
) -> float:
    """Restore Adam and return its actor rate, or the shared rate in legacy mode."""
    current = optimizer.state_dict()
    current_groups = current["param_groups"]
    if not saved or not saved.get("param_groups"):
        if saved and saved.get("state"):
            raise ValueError("PPO optimizer state has no parameter groups")
        return float(current_groups[0]["lr"])
    saved_groups = saved["param_groups"]
    if len(current_groups) == len(saved_groups):
        saved_groups = [group.copy() for group in saved_groups]
        for saved_group, current_group in zip(saved_groups, current_groups, strict=True):
            configured_rate = current_group.get("configured_learning_rate")
            if (
                configured_rate is not None
                and saved_group.get("configured_learning_rate") != configured_rate
            ):
                saved_group.update(lr=configured_rate, configured_learning_rate=configured_rate)
        optimizer.load_state_dict({**saved, "param_groups": saved_groups})
    elif saved["state"]:
        saved_ids = _parameters_in_legacy_order(saved_groups, actor_parameter_count)
        current_ids = _parameters_in_legacy_order(current_groups, actor_parameter_count)
        current["state"] = {
            current_id: saved["state"][saved_id]
            for current_id, saved_id in zip(current_ids, saved_ids, strict=True)
            if saved_id in saved["state"]
        }
        optimizer.load_state_dict(current)
    return float(optimizer.param_groups[0]["lr"])


def _parameters_in_legacy_order(
    groups: list[dict[str, Any]], actor_parameter_count: int
) -> list[int]:
    if len(groups) == 1:
        return groups[0]["params"]
    actor_and_loss_ids, critic_ids = (group["params"] for group in groups)
    return [
        *actor_and_loss_ids[:actor_parameter_count],
        *critic_ids,
        *actor_and_loss_ids[actor_parameter_count:],
    ]
