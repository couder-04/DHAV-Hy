"""Checkpoint I/O for S4 robot training."""

from pathlib import Path

import torch
from torch import Tensor, nn

from deep.leg_actuators import (
    DEFAULT_LEG_ACTUATOR_LAW,
    LegActuatorLaw,
    require_matching_leg_actuator_law,
)
from deep.s4.ppo.learner import PpoLearner
from deep.s4.ppo.optimizer import restore_optimizer
from deep.s4.robot_anchor import AnchorCheckpoint, RobotAnchor


def save_robot_checkpoint(  # noqa: PLR0913 (keyword-only optional anchor / curriculum)
    path: Path,
    learner: PpoLearner,
    next_update: int,
    *,
    leg_actuator_law: LegActuatorLaw = DEFAULT_LEG_ACTUATOR_LAW,
    anchor: RobotAnchor | None = None,
    curriculum_state: dict | None = None,
) -> None:
    """Atomically save training state, the optional frozen anchor and curriculum level."""
    parts = learner.parts
    constraint = parts.constraint
    if isinstance(constraint, nn.Module):
        state = constraint.state_dict()
    else:
        state = constraint.last_cost_estimates
    device = parts.actor.action_bounds.device
    checkpoint = {
        "next_update": next_update,
        "leg_actuator_law": leg_actuator_law,
        "actor": parts.actor.state_dict(),
        "critic": parts.critic.state_dict(),
        "constraint": state,
        "optimizer": learner.optimizer.state_dict(),
        "learning_rate": learner.learning_rate,
        "cpu_rng": torch.get_rng_state(),
        "cuda_rng": torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
    }
    if anchor is not None:
        checkpoint["anchor"] = anchor.checkpoint()
    if curriculum_state is not None:
        checkpoint["curriculum"] = curriculum_state
    temporary = path.with_suffix(".tmp")
    torch.save(checkpoint, temporary)
    temporary.replace(path)


# Per-head entries of the PopArt critic (one row per term), in `PerTermCritic.heads`.
CRITIC_HEAD_KEYS = (
    "heads.linear.weight",
    "heads.linear.bias",
    "heads.return_mean",
    "heads.return_second_moment",
    "heads.return_std",
)


def _load_critic(critic: nn.Module, saved: dict[str, Tensor], reward_count: int | None) -> bool:
    """Load the critic; return True when extra reward heads were inserted.

    A checkpoint trained without the optional extra rewards (e.g. the DAgger student) has
    fewer heads. The extra rewards sit after the registry rewards and before the costs, so
    the saved rows split at ``reward_count - extra`` and the new rows keep their fresh init.
    """
    current = critic.state_dict()
    extra = current["heads.linear.bias"].shape[0] - saved["heads.linear.bias"].shape[0]
    if extra == 0:
        critic.load_state_dict(saved)
        return False
    if extra < 0 or reward_count is None:
        raise ValueError("checkpoint critic has more heads than this config, or no reward count")
    split = reward_count - extra
    expanded = dict(saved)
    for key in CRITIC_HEAD_KEYS:
        old, fresh = saved[key], current[key].to(saved[key].device)
        expanded[key] = torch.cat((old[:split], fresh[split : split + extra], old[split:]))
    critic.load_state_dict(expanded)
    return True


def resume_robot_checkpoint(
    path: Path,
    learner: PpoLearner,
    *,
    leg_actuator_law: LegActuatorLaw = DEFAULT_LEG_ACTUATOR_LAW,
    reward_count: int | None = None,
) -> tuple[int, AnchorCheckpoint | None]:
    """Restore PPO state and return its next update and optional anchor data.

    ``reward_count`` (registry plus extra reward heads) lets a checkpoint without the extra
    reward heads resume; the optimizer moments then restart, as their shapes changed.
    """
    parts = learner.parts
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    require_matching_leg_actuator_law(
        checkpoint.get("leg_actuator_law", DEFAULT_LEG_ACTUATOR_LAW), leg_actuator_law, str(path)
    )
    parts.actor.load_state_dict(checkpoint["actor"])
    has_new_heads = _load_critic(parts.critic, checkpoint["critic"], reward_count)
    saved_optimizer = checkpoint.get("optimizer")
    if has_new_heads and saved_optimizer:
        saved_optimizer = {**saved_optimizer, "state": {}}
    learner.learning_rate = restore_optimizer(
        learner.optimizer, len(list(parts.actor.parameters())), saved_optimizer
    )
    if isinstance(parts.constraint, nn.Module):
        parts.constraint.load_state_dict(checkpoint["constraint"])
    else:
        parts.constraint.last_cost_estimates = checkpoint["constraint"]
    torch.set_rng_state(checkpoint["cpu_rng"])
    device = parts.actor.action_bounds.device
    if checkpoint["cuda_rng"] is not None and device.type == "cuda":
        torch.cuda.set_rng_state(checkpoint["cuda_rng"], device)
    return checkpoint["next_update"], checkpoint.get("anchor")
