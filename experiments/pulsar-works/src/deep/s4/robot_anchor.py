"""Configure and attach the frozen actor used by S4 robot PPO."""

import math
from collections.abc import Callable
from copy import deepcopy
from dataclasses import dataclass, replace
from typing import TypedDict

from torch import Tensor

from deep.s4.arms import ArmInputs, S4ArmConfig, build_arm_parts
from deep.s4.auxiliary.anchor import AnchorLoss
from deep.s4.d109_defaults import anchor_config, gait_prior_config
from deep.s4.ppo.extra_loss import EXTRA_LOSS_PREFIX
from deep.s4.ppo.learner import PpoLearner
from deep.s4.ppo.runner import IterationRecord
from deep.s4.references.priors import GaitPriorConfig

_GAIT_PRIOR_KEYS = {
    "kernel_width_rad",
    "minimum_forward_command_m_s",
    "lookup_mode",
    "velocity_kernel_width_rad_s",
    "velocity_weight",
    "state_nearest_lookahead_bins",
    "reset_on_equal_episode_time",
    "fade",
}


def _load_anchor(anchor: object) -> object:
    if anchor is None or anchor is False:
        return None
    defaults = anchor_config("actor_observations")
    if anchor is True:
        return defaults
    if not isinstance(anchor, dict) or anchor.keys() - {"distance", "fade", "advantage_gate"}:
        raise ValueError("arms.anchor accepts true, false, or distance, fade and advantage_gate")
    distance = anchor.get("distance", defaults.distance)
    if distance not in ("kl", "mean_l2"):
        raise ValueError("arms.anchor.distance must be kl or mean_l2")
    gate = anchor.get("advantage_gate", defaults.advantage_gate)
    fade = replace(defaults.fade, **anchor.get("fade", {}))
    if not math.isfinite(fade.start_weight) or (gate is not None and not math.isfinite(gate)):
        raise ValueError("anchor start weight and advantage gate must be finite")
    return replace(defaults, distance=distance, fade=fade, advantage_gate=gate)


def _load_gait_prior(gait_prior: object) -> GaitPriorConfig | None:
    if gait_prior is None or gait_prior is False:
        return None
    defaults = gait_prior_config()
    if gait_prior is True:
        return defaults
    if not isinstance(gait_prior, dict) or gait_prior.keys() - _GAIT_PRIOR_KEYS:
        raise ValueError("arms.gait_prior accepts true, false, or GaitPriorConfig fields")
    overrides = dict(gait_prior)
    if "fade" in overrides:
        overrides["fade"] = replace(defaults.fade, **overrides["fade"])
    return replace(defaults, **overrides)


def load_robot_arms(values: dict | None) -> S4ArmConfig:
    """Parse optional actor anchor and gait prior overrides from robot JSON."""
    if values is None:
        return S4ArmConfig()
    if not isinstance(values, dict) or values.keys() - {"anchor", "gait_prior"}:
        raise ValueError("robot arms must be an object with optional keys anchor and gait_prior")
    return S4ArmConfig(
        anchor=_load_anchor(values.get("anchor")),
        gait_prior=_load_gait_prior(values.get("gait_prior")),
    )


class AnchorCheckpoint(TypedDict):
    """Frozen reference state and its zero-based PPO schedule origin."""

    actor: dict[str, Tensor]
    start_update: int


@dataclass(frozen=True, kw_only=True)
class RobotAnchor:
    """One frozen reference and its PPO schedule hook."""

    loss: AnchorLoss
    set_training_fraction: Callable[[float], None]
    start_update: int

    def schedule(self, update_index: int, total_updates: int) -> None:
        """Set the fade fraction from the first anchored PPO update."""
        self.set_training_fraction(
            (update_index - self.start_update) / max(total_updates - self.start_update - 1, 1)
        )

    def log_update(self, record: IterationRecord) -> None:
        """Log the anchor weight and weighted loss, including skipped actor updates."""
        record.diagnostics["anchor_weight"] = self.loss.weight.value
        record.losses.setdefault(EXTRA_LOSS_PREFIX + "anchor", 0.0)

    def checkpoint(self) -> AnchorCheckpoint:
        """Return the reference and schedule data for a training checkpoint."""
        return {"actor": self.loss.anchor_policy.state_dict(), "start_update": self.start_update}


def attach_robot_anchor(
    arms: S4ArmConfig,
    learner: PpoLearner,
    start_update: int,
    total_updates: int,
    checkpoint: AnchorCheckpoint | None,
) -> RobotAnchor | None:
    """Attach the frozen actor after DAgger or checkpoint restore and before PPO."""
    if arms.anchor is None:
        return None
    actor = deepcopy(learner.parts.actor)
    if checkpoint is None:
        if not learner.config.actor_hold_updates and learner.config.actor_warmup_rate_at(0) != 0.0:
            fraction = start_update / max(total_updates - 1, 1)
            actor.set_spread_caps(*learner.config.spread_caps.caps_at(fraction))
    else:
        actor.load_state_dict(checkpoint["actor"])
        if not 0 <= checkpoint["start_update"] <= start_update:
            raise ValueError("anchor start_update must be at or before the resume update")
        start_update = checkpoint["start_update"]
    parts = build_arm_parts(
        S4ArmConfig(anchor=arms.anchor),
        ArmInputs(
            actor_latent_width=learner.parts.actor.mean_head.in_features, anchor_policy=actor
        ),
    )
    (loss,), (hook,) = parts.extra_losses, parts.schedule_hooks
    assert isinstance(loss, AnchorLoss)
    learner.extra_losses += parts.extra_losses
    return RobotAnchor(loss=loss, set_training_fraction=hook, start_update=start_update)
