"""Optional S4 reward terms for alive bonus, skating and Deepak MK9.

B0 v3 (4 Dec 2026) showed a per-tick net reward below zero, so ending an episode early paid
better than surviving. The alive bonus restores a positive per-tick value; the skating terms
are the 33-35 rad/s sprint shaping from `deep.s4.rewards.skating`. Every extra term is a
reward placed after the registry rewards and before the costs
(`deep.s4.terms.with_extra_reward_terms`). The PPO configuration supplies the
alive and skating weights. Enabling MK9 uses its own recipe at unit weight.
"""

import math
from dataclasses import dataclass

from deep.s4.rewards.extra_deepak_mk9 import DEEPAK_MK9_TERM_NAME
from deep.s4.rewards.skating import (
    ALIVE_BONUS_TERM_NAME,
    HIGHSTRIDE_AIR_TIME_TERM_NAME,
    STANCE_RETRACT_TERM_NAME,
    WHEEL_PRESPIN_TERM_NAME,
    SkatingRewardConfig,
)

SKATING_TERM_NAMES = (
    WHEEL_PRESPIN_TERM_NAME,
    STANCE_RETRACT_TERM_NAME,
    HIGHSTRIDE_AIR_TIME_TERM_NAME,
)


@dataclass(frozen=True, kw_only=True)
class ExtraRewardConfig:
    """Which optional reward terms are on.

    Attributes
    ----------
    alive_bonus_per_tick : float or None
        Reward paid every tick a robot is alive (before its weight); None leaves it out.
    skating : SkatingRewardConfig or None
        Shape of the three skating terms; None leaves them out.
    deepak_mk9 : bool
        Enable the weighted MK9 composite as the PPO reward objective.
    deepak_mk9_combine_weights : bool
        Keep configured ``ppo.reward_weights`` (including ``R_deepak_mk9``) instead of zeroing
        other reward heads when ``deepak_mk9`` is enabled.
    deepak_mk9_high_speed_relax_m_s : float or None
        Forward command speed (m/s) above which rolling-only MK9 penalties smoothly relax
        over a 2 m/s span while safety, clearance, attitude, and height terms stay at 100%.
    deepak_mk9_only_positive : bool
        Clamp the summed ``R_deepak_mk9`` per-tick reward to at least ``0.0`` while keeping
        raw signed sub-term values in ``deepak_mk9_terms`` logs.
    """

    alive_bonus_per_tick: float | None = None
    skating: SkatingRewardConfig | None = None
    deepak_mk9: bool = False
    deepak_mk9_combine_weights: bool = False
    deepak_mk9_high_speed_relax_m_s: float | None = None
    deepak_mk9_only_positive: bool = False

    def __post_init__(self) -> None:
        """Validate the alive bonus and MK9 switches."""
        if not isinstance(self.deepak_mk9, bool):
            raise ValueError("extra_rewards.deepak_mk9 must be boolean")
        if not isinstance(self.deepak_mk9_combine_weights, bool):
            raise ValueError("extra_rewards.deepak_mk9_combine_weights must be boolean")
        if not isinstance(self.deepak_mk9_only_positive, bool):
            raise ValueError("extra_rewards.deepak_mk9_only_positive must be boolean")
        if self.deepak_mk9_combine_weights and not self.deepak_mk9:
            raise ValueError(
                "extra_rewards.deepak_mk9_combine_weights requires extra_rewards.deepak_mk9"
            )
        if self.deepak_mk9_only_positive and not self.deepak_mk9:
            raise ValueError(
                "extra_rewards.deepak_mk9_only_positive requires extra_rewards.deepak_mk9"
            )
        relax_m_s = self.deepak_mk9_high_speed_relax_m_s
        if relax_m_s is not None:
            if not self.deepak_mk9:
                raise ValueError(
                    "extra_rewards.deepak_mk9_high_speed_relax_m_s requires "
                    "extra_rewards.deepak_mk9"
                )
            if not math.isfinite(relax_m_s) or relax_m_s < 0.0:
                raise ValueError(
                    "extra_rewards.deepak_mk9_high_speed_relax_m_s must be finite and nonnegative"
                )
        bonus = self.alive_bonus_per_tick
        if bonus is not None and not 0.0 <= bonus < float("inf"):
            raise ValueError("alive_bonus_per_tick must be finite and nonnegative")

    @property
    def term_names(self) -> tuple[str, ...]:
        """Names of optional rewards when no gait prior is present."""
        return self.ordered_term_names()

    def ordered_term_names(self, prior_names: tuple[str, ...] = ()) -> tuple[str, ...]:
        """Names of the terms that are on, in the order the term registry appends them."""
        names = SKATING_TERM_NAMES if self.skating is not None else ()
        if self.alive_bonus_per_tick is not None:
            names = (*names, ALIVE_BONUS_TERM_NAME)
        names = (*names, *prior_names)
        if self.deepak_mk9:
            names = (*names, DEEPAK_MK9_TERM_NAME)
        return names


def load_extra_rewards(values: dict | None) -> ExtraRewardConfig:
    """Build the config from the JSON `extra_rewards` section; absent means everything off."""
    if not values:
        return ExtraRewardConfig()
    skating = values.get("skating")
    return ExtraRewardConfig(
        alive_bonus_per_tick=values.get("alive_bonus_per_tick"),
        skating=SkatingRewardConfig(**skating) if skating is not None else None,
        deepak_mk9=values.get("deepak_mk9", False),
        deepak_mk9_combine_weights=values.get("deepak_mk9_combine_weights", False),
        deepak_mk9_high_speed_relax_m_s=values.get("deepak_mk9_high_speed_relax_m_s"),
        deepak_mk9_only_positive=values.get("deepak_mk9_only_positive", False),
    )
