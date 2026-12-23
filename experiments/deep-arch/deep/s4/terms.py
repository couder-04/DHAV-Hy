"""The fixed, ordered registry of S4 reward and cost terms; its order is the critic head order.

D70 / D72: one value head per term. R1 is split into one head per D77 speed band; C5a and C5b
are separate heads (D81). Rewards come first, then costs, so the critic, the per-term GAE and
the advantage mix all index the same columns.
"""

from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from typing import Literal

import torch
from torch import Tensor

from deep.s4 import costs, rewards
from deep.s4.commands.bands import SPEED_BAND_COUNT, SPEED_BAND_NAMES
from deep.s4.costs import CostConfig
from deep.s4.rewards import (
    ALIVE_BONUS_TERM_NAME,
    HIGHSTRIDE_AIR_TIME_TERM_NAME,
    STANCE_RETRACT_TERM_NAME,
    WHEEL_PRESPIN_TERM_NAME,
    RewardConfig,
    SkatingRewardConfig,
)
from deep.s4.rewards.extra import ExtraRewardConfig
from deep.s4.rewards.extra_deepak_mk9 import (
    DEEPAK_MK9_TERM_NAME,
    DeepakMk9Pose,
    deepak_mk9_terms,
)
from deep.s4.state import S4StepState

TermKind = Literal["reward", "cost"]

REWARD_TERM_NAMES = (
    *(f"R1_forward_{band_name}" for band_name in SPEED_BAND_NAMES),
    "R2_progress",
    "R3_high_speed",
    "R4_backward",
    "R5_sideways",
    "R6_turning",
    "R7_heading",
    "R8_pose",
)
COST_TERM_NAMES = (
    "C1_fall",
    "C2_leg_hit",
    "C3_torque",
    "C4_joint_acceleration",
    "C5a_action_jitter",
    "C5b_speed_scaled_jitter",
    "C6_body_jerk",
    "C7_attitude",
    "C8_height_hips",
    "C9_wheels",
    "C10_stance",
    "C11_cost_of_transport",
    "C12_standstill",
    "C13_policy_spread",
)
TERM_NAMES = REWARD_TERM_NAMES + COST_TERM_NAMES


@dataclass(frozen=True)
class TermSpec:
    """One reward or cost term: its head name, kind, and the function of the state.

    ``function`` maps an `S4StepState` to per-tick values (num_envs,) or to a dict
    of named, weighted contributions to sum into one head.
    """

    name: str
    kind: TermKind
    function: Callable[[S4StepState], Tensor | dict[str, Tensor]]
    clamp_min_zero: bool = False


def _forward_tracking_in_band(
    state: S4StepState, config: RewardConfig, *, band_index: int
) -> Tensor:
    """R1 for one band: the forward kernel where the command's band is `band_index`, else 0."""
    is_in_band = state.speed_band_index == band_index
    return torch.where(is_in_band, rewards.forward_tracking(state, config), 0.0)


def _reward_functions(config: RewardConfig) -> list[Callable[[S4StepState], Tensor]]:
    band_functions = [
        partial(_forward_tracking_in_band, config=config, band_index=band_index)
        for band_index in range(SPEED_BAND_COUNT)
    ]
    others = (
        rewards.progress,
        rewards.high_speed_bonus,
        rewards.backward_tracking,
        rewards.sideways_tracking,
        rewards.turn_tracking,
        rewards.heading_hold,
        rewards.pose_tracking,
    )
    return band_functions + [partial(function, config=config) for function in others]


def _cost_functions(config: CostConfig) -> list[Callable[[S4StepState], Tensor]]:
    functions = (
        costs.fall,
        costs.leg_hit,
        costs.torque,
        costs.joint_acceleration,
        costs.action_jitter,
        costs.speed_scaled_action_jitter,
        costs.body_jerk_and_impacts,
        costs.attitude,
        costs.height_and_hips,
        costs.wheel_slip_and_speed,
        costs.short_stance,
        costs.cost_of_transport,
        costs.standstill_drift,
        costs.policy_spread,
    )
    return [partial(function, config=config) for function in functions]


def build_terms(reward_config: RewardConfig, cost_config: CostConfig) -> tuple[TermSpec, ...]:
    """Return every term in `TERM_NAMES` order, bound to its configuration."""
    reward_terms = [
        TermSpec(name, "reward", function)
        for name, function in zip(REWARD_TERM_NAMES, _reward_functions(reward_config), strict=True)
    ]
    cost_terms = [
        TermSpec(name, "cost", function)
        for name, function in zip(COST_TERM_NAMES, _cost_functions(cost_config), strict=True)
    ]
    return (*reward_terms, *cost_terms)


def alive_bonus_term(value: float = 1.0) -> TermSpec:
    """Return an optional reward `TermSpec` paying ``value`` each alive tick."""
    config = SkatingRewardConfig(alive_bonus_value=value)
    return TermSpec(ALIVE_BONUS_TERM_NAME, "reward", partial(rewards.alive_bonus, config=config))


def skating_reward_terms(
    config: SkatingRewardConfig | None = None, *, include_alive_bonus: bool = False
) -> tuple[TermSpec, ...]:
    """Return the optional 33-35 rad/s skating reward `TermSpec`s for `with_extra_reward_terms`."""
    resolved = SkatingRewardConfig() if config is None else config
    specs = [
        TermSpec(
            WHEEL_PRESPIN_TERM_NAME, "reward", partial(rewards.wheel_prespin, config=resolved)
        ),
        TermSpec(
            STANCE_RETRACT_TERM_NAME,
            "reward",
            partial(rewards.stance_retract_vel, config=resolved),
        ),
        TermSpec(
            HIGHSTRIDE_AIR_TIME_TERM_NAME,
            "reward",
            partial(rewards.highstride_air_time, config=resolved),
        ),
    ]
    if include_alive_bonus:
        specs.append(
            TermSpec(ALIVE_BONUS_TERM_NAME, "reward", partial(rewards.alive_bonus, config=resolved))
        )
    return tuple(specs)


def extra_reward_terms(
    config: ExtraRewardConfig,
    prior_terms: tuple[TermSpec, ...] = (),
    *,
    deepak_pose: DeepakMk9Pose | None = None,
) -> tuple[TermSpec, ...]:
    """Return optional rewards, with MK9 after all existing heads for checkpoint resume."""
    specs = skating_reward_terms(config.skating) if config.skating is not None else ()
    if config.alive_bonus_per_tick is not None:
        specs = (*specs, alive_bonus_term(config.alive_bonus_per_tick))
    specs = (*specs, *prior_terms)
    if config.deepak_mk9:
        if deepak_pose is None:
            raise ValueError("R_deepak_mk9 requires a default pose and soft joint limits")
        specs = (
            *specs,
            TermSpec(
                DEEPAK_MK9_TERM_NAME,
                "reward",
                partial(
                    deepak_mk9_terms,
                    pose=deepak_pose,
                    high_speed_relax_m_s=config.deepak_mk9_high_speed_relax_m_s,
                ),
                clamp_min_zero=config.deepak_mk9_only_positive,
            ),
        )
    if term_names(specs) != config.ordered_term_names(term_names(prior_terms)):
        raise ValueError("extra reward terms are out of step with ExtraRewardConfig.term_names")
    return specs


def with_extra_reward_terms(
    terms: tuple[TermSpec, ...], extra_reward_terms: tuple[TermSpec, ...]
) -> tuple[TermSpec, ...]:
    """Return the registry with arm-only reward terms placed after the last reward.

    Used only when an arm adds a term (a fading reference prior, D71); with no extra terms
    the registry, and so the critic head order, is returned unchanged. Rewards stay ahead
    of costs, which the advantage mix relies on.
    """
    if any(term.kind != "reward" for term in extra_reward_terms):
        raise ValueError("extra terms must be reward terms")
    names = [term.name for term in (*terms, *extra_reward_terms)]
    if len(set(names)) != len(names):
        raise ValueError("term names must be unique")
    reward_terms = tuple(term for term in terms if term.kind == "reward")
    cost_terms = tuple(term for term in terms if term.kind == "cost")
    return (*reward_terms, *extra_reward_terms, *cost_terms)


def term_names(terms: tuple[TermSpec, ...]) -> tuple[str, ...]:
    """Return the head names of a registry, in head order."""
    return tuple(term.name for term in terms)


def evaluate_terms(
    terms: tuple[TermSpec, ...],
    state: S4StepState,
    *,
    components: dict[str, tuple[tuple[str, ...], Tensor]] | None = None,
) -> Tensor:
    """Return per-tick values in head order and optionally collect composite contributions."""
    columns = []
    for term in terms:
        value = term.function(state)
        if isinstance(value, dict):
            weighted = torch.stack(tuple(value.values()), dim=1).float()
            if components is not None:
                components[term.name] = (tuple(value), weighted)
            value = weighted.sum(dim=1)
        if term.clamp_min_zero:
            value = value.clamp_min(0.0)
        columns.append(value.float())
    return torch.stack(columns, dim=1)


def reward_mask(terms: tuple[TermSpec, ...]) -> Tensor:
    """Return a bool (term_count,) mask that is True for reward terms."""
    return torch.tensor([term.kind == "reward" for term in terms], dtype=torch.bool)
