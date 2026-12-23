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
from deep.s4.rewards import RewardConfig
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

    ``function`` maps an `S4StepState` to float32 (num_envs,) per-tick values.
    """

    name: str
    kind: TermKind
    function: Callable[[S4StepState], Tensor]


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


def evaluate_terms(terms: tuple[TermSpec, ...], state: S4StepState) -> Tensor:
    """Return float32 (num_envs, term_count) per-tick term values in registry order."""
    return torch.stack([term.function(state).float() for term in terms], dim=1)


def reward_mask(terms: tuple[TermSpec, ...]) -> Tensor:
    """Return a bool (term_count,) mask that is True for reward terms."""
    return torch.tensor([term.kind == "reward" for term in terms], dtype=torch.bool)
