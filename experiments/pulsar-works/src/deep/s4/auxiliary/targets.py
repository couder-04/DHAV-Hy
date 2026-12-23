"""What the Aux-PPO heads predict: named privileged columns of the critic input (D97 arm 4-1).

The targets are read from the critic observations already stored in every rollout (actor
inputs, then `PRIVILEGED_STATE_FIELDS`, then the world values in `WORLD_PARAMETER_NAMES`
order), so the arm needs no new rollout storage and the mirror augmentation mirrors them
with the critic inputs.

The team's aux_ppo (org/dark-horse/aux_ppo, model.py and ppo.py) predicts, with its loss:
vel (3, base linear velocity, MSE, weight 1.0); slip (4, per-wheel slip, MSE, 0.5); contact
(4, wheel contact logits, BCE, 0.5); env (5: friction, payload / 10, CoM z, rolling
resistance, softness, MSE, 0.5); terrain (4, ground height under each wheel, MSE, 0.5).
Ours: vel = ``base_linear_velocity_body_m_s``, slip = ``wheel_contact_slip_m_s``, contact =
``wheel_contacts``, env = world ``mu``, ``payload_kg``, ``payload_z``, ``c_r``,
``softness_s``; terrain under the wheels is not in the critic input yet. Which targets the
arm uses is required config (`AuxiliaryConfig.targets`); this list is not a default.
"""

import math
from dataclasses import dataclass
from typing import Literal

from deep.s0.parameters import WORLD_PARAMETER_NAMES
from deep.s4.observations.privileged import PRIVILEGED_STATE_FIELDS, privileged_state_size
from deep.s4.state import FIELD_SHAPES

AuxiliaryLossKind = Literal["mse", "bce"]


@dataclass(frozen=True, kw_only=True)
class AuxiliaryTarget:
    """One auxiliary prediction.

    Attributes
    ----------
    name : str
        Head name (for logs).
    critic_columns : tuple[int, ...]
        Columns of the critic observation that form the target, in head output order.
    loss_kind : AuxiliaryLossKind
        "mse" for amounts, "bce" for 0/1 flags (the head predicts logits).
    scale : float
        MSE targets are divided by this so mixed units weigh alike (the team divides payload
        by 10). Required; use 1.0 for "bce".
    weight : float
        Weight of this target inside the auxiliary loss (the team: 1.0 vel, 0.5 others).
    """

    name: str
    critic_columns: tuple[int, ...]
    loss_kind: AuxiliaryLossKind
    scale: float
    weight: float
    # D109 Q33: standardise the target by its running mean and std over every sample seen
    # (Welford), so mixed units weigh alike without a hand scale; then ``scale`` is unused.
    is_standardised: bool = False

    def __post_init__(self) -> None:
        """Reject empty targets and a non-positive scale."""
        if not self.critic_columns or self.scale <= 0.0 or self.weight < 0.0:
            raise ValueError(f"{self.name}: need columns, a positive scale, weight >= 0")
        if self.loss_kind not in ("mse", "bce"):
            raise ValueError(f"{self.name}: unknown loss kind {self.loss_kind!r}")


def privileged_field_columns(actor_observation_size: int, field_name: str) -> tuple[int, ...]:
    """Return the critic-input columns of one privileged state field."""
    if field_name not in PRIVILEGED_STATE_FIELDS:
        raise ValueError(f"{field_name} is not a privileged critic input")
    start = actor_observation_size
    for name in PRIVILEGED_STATE_FIELDS:
        width = math.prod(FIELD_SHAPES[name])
        if name == field_name:
            return tuple(range(start, start + width))
        start += width
    raise AssertionError("unreachable")


def world_value_columns(
    actor_observation_size: int, world_names: tuple[str, ...]
) -> tuple[int, ...]:
    """Return the critic-input columns of the named true world values."""
    unknown = [name for name in world_names if name not in WORLD_PARAMETER_NAMES]
    if unknown:
        raise ValueError(f"unknown world values {unknown}")
    start = actor_observation_size + privileged_state_size()
    return tuple(start + WORLD_PARAMETER_NAMES.index(name) for name in world_names)
