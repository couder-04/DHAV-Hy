"""The critic's privileged inputs: the actor inputs plus true body, contact and world state.

Pipeline page s4-st-critic: the critic is training-only, so it reads everything the reward
and cost terms depend on (true velocity, height, contacts, slip, torques and limits, previous
actions, commands, time in episode) and the true world values.
"""

import math

import torch
from torch import Tensor

from deep.s4.state import FIELD_SHAPES, S4StepState

# Fields of S4StepState given to the critic, in this order (frozen by a test).
PRIVILEGED_STATE_FIELDS = (
    "base_linear_velocity_body_m_s",
    "base_angular_velocity_body_rad_s",
    "gravity_body_frame",
    "base_height_m",
    "base_linear_acceleration_body_m_s2",
    "heading_error_rad",
    "joint_positions_rad",
    "joint_velocities_rad_s",
    "applied_torques_nm",
    "torque_lower_limits_nm",
    "torque_upper_limits_nm",
    "torque_overload_run_s",
    "previous_actions",
    "previous_previous_actions",
    "velocity_commands",
    "pose_commands",
    "is_command_ramping",
    "wheel_contacts",
    "wheel_contact_slip_m_s",
    "leg_floor_contacts",
    "self_contact_counts",
    "min_self_clearance_m",
    "fk_clearances_m",
    "max_speed_m_s",
    "total_mass_kg",
    "episode_time_s",
)


def privileged_state_size() -> int:
    """Return the number of privileged state columns (before world values)."""
    return sum(math.prod(FIELD_SHAPES[name]) for name in PRIVILEGED_STATE_FIELDS)


def privileged_state(state: S4StepState) -> Tensor:
    """Return float32 (num_envs, privileged_state_size()) columns in field order."""
    columns = []
    for name in PRIVILEGED_STATE_FIELDS:
        value = getattr(state, name).float()
        if name == "min_self_clearance_m":
            value = torch.where(torch.isfinite(value), value, 0.0)
        columns.append(value.reshape(state.env_count, -1))
    return torch.cat(columns, dim=1)


def assemble_critic_observations(
    actor_observations: Tensor, state: S4StepState, world_values: Tensor
) -> Tensor:
    """Return float32 critic inputs: actor inputs, privileged state, true world values.

    ``world_values`` is float (num_envs, world_size), the world draw in its sampler's column
    order (`deep.s0.parameters.WORLD_PARAMETER_NAMES`).
    """
    return torch.cat(
        (actor_observations.float(), privileged_state(state), world_values.float()), dim=1
    )
