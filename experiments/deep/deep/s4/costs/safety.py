"""The never-break costs C1-C3: falls, leg hits and self-contact, torque (s4-st-spec, section 3).

Every function maps an `S4StepState` to float32 (num_envs,) non-negative per-tick costs.
"""

import torch
from torch import Tensor

from deep.s4.costs.config import CostConfig
from deep.s4.state import S4StepState, tilt_rad


def fall(state: S4StepState, config: CostConfig) -> Tensor:
    """C1: 1 at a fall (tilt > 1.0 rad or base below 0.12 m), else 0."""
    is_tilted = tilt_rad(state.gravity_body_frame) > config.fall_tilt_rad
    is_low = state.base_height_m < config.fall_height_m
    return (is_tilted | is_low).float()


def leg_hit(state: S4StepState, config: CostConfig) -> Tensor:
    """C2: 1 when a leg hits the floor or the robot touches or nearly touches itself, else 0.

    Counts, as one event per tick:
    - hip, thigh or calf on the floor (D69, the S3 harness body list);
    - any robot-on-robot contact (the organisers' self-contact: every geom pair, so it also
      covers a calf into its own hip and a wheel into the trunk, which "another leg" in the
      spec text does not);
    - a forward-kinematics clearance below its spec floor (knee 0.08, same side 0.25,
      left-right 0.24 m);
    - the organisers' minimum self clearance below `self_clearance_floor_m`.
    """
    has_floor_hit = state.leg_floor_contacts.any(dim=1)
    has_self_contact = state.self_contact_counts > 0
    floors_m = torch.tensor(
        config.fk_clearance_floors_m,
        dtype=state.fk_clearances_m.dtype,
        device=state.fk_clearances_m.device,
    )
    has_fk_breach = (state.fk_clearances_m < floors_m).any(dim=1)
    has_near_miss = state.min_self_clearance_m < config.self_clearance_floor_m
    return (has_floor_hit | has_self_contact | has_fk_breach | has_near_miss).float()


def available_torque_nm(state: S4StepState) -> Tensor:
    """Return float (num_envs, 16) torque available in the direction of the applied torque."""
    is_positive = state.applied_torques_nm >= 0
    return torch.where(
        is_positive, state.torque_upper_limits_nm, -state.torque_lower_limits_nm
    ).clamp(min=1e-6)


def torque(state: S4StepState, config: CostConfig) -> Tensor:
    """C3: overload runs plus shaping.

    1 when any joint has stayed above 0.8 tau_avail(omega) for longer than 0.1 s
    (`state.torque_overload_run_s`), plus `torque_shaping_weight` times
    sum_j max(0, |tau_j| / tau_avail_j - 0.6) over the 16 joints.
    """
    has_long_run = (state.torque_overload_run_s > config.torque_overload_run_s).any(dim=1)
    use_fraction = state.applied_torques_nm.abs() / available_torque_nm(state)
    shaping = (use_fraction - config.torque_shaping_onset_fraction).clamp(min=0.0).sum(dim=1)
    return has_long_run.float() + config.torque_shaping_weight * shaping
