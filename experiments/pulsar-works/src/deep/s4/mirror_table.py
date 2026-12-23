"""Left-right mirror tables for every S4 vector, from one rule (D109 Q7).

A mirrored sample mirrors everything: the world, the state, the S2 belief and
the S3 outputs. One rule, applied to named entries:

- lateral quantities flip sign: vy, yaw rate, roll (and roll rate), the y
  part of gravity / acceleration, side slope, lateral caps and pushes, the
  payload y offset, and the hip (abduction, MJCF axis x) joints;
- left / right per-leg entries swap: FL <-> FR, RL <-> RR;
- everything else is kept.

A hip joint's torque limits swap lower <-> upper with the sign flip
(mirrored lower = -upper). Spreads (``.sigma``) and probabilities (``.p``)
never flip: they are magnitudes. Each table is a ``MirrorTable``, which
already rejects a table that is not its own inverse.
"""

import math
import re

from deep.s0.parameters import WORLD_PARAMETER_NAMES
from deep.s1.frame_layout import FRAME_SIZE
from deep.s2.belief_vector import BELIEF_COLUMN_NAMES
from deep.s3.limiter.contract import S3_OUTPUT_FIELDS, mirror_signs
from deep.s4.observations.privileged import PRIVILEGED_STATE_FIELDS
from deep.s4.ppo.mirror import MirrorTable, MirrorTables
from deep.s4.state import FIELD_SHAPES, FK_CLEARANCE_NAMES

LEG_NAMES = ("FL", "FR", "RL", "RR")
JOINT_NAMES = tuple(
    f"{leg}_{part}" for leg in LEG_NAMES for part in ("hip", "thigh", "calf", "wheel")
)
LEG_BODY_NAMES = tuple(f"{leg}_{part}" for leg in LEG_NAMES for part in ("hip", "thigh", "calf"))
_SIDE_SWAP = {"FL": "FR", "FR": "FL", "RL": "RR", "RR": "RL"}
_LEG_TOKEN = re.compile(r"(?<![A-Za-z])(FL|FR|RL|RR)(?![A-Za-z])")

# S2 belief heads whose mean flips sign (lateral quantities).
BELIEF_ODD_HEADS = ("vy", "vy_com", "side_slope")
# World parameters whose value flips sign; the rest are kept (no per-side world values yet).
WORLD_ODD_NAMES = ("side_deg", "payload_y")
# The gyro_bias, grav_bias and joint_zero world values are magnitudes of symmetric
# per-axis or per-joint draws. Reflection changes individual samples, with the same scale.

Entry = tuple[str, float]  # (name, sign); the partner is found by name.


def swap_side(name: str) -> str:
    """Return ``name`` with every leg token swapped left <-> right (FL <-> FR, RL <-> RR)."""
    return _LEG_TOKEN.sub(lambda match: _SIDE_SWAP[match.group(1)], name)


def _joint_entries(prefix: str) -> list[Entry]:
    return [(f"{prefix}.{joint}", -1.0 if joint.endswith("_hip") else 1.0) for joint in JOINT_NAMES]


def _vector_entries(prefix: str, signs: tuple[float, ...]) -> list[Entry]:
    return [(f"{prefix}.{index}", sign) for index, sign in enumerate(signs)]


def frame_entries() -> list[Entry]:
    """Entries of the 60-number S1 frame (`deep.s1.frame_layout` order)."""
    entries = (
        _vector_entries("command", (1.0, -1.0, -1.0))  # vx, vy, wz
        + _vector_entries("body_rate", (-1.0, 1.0, -1.0))  # roll, pitch, yaw rates
        + _vector_entries("gravity", (1.0, -1.0, 1.0))
        + _joint_entries("joint_positions")
        + _joint_entries("joint_speeds")
        + _joint_entries("last_action")
        + _vector_entries("pose_command", (1.0, 1.0, -1.0))  # height, pitch, roll
    )
    assert len(entries) == FRAME_SIZE
    return entries


def belief_entries() -> list[Entry]:
    """Entries of the S2 belief vector (`deep.s2.belief_vector` column order)."""
    entries = []
    for column in BELIEF_COLUMN_NAMES:
        head, part = column.rsplit(".", 1)
        is_odd = head in BELIEF_ODD_HEADS and part == "mu"
        entries.append((f"belief.{column}", -1.0 if is_odd else 1.0))
    return entries


def contract_entries() -> list[Entry]:
    """Entries of the S3 contract, signs from its own mirror tags (`contract.mirror_signs`)."""
    signs = mirror_signs()
    names = [f"s3.{field.name}.{slot}" for field in S3_OUTPUT_FIELDS for slot in range(field.size)]
    if any(math.isnan(sign) for sign in signs):
        raise ValueError("the S3 contract still has slots with unknown mirror behaviour")
    return list(zip(names, signs, strict=True))


def action_entries() -> list[Entry]:
    """Entries of the 16 actions (joint order of the S1 frame)."""
    return _joint_entries("action")


_STATE_SIGNS = {
    "base_linear_velocity_body_m_s": (1.0, -1.0, 1.0),
    "base_angular_velocity_body_rad_s": (-1.0, 1.0, -1.0),
    "gravity_body_frame": (1.0, -1.0, 1.0),
    "base_linear_acceleration_body_m_s2": (1.0, -1.0, 1.0),
    "heading_error_rad": (-1.0,),
    "velocity_commands": (1.0, -1.0, -1.0),
    "pose_commands": (1.0, 1.0, -1.0),
}
_PER_JOINT_FIELDS = (
    "joint_positions_rad",
    "joint_velocities_rad_s",
    "applied_torques_nm",
    "previous_actions",
    "previous_previous_actions",
)


def _state_field_entries(name: str) -> list[Entry]:
    if name in _PER_JOINT_FIELDS:
        return _joint_entries(name)
    if name in ("torque_lower_limits_nm", "torque_upper_limits_nm", "torque_overload_run_s"):
        return [(f"{name}.{joint}", 1.0) for joint in JOINT_NAMES]
    if name in ("wheel_contacts", "wheel_contact_slip_m_s"):
        return [(f"{name}.{leg}", 1.0) for leg in LEG_NAMES]
    if name == "leg_floor_contacts":
        return [(f"{name}.{body}", 1.0) for body in LEG_BODY_NAMES]
    if name == "fk_clearances_m":
        return [(f"{name}.{clearance}", 1.0) for clearance in FK_CLEARANCE_NAMES]
    size = 1
    for length in FIELD_SHAPES[name]:
        size *= length
    return _vector_entries(name, _STATE_SIGNS.get(name, (1.0,) * size))


def privileged_entries() -> list[Entry]:
    """Entries of the critic's privileged state (`PRIVILEGED_STATE_FIELDS` order)."""
    return [entry for name in PRIVILEGED_STATE_FIELDS for entry in _state_field_entries(name)]


def world_entries(world_columns: tuple[str, ...] = WORLD_PARAMETER_NAMES) -> list[Entry]:
    """Entries of the world values (`WORLD_PARAMETER_NAMES` order)."""
    return [
        (f"world.{name}", -1.0 if name in (*WORLD_ODD_NAMES, "grip_split_ratio") else 1.0)
        for name in world_columns
    ]


def _partner(name: str) -> str:
    """Return the partner entry; a hip torque limit pairs lower with upper (sign flip)."""
    partner = swap_side(name)
    if not partner.endswith("_hip"):
        return partner
    if partner.startswith("torque_lower_limits_nm."):
        return partner.replace("torque_lower_limits_nm.", "torque_upper_limits_nm.")
    if partner.startswith("torque_upper_limits_nm."):
        return partner.replace("torque_upper_limits_nm.", "torque_lower_limits_nm.")
    return partner


def _hip_limit_sign(name: str) -> float:
    is_hip_limit = name.endswith("_hip") and name.startswith(
        ("torque_lower_limits_nm.", "torque_upper_limits_nm.")
    )
    return -1.0 if is_hip_limit else 1.0


def build_table(entries: list[Entry]) -> MirrorTable:
    """Turn named entries into a ``MirrorTable`` (permutation by name, sign per entry)."""
    names = [name for name, _ in entries]
    index_by_name = {name: index for index, name in enumerate(names)}
    if len(index_by_name) != len(names):
        raise ValueError("mirror entry names must be unique")
    permutation, signs = [], []
    for name, rule_sign in entries:
        permutation.append(index_by_name[_partner(name)])
        signs.append(rule_sign * _hip_limit_sign(name))
    return MirrorTable(tuple(permutation), tuple(signs))


def actor_entries() -> list[Entry]:
    """Entries of the B0 actor input: S1 frame, S2 belief, S3 contract (E0 layout)."""
    return frame_entries() + belief_entries() + contract_entries()


def critic_entries(
    *,
    include_wheel_terrain_height: bool = False,
    world_columns: tuple[str, ...] = WORLD_PARAMETER_NAMES,
) -> list[Entry]:
    """Entries of the critic input: actor input, privileged state, world values.

    ``include_wheel_terrain_height`` adds the D109 Q34 block (one per wheel, swapped).
    """
    terrain = (
        [(f"wheel_terrain_height_m.{leg}", 1.0) for leg in LEG_NAMES]
        if include_wheel_terrain_height
        else []
    )
    return actor_entries() + privileged_entries() + world_entries(world_columns) + terrain


def mirror_tables(
    *,
    include_wheel_terrain_height: bool = False,
    world_columns: tuple[str, ...] = WORLD_PARAMETER_NAMES,
) -> MirrorTables:
    """Return the actor, critic and action tables for PPO mirror augmentation."""
    critic = critic_entries(
        include_wheel_terrain_height=include_wheel_terrain_height, world_columns=world_columns
    )
    return MirrorTables(
        actor_observations=build_table(actor_entries()),
        critic_observations=build_table(critic),
        actions=build_table(action_entries()),
    )


def table_report(entries: list[Entry]) -> list[dict]:
    """Return one row per entry (name, partner, sign, review flag) for the design session."""
    table = build_table(entries)
    names = [name for name, _ in entries]
    return [
        {
            "name": name,
            "partner": names[table.permutation[index]],
            "sign": table.signs[index],
            "needs_review": False,
        }
        for index, name in enumerate(names)
    ]
