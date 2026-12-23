"""The S3 output contract: the fixed, ordered vector S3 hands to S4 every tick (D42).

Sign convention for every vector field: body frame, x forward, y left, z up;
yaw rate positive counter-clockwise seen from above. ``mirror`` says how a
field behaves when the world is flipped left-right (y -> -y): "even" keeps its
value, "odd" changes sign, "unknown" where the design does not say yet.
"""

from dataclasses import dataclass
from typing import Literal

MirrorBehaviour = Literal["even", "odd", "unknown"]


@dataclass(frozen=True)
class ContractField:
    """One named block of the S3 output vector.

    Attributes
    ----------
    name : str
        Field name, unique in the contract.
    size : int
        Number of float32 slots the field takes.
    unit : str
        SI unit of every slot ("1" for probabilities, flags and scores).
    mirror : MirrorBehaviour
        Behaviour of each slot under a left-right flip, one entry per slot.
    source : str
        Decision or page the field comes from.
    """

    name: str
    size: int
    unit: str
    mirror: tuple[MirrorBehaviour, ...]
    source: str


_SIX_CAP_MIRROR: tuple[MirrorBehaviour, ...] = ("even",) * 6
_GOVERNED_MIRROR: tuple[MirrorBehaviour, ...] = ("even", "odd", "odd")

# Order is the contract: S4 reads these slots by position, so never reorder or
# resize without a new contract version and a retrained S4.
S3_OUTPUT_FIELDS = (
    ContractField("command_u", 3, "m/s, m/s, rad/s", _GOVERNED_MIRROR, "D42 stick slots"),
    ContractField("vx_max", 1, "m/s", ("even",), "D42 caps now"),
    ContractField("vx_min", 1, "m/s", ("even",), "D42 caps now (reverse, <= 0)"),
    ContractField("vy_max", 1, "m/s", ("even",), "D42 caps now (magnitude)"),
    ContractField("wz_max", 1, "rad/s", ("even",), "D42 caps now (magnitude)"),
    ContractField("a_brake_max", 1, "m/s2", ("even",), "D42 caps now"),
    ContractField("a_accel_max", 1, "m/s2", ("even",), "D42 caps now"),
    ContractField("vw_max", 1, "m/s2", ("even",), "D42 lean cap (v w)_max, A3"),
    ContractField(
        "torque_available_lb", 4, "N m", ("even",) * 4, "D42, D50 hip, thigh, calf, wheel"
    ),
    ContractField("caps_h05", 6, "m/s x4, m/s2 x2", _SIX_CAP_MIRROR, "D42 caps at +0.5 s"),
    ContractField("caps_h10", 6, "m/s x4, m/s2 x2", _SIX_CAP_MIRROR, "D42 caps at +1 s"),
    ContractField("p_fall", 1, "1", ("even",), "D42, D34 ensemble mean at u"),
    ContractField("p_fall_spread", 1, "1", ("even",), "D42, D39 ensemble spread at u"),
    ContractField("command_gap", 3, "m/s, m/s, rad/s", _GOVERNED_MIRROR, "D42 c - u"),
    ContractField("stand_flag", 1, "1", ("even",), "D42, A4"),
    ContractField("push_hold_flag", 1, "1", ("even",), "D42, A7"),
    ContractField("mode_scores", 3, "1", ("even",) * 3, "D48 roll, step, stair"),
    ContractField("safe_mode_flag", 1, "1", ("even",), "D49"),
)

# The six caps repeated at +0.5 s and +1 s, in this order inside caps_h05 / caps_h10.
HORIZON_CAP_NAMES = ("vx_max", "vx_min", "vy_max", "wz_max", "a_brake_max", "a_accel_max")
TORQUE_GROUP_NAMES = ("hip", "thigh", "calf", "wheel")
MODE_NAMES = ("roll", "step", "stair")


def _build_index() -> dict[str, tuple[int, int]]:
    index: dict[str, tuple[int, int]] = {}
    start = 0
    for field in S3_OUTPUT_FIELDS:
        if len(field.mirror) != field.size:
            raise ValueError(f"field {field.name} needs one mirror entry per slot")
        index[field.name] = (start, start + field.size)
        start += field.size
    return index


# Name -> (start, stop) slot range. Plain ints so TorchScript code can use them as constants.
S3_OUTPUT_SLICES = _build_index()
S3_OUTPUT_SIZE = sum(field.size for field in S3_OUTPUT_FIELDS)


def mirror_signs() -> list[float]:
    """Return +1 / -1 per slot for a left-right flip; NaN where the design does not say.

    Returns
    -------
    list of float, length S3_OUTPUT_SIZE
        Multiply a contract vector by these signs to mirror it.
    """
    sign_by_behaviour = {"even": 1.0, "odd": -1.0, "unknown": float("nan")}
    return [sign_by_behaviour[slot] for field in S3_OUTPUT_FIELDS for slot in field.mirror]
