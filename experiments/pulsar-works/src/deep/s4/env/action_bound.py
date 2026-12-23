"""Leg action bound B from the robot's joint ranges (D109 Q25).

B = max over leg joints j of max(|q_lo_j - q0_j|, |q_hi_j - q0_j|) / s_j, with the
ranges from the organisers' MJCF, q0 the deploy stance and s the leg action scale
(0.125 rad hip, 0.25 rad thigh and calf, s4-st-out). With a = B tanh(z) every leg
target q0 + s a can then reach both joint limits and no further than the widest.

CLI: ``python -m deep.s4.env.action_bound --robot-xml PATH --default-joint-positions
q1,...,q16`` prints the per-joint report as JSON.
"""

import json
from argparse import ArgumentParser
from collections.abc import Mapping, Sequence
from importlib import import_module
from pathlib import Path

from deep.s4.env.config import HIP_ACTION_SCALE_RAD, THIGH_CALF_ACTION_SCALE_RAD
from deep.s4.mirror_table import JOINT_NAMES


def leg_action_scales_rad() -> dict[str, float]:
    """Return the leg action scale (rad per action unit) of every leg joint name."""
    return {
        name: HIP_ACTION_SCALE_RAD if name.endswith("_hip") else THIGH_CALF_ACTION_SCALE_RAD
        for name in JOINT_NAMES
        if not name.endswith("_wheel")
    }


def leg_action_bound_report(
    joint_ranges_rad: Mapping[str, tuple[float, float]],
    default_joint_positions_rad: Sequence[float],
) -> dict:
    """Return B and the per-joint reach behind it.

    Parameters
    ----------
    joint_ranges_rad
        Leg joint name (e.g. "FL_hip") -> (lower, upper) limit in rad.
    default_joint_positions_rad
        q0 for the 16 joints in policy order (FL, FR, RL, RR x hip, thigh, calf, wheel).
    """
    if len(default_joint_positions_rad) != len(JOINT_NAMES):
        raise ValueError("default_joint_positions_rad needs 16 values in policy order")
    default_by_name = dict(zip(JOINT_NAMES, default_joint_positions_rad, strict=True))
    joints = {}
    for name, scale_rad in leg_action_scales_rad().items():
        lower_rad, upper_rad = joint_ranges_rad[name]
        reach_rad = max(
            abs(lower_rad - default_by_name[name]), abs(upper_rad - default_by_name[name])
        )
        joints[name] = {
            "range_rad": [lower_rad, upper_rad],
            "default_rad": default_by_name[name],
            "scale_rad": scale_rad,
            "action_reach": reach_rad / scale_rad,
        }
    widest = max(joints, key=lambda name: joints[name]["action_reach"])
    return {
        "leg_action_bound": joints[widest]["action_reach"],
        "widest_joint": widest,
        "joints": joints,
    }


def leg_action_bound(
    joint_ranges_rad: Mapping[str, tuple[float, float]],
    default_joint_positions_rad: Sequence[float],
) -> float:
    """Return B (action units) for ``S4EnvConfig.leg_action_bound``."""
    return leg_action_bound_report(joint_ranges_rad, default_joint_positions_rad)[
        "leg_action_bound"
    ]


def mjcf_leg_joint_ranges(robot_xml_path: Path) -> dict[str, tuple[float, float]]:
    """Compile the robot MJCF and return every leg joint's range (rad), names without "_joint"."""
    mujoco = import_module("mujoco")
    model = mujoco.MjModel.from_xml_path(str(robot_xml_path))
    ranges = {}
    for name in leg_action_scales_rad():
        joint_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"{name}_joint")
        if joint_id < 0:
            raise ValueError(f"{robot_xml_path} has no joint {name}_joint")
        lower_rad, upper_rad = (float(value) for value in model.jnt_range[joint_id])
        ranges[name] = (lower_rad, upper_rad)
    return ranges


def main() -> None:
    """Print the leg action bound report of a robot file and stance."""
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--robot-xml", type=Path, required=True)
    parser.add_argument("--default-joint-positions", required=True, help="16 comma-separated rad")
    args = parser.parse_args()
    default_rad = [float(value) for value in args.default_joint_positions.split(",")]
    report = leg_action_bound_report(mjcf_leg_joint_ranges(args.robot_xml), default_rad)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
