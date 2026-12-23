"""Write the deploy.yaml the organisers' evaluator reads, from a team submission template.

The template supplies every key and value we do not own (joint names, action
blocks, actuator limits, observation terms). The export overwrites: the
official gains and wheel clip (D86: no shim), the history settings of the
exported file and the declared command range. The result must have exactly
the template's keys (same keys as a team submission).
"""

import copy
import math
from dataclasses import dataclass
from pathlib import Path

import yaml

from deep.leg_actuators import EVALUATOR_HIP_THIGH_DC, EVALUATOR_KNEE_DC
from deep.s1.frame_layout import KNEE_JOINTS
from deep.s3.harness.run_options import (
    LEG_INDICES,
    OFFICIAL_LEG_KD,
    OFFICIAL_LEG_KP,
    OFFICIAL_WHEEL_KD,
    OFFICIAL_WHEEL_TARGET_CLIP_RAD_S,
)

WHEEL_INDICES = (3, 7, 11, 15)
FRAME_WIDTH = 60
Range = tuple[float, float]


class DeployContractError(ValueError):
    """The deploy.yaml breaks the export contract (keys, gains or history)."""


def check_evaluator_leg_limits(deploy: dict) -> None:
    """Require the exact nominal leg parameters the evaluator will read."""
    actuator = deploy.get("actuator") or {}
    fields = (
        deploy.get("effort_limit"),
        actuator.get("kind"),
        actuator.get("saturation_effort"),
        actuator.get("velocity_limit"),
    )
    joint_fields = [field for field in fields if isinstance(field, list) and len(field) == 16]
    if len(joint_fields) != len(fields):
        raise DeployContractError(
            "evaluator_dc requires a complete deploy.yaml actuator descriptor"
        )
    for index in LEG_INDICES:
        stall_nm, no_load_rad_s = (
            EVALUATOR_KNEE_DC if index in KNEE_JOINTS else EVALUATOR_HIP_THIGH_DC
        )
        actual = tuple(field[index] for field in joint_fields)
        if actual != (stall_nm, "dc_motor", stall_nm, no_load_rad_s):
            raise DeployContractError(
                f"evaluator_dc deploy.yaml leg joint {index} requires DC limits "
                f"{stall_nm} N m at {no_load_rad_s} rad/s no-load"
            )


@dataclass(frozen=True, kw_only=True)
class DeclaredCommands:
    """Declared stick ranges (m/s, m/s, rad/s) and vx_max (full stick, D78: open)."""

    lin_vel_x: Range
    lin_vel_y: Range
    ang_vel_z: Range
    vx_max_m_s: float


@dataclass(frozen=True, kw_only=True)
class DeployHistory:
    """History settings of the exported file."""

    history_ticks: int
    history_layout: str
    is_backfilled: bool


def _wheel_clip(block: dict, limit_rad_s: float) -> dict:
    names = block.get("joint_names", tuple(block.get("clip", {})))
    if not names:
        raise DeployContractError("velocity actions need joint_names or a named wheel clip")
    return {name: [-limit_rad_s, limit_rad_s] for name in names}


def _official_gains(
    deploy: dict, enforce_wheel_deploy_contract: bool, wheel_target_clip_rad_s: float
) -> None:
    stiffness, damping = list(deploy["stiffness"]), list(deploy["damping"])
    for index in LEG_INDICES:
        stiffness[index], damping[index] = OFFICIAL_LEG_KP, OFFICIAL_LEG_KD
    for index in WHEEL_INDICES:
        damping[index] = OFFICIAL_WHEEL_KD
        if enforce_wheel_deploy_contract:
            stiffness[index] = 0.0  # D86: wheel velocity control is damping only.
    deploy["stiffness"], deploy["damping"] = stiffness, damping
    for block in deploy["actions"].values():
        if block.get("kind") == "velocity":
            if (
                enforce_wheel_deploy_contract
                or wheel_target_clip_rad_s != OFFICIAL_WHEEL_TARGET_CLIP_RAD_S
            ):
                block["clip"] = _wheel_clip(block, wheel_target_clip_rad_s)
                continue
            for joint_name in block.get("clip", {}):
                clip = wheel_target_clip_rad_s
                block["clip"][joint_name] = [-clip, clip]


def build_deploy(
    template: dict,
    history: DeployHistory,
    commands: DeclaredCommands,
    *,
    enforce_wheel_deploy_contract: bool = True,
    wheel_target_clip_rad_s: float = OFFICIAL_WHEEL_TARGET_CLIP_RAD_S,
) -> dict:
    """Return the template with official gains, the export's history and the declared range."""
    deploy = copy.deepcopy(template)
    _official_gains(deploy, enforce_wheel_deploy_contract, wheel_target_clip_rad_s)
    deploy["history_size"] = history.history_ticks
    deploy["history_length"] = history.history_ticks - 1
    deploy["history_layout"] = history.history_layout
    deploy["history_backfill_first_frame"] = history.is_backfilled
    deploy["num_one_step_obs"] = FRAME_WIDTH
    deploy["twist_command"] = {
        "lin_vel_x": list(commands.lin_vel_x),
        "lin_vel_y": list(commands.lin_vel_y),
        "ang_vel_z": list(commands.ang_vel_z),
    }
    if enforce_wheel_deploy_contract:
        deploy["commands"]["vx_max"] = commands.vx_max_m_s
    else:
        deploy["commands"] = {"vx_max": commands.vx_max_m_s}
    check_deploy(
        deploy,
        template,
        enforce_wheel_deploy_contract=enforce_wheel_deploy_contract,
        wheel_target_clip_rad_s=wheel_target_clip_rad_s,
    )
    return deploy


def check_deploy(
    deploy: dict,
    template: dict,
    *,
    enforce_wheel_deploy_contract: bool = True,
    wheel_target_clip_rad_s: float = OFFICIAL_WHEEL_TARGET_CLIP_RAD_S,
) -> None:
    """Refuse a deploy.yaml with other keys than the template or non-official gains (D86)."""
    if not math.isfinite(wheel_target_clip_rad_s) or wheel_target_clip_rad_s <= 0:
        raise DeployContractError("wheel_target_clip_rad_s must be positive and finite")
    if set(deploy) != set(template):
        raise DeployContractError(
            f"deploy keys differ from the template: {sorted(set(deploy) ^ set(template))}"
        )
    for index in LEG_INDICES:
        if (deploy["stiffness"][index], deploy["damping"][index]) != (
            OFFICIAL_LEG_KP,
            OFFICIAL_LEG_KD,
        ):
            raise DeployContractError(f"joint {index}: leg gains are not official (D86)")
    for index in WHEEL_INDICES:
        if deploy["damping"][index] != OFFICIAL_WHEEL_KD:
            raise DeployContractError(f"joint {index}: wheel kd is not official (D86)")
        if enforce_wheel_deploy_contract and deploy["stiffness"][index] != 0.0:
            raise DeployContractError(f"joint {index}: wheel stiffness must be zero (D86)")
    if enforce_wheel_deploy_contract and deploy["commands"].keys() != template["commands"].keys():
        raise DeployContractError("commands keys differ from the template")
    if enforce_wheel_deploy_contract or wheel_target_clip_rad_s != OFFICIAL_WHEEL_TARGET_CLIP_RAD_S:
        _check_wheel_clips(deploy["actions"], template["actions"], wheel_target_clip_rad_s)
    if deploy["commands"]["vx_max"] != deploy["twist_command"]["lin_vel_x"][1]:
        raise DeployContractError("commands.vx_max must equal the declared lin_vel_x maximum")


def _check_wheel_clips(actions: dict, template_actions: dict, limit_rad_s: float) -> None:
    for action_name, template_block in template_actions.items():
        if template_block.get("kind") != "velocity":
            continue
        block = actions.get(action_name, {})
        if block.get("kind") != "velocity" or block.get("clip") != _wheel_clip(
            template_block, limit_rad_s
        ):
            raise DeployContractError("velocity clip does not match wheel_target_clip_rad_s")


def read_yaml(path: Path) -> dict:
    """Read a YAML mapping."""
    with path.open(encoding="utf-8") as stream:
        return yaml.safe_load(stream)


def write_yaml(deploy: dict, path: Path) -> None:
    """Write the deploy mapping with stable key order."""
    with path.open("w", encoding="utf-8") as stream:
        yaml.safe_dump(deploy, stream, sort_keys=False)
