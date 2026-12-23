"""Write the deploy.yaml the organisers' evaluator reads, from a team submission template.

The template supplies every key and value we do not own (joint names, action
blocks, actuator limits, observation terms). The export overwrites: the
official gains and wheel clip (D86: no shim), the history settings of the
exported file and the declared command range. The result must have exactly
the template's keys (same keys as a team submission).
"""

import copy
from dataclasses import dataclass
from pathlib import Path

import yaml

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


def _official_gains(deploy: dict) -> None:
    stiffness, damping = list(deploy["stiffness"]), list(deploy["damping"])
    for index in LEG_INDICES:
        stiffness[index], damping[index] = OFFICIAL_LEG_KP, OFFICIAL_LEG_KD
    for index in WHEEL_INDICES:
        damping[index] = OFFICIAL_WHEEL_KD
    deploy["stiffness"], deploy["damping"] = stiffness, damping
    for block in deploy["actions"].values():
        if block.get("kind") == "velocity":
            for joint_name in block.get("clip", {}):
                clip = OFFICIAL_WHEEL_TARGET_CLIP_RAD_S
                block["clip"][joint_name] = [-clip, clip]


def build_deploy(template: dict, history: DeployHistory, commands: DeclaredCommands) -> dict:
    """Return the template with official gains, the export's history and the declared range."""
    deploy = copy.deepcopy(template)
    _official_gains(deploy)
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
    deploy["commands"] = {"vx_max": commands.vx_max_m_s}
    check_deploy(deploy, template)
    return deploy


def check_deploy(deploy: dict, template: dict) -> None:
    """Refuse a deploy.yaml with other keys than the template or non-official gains (D86)."""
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
    if deploy["commands"]["vx_max"] != deploy["twist_command"]["lin_vel_x"][1]:
        raise DeployContractError("commands.vx_max must equal the declared lin_vel_x maximum")


def read_yaml(path: Path) -> dict:
    """Read a YAML mapping."""
    with path.open(encoding="utf-8") as stream:
        return yaml.safe_load(stream)


def write_yaml(deploy: dict, path: Path) -> None:
    """Write the deploy mapping with stable key order."""
    with path.open("w", encoding="utf-8") as stream:
        yaml.safe_dump(deploy, stream, sort_keys=False)
