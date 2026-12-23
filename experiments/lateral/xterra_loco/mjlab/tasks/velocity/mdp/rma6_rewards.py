"""RMA6 stage-2 reward terms: 80%-of-available torque gate, straight-line hold."""
from __future__ import annotations
import torch

_TMAX = {"calf": 80.0, "wheel": 14.0, "other": 40.0}
_WNL = {"calf": 9.51575, "wheel": 45.0, "other": 19.0315}


def _limits(names, dev):
    k = lambda n: "calf" if "calf" in n else "wheel" if "wheel" in n else "other"
    return (torch.tensor([_TMAX[k(n)] for n in names], device=dev),
            torch.tensor([_WNL[k(n)] for n in names], device=dev))


def torque_over_80(env, asset_name: str = "robot") -> torch.Tensor:
    """sum_j relu(|tau_j| / (0.8 * tau_avail_j(qd)) - 1), tau_avail from the DC torque-speed line (matches envsuite gate)."""
    robot = env.scene[asset_name]
    tmax, wnl = _limits(list(robot.joint_names), env.device)
    tq = robot.data.qfrc_actuator[:, -len(robot.joint_names):].abs()
    av = tmax * (1.0 - robot.data.joint_vel.abs() / wnl).clamp(min=0.0) + 1e-3
    return (tq / (0.8 * av) - 1.0).clamp(min=0.0, max=3.0).sum(dim=1)


def straight_hold(env, command_name: str = "twist", min_speed: float = 1.0) -> torch.Tensor:
    """Penalise yaw rate and lateral velocity (body frame) when the command is straight forward."""
    robot = env.scene["robot"]
    cmd = env.command_manager.get_command(command_name)
    straight = (cmd[:, 0].abs() > min_speed) & (cmd[:, 1].abs() < 0.05) & (cmd[:, 2].abs() < 0.05)
    v = robot.data.root_link_lin_vel_b; w = robot.data.root_link_ang_vel_b
    return straight.float() * (v[:, 1] ** 2 + 0.5 * w[:, 2] ** 2)


def stand_hip_pose(env, command_name: str = "twist", cmd_threshold: float = 0.1, asset_name: str = "robot") -> torch.Tensor:
    """Hip-abduction deviation from default while the command is ~zero.

    Gated ONLY on the command (not on upright / measured-still), so it keeps pulling the legs back to the
    default stance while the body starts to tip. Hip deviation sets stance width directly (rear legs pinching
    together and crossing is the observed standing failure)."""
    robot = env.scene[asset_name]
    cmd = env.command_manager.get_command(command_name)
    still = (cmd[:, :2].norm(dim=1) + cmd[:, 2].abs()) < cmd_threshold
    ids = [i for i, n in enumerate(robot.joint_names) if "hip" in n]
    dev = (robot.data.joint_pos[:, ids] - robot.data.default_joint_pos[:, ids]).abs().sum(dim=1)
    return still.float() * dev


def self_collision_hit(env, sensor_name: str = "self_collision", force_threshold: float = 1.0) -> torch.Tensor:
    """True for envs with any robot-vs-robot contact above ``force_threshold`` N during the last control step.

    Mirrors the evaluator's gate (any contact between two non-world geoms, joint-adjacent pairs excluded)."""
    d = env.scene[sensor_name].data
    if d.force_history is not None:
        return (torch.norm(d.force_history, dim=-1) > force_threshold).any(dim=-1).any(dim=-1)
    return d.found.squeeze(-1) > 0
