"""Gradual braking target and leg-ground contact penalty (T18).

DARK_DECEL=a (m/s^2, unset/0 = off): when the forward command drops, the rewards that judge forward speed (tracking x,
the 1 s average, overspeed) see a reference that falls at most a * dt per step from the robot's speed instead of the raw
command:  ref_t = max(cmd, min(ref_{t-1}, max(v, cmd)) - a dt), and ref = cmd when cmd >= that (speeding up is not
limited). Reverse commands (cmd < 0) are passed through. The policy still observes the raw command; nothing is filtered
outside training.
"""
from __future__ import annotations

import os

import torch

DECEL = float(os.environ.get("DARK_DECEL", "0") or 0.0)
GATE_IDLE = os.environ.get("DARK_BRAKE_GATE", "0") == "1"   # idle-pose / idle-motion terms follow the braking ramp too


def forward_ref(env, cmd_x: torch.Tensor) -> torch.Tensor:
    """The forward speed the rewards should ask for this step (raw command when DARK_DECEL is off)."""
    decel = float(os.environ.get("DARK_DECEL", str(DECEL)) or 0.0)
    if decel <= 0.0:
        return cmd_x
    step = int(env.common_step_counter)
    cached = getattr(env, "_xt_brake", None)
    if cached is not None and cached[0] == step and cached[1].shape == cmd_x.shape:
        return cached[1]
    v = env.scene["robot"].data.root_link_lin_vel_b[:, 0]
    prev = getattr(env, "_xt_brake_prev", None)
    fresh = env.episode_length_buf <= 1
    if prev is None or prev.shape != cmd_x.shape:
        prev = torch.maximum(v, cmd_x)
    prev = torch.where(fresh, torch.maximum(v, cmd_x), prev)
    ramp = torch.minimum(prev, torch.maximum(v, cmd_x)) - decel * float(env.step_dt)
    ref = torch.maximum(cmd_x, ramp)
    ref = torch.where(cmd_x < 0.0, cmd_x, ref)
    env._xt_brake_prev = ref.detach()
    env._xt_brake = (step, ref.detach())
    return ref


def gated_cmd(env, cmd: torch.Tensor) -> torch.Tensor:
    """The command the idle terms should judge: x follows the braking ramp when DARK_BRAKE_GATE=1 and DARK_DECEL > 0,
    so "no command" starts when the ramp reaches zero, not at the instant the stick is released."""
    if not GATE_IDLE or DECEL <= 0.0:
        return cmd
    out = cmd.clone()
    out[:, 0] = forward_ref(env, cmd[:, 0])
    return out


def brake_pitch(env, command_name: str = "twist", g_span: float = 0.15, rate_span: float = 1.5) -> torch.Tensor:
    """While the robot is being asked to slow down (forward speed more than 0.3 m/s above the command):
    (gx / g_span)^2 + (pitch rate / rate_span)^2. gx is the forward part of the gravity direction in the body
    (0.15 is about 8.6 deg of pitch). Zero in every other state, so cruising and the launch are not touched."""
    cmd_x = env.command_manager.get_command(command_name)[:, 0]
    d = env.scene["robot"].data
    vx = d.root_link_lin_vel_b[:, 0]
    braking = ((vx - cmd_x) > 0.3) & (vx > 0.3)
    gx = d.projected_gravity_b[:, 0]
    q = d.root_link_ang_vel_b[:, 1]
    return braking.float() * (torch.square(gx / g_span) + torch.square(q / rate_span))


def leg_ground_touch(env, sensor_name: str, f_min: float = 1.0) -> torch.Tensor:
    """1 when any thigh, calf or trunk collision geom presses on the ground this step."""
    f = env.scene[sensor_name].data.force
    mag = torch.norm(f, dim=-1).reshape(f.shape[0], -1)
    return (mag > f_min).any(dim=1).float()
