"""RMA10 reward terms: a real diagonal trot at every moving speed, balanced wheel torque, no heading drift,
and a configurable fraction of the 80 %-of-available torque limit (training margin below the evaluator's gate)."""
from __future__ import annotations
import torch
from xterra_loco.mjlab.tasks.velocity.mdp.rma6_rewards import _limits

_LEGS = ("FL", "FR", "RL", "RR")


def _leg_ids(robot, part):
    names = list(robot.joint_names)
    return [names.index(f"{l}_{part}_joint") for l in _LEGS]


def _move_gate(env, command_name, v_start):
    """0..1: commanded forward speed above v_start AND the body is actually moving forward."""
    cmd = env.command_manager.get_command(command_name)
    v = env.scene["robot"].data.root_link_lin_vel_b[:, 0].abs()
    g = ((cmd[:, 0].abs() - v_start) / 0.5).clamp(0.0, 1.0)
    return g * (v / 1.0).clamp(0.0, 1.0)


def trot_diag_sync(env, command_name: str = "twist", v_start: float = 1.2, asset_name: str = "robot") -> torch.Tensor:
    """Diagonal legs in phase: thigh/calf deviation of FL == RR and FR == RL (sum of squares)."""
    robot = env.scene[asset_name]
    q = robot.data.joint_pos - robot.data.default_joint_pos
    out = 0.0
    for part in ("thigh", "calf"):
        d = q[:, _leg_ids(robot, part)]          # FL FR RL RR
        out = out + (d[:, 0] - d[:, 3]) ** 2 + (d[:, 1] - d[:, 2]) ** 2
    return _move_gate(env, command_name, v_start) * out


def trot_pair_antiphase(env, command_name: str = "twist", v_start: float = 1.2, asset_name: str = "robot") -> torch.Tensor:
    """The two diagonal pairs swing out of phase: velocities of the left/right legs on the same axle cancel
    (FL+FR and RL+RR), so a pair never swings together (no bounding / pronking / one-leg limp)."""
    robot = env.scene[asset_name]
    out = 0.0
    for part in ("thigh", "calf"):
        v = robot.data.joint_vel[:, _leg_ids(robot, part)]
        out = out + (v[:, 0] + v[:, 1]) ** 2 + (v[:, 2] + v[:, 3]) ** 2
    return _move_gate(env, command_name, v_start) * out


def wheel_torque_balance(env, command_name: str = "twist", v_start: float = 1.0, asset_name: str = "robot") -> torch.Tensor:
    """One wheel carrying more than the others (the limping RR wheel) is what breaks the 80 % torque rule."""
    robot = env.scene[asset_name]
    ids = [list(robot.joint_names).index(f"{l}_wheel_joint") for l in _LEGS]
    tw = robot.data.qfrc_actuator[:, -len(robot.joint_names):][:, ids].abs()
    return _move_gate(env, command_name, v_start) * (tw.max(dim=1).values - tw.mean(dim=1)) ** 2


def heading_drift(env, command_name: str = "twist", k: float = 1.0, asset_name: str = "robot") -> torch.Tensor:
    """Straight command: penalise the integrated heading error (yaw drift, the 'moves in circles' failure) and
    the instantaneous yaw rate. Resets when the command is not straight or the episode restarts."""
    robot = env.scene[asset_name]
    cmd = env.command_manager.get_command(command_name)
    straight = (cmd[:, 0].abs() > 0.3) & (cmd[:, 1].abs() < 0.05) & (cmd[:, 2].abs() < 0.05)
    wz = robot.data.root_link_ang_vel_b[:, 2]
    st = getattr(env, "_r10_yaw_int", None)
    if st is None or st.shape[0] != wz.shape[0]:
        st = torch.zeros_like(wz)
    st = torch.where(straight & (env.episode_length_buf > 1), st + wz * env.step_dt, torch.zeros_like(st))
    env._r10_yaw_int = st
    return straight.float() * ((k * st.abs()).clamp(max=1.0) + 0.5 * wz.abs())


def torque_over_frac(env, frac: float = 0.65, asset_name: str = "robot") -> torch.Tensor:
    """sum_j relu(|tau_j| / (frac * tau_avail_j(qd)) - 1): like torque_over_80 with an adjustable training margin."""
    robot = env.scene[asset_name]
    tmax, wnl = _limits(list(robot.joint_names), env.device)
    tq = robot.data.qfrc_actuator[:, -len(robot.joint_names):].abs()
    av = tmax * (1.0 - robot.data.joint_vel.abs() / wnl).clamp(min=0.0) + 1e-3
    return (tq / (frac * av) - 1.0).clamp(min=0.0, max=3.0).sum(dim=1)


def rel_vx_track(env, command_name: str = "twist", rel_tol: float = 0.04, v_lo: float = 0.15, v_hi: float = 1.6,
                 asset_name: str = "robot") -> torch.Tensor:
    """Straight forward command in [v_lo, v_hi]: penalise the RELATIVE speed error beyond rel_tol. The benchmark's max reliable
    speed needs <= 10 % error at every command starting from 0.25 m/s, and the 100 m dash runs at that speed."""
    robot = env.scene[asset_name]
    cmd = env.command_manager.get_command(command_name)
    c = cmd[:, 0]
    ok = (c > v_lo) & (c < v_hi) & (cmd[:, 1].abs() < 0.05) & (cmd[:, 2].abs() < 0.05)
    err = (robot.data.root_link_lin_vel_b[:, 0] - c).abs() / c.clamp(min=0.2)
    return ok.float() * (err - rel_tol).clamp(min=0.0, max=1.0)


def _legs4(env, part, asset_name="robot"):
    robot = env.scene[asset_name]
    q = robot.data.joint_pos - robot.data.default_joint_pos
    return q[:, _leg_ids(robot, part)]            # columns FL FR RL RR


def _trot_modes(d):
    """4-leg modes: common (pronk), trot (FL,RR vs FR,RL), pitch rock (front vs rear), roll (left vs right)."""
    fl, fr, rl, rr = d[:, 0], d[:, 1], d[:, 2], d[:, 3]
    return (fl + fr + rl + rr) / 4, (fl - fr - rl + rr) / 4, (fl + fr - rl - rr) / 4, (fl - fr + rl - rr) / 4


def trot_mode_purity(env, command_name: str = "twist", v_start: float = 1.5, asset_name: str = "robot") -> torch.Tensor:
    """Energy outside the trot pattern (pronk, rock, roll). Zero <=> FL-RR and FR-RL in phase and FR-RR, FL-RL, RR-RL, FR-FL out of phase."""
    out = 0.0
    for part in ("thigh", "calf"):
        c, t, p, r = _trot_modes(_legs4(env, part, asset_name))
        out = out + c ** 2 + p ** 2 + r ** 2
    return _move_gate(env, command_name, v_start) * out


def trot_amplitude(env, command_name: str = "twist", v_start: float = 1.5, cap: float = 0.12, asset_name: str = "robot") -> torch.Tensor:
    """Reward swinging in the trot pattern (capped), so the legs step instead of staying still."""
    _, t, _, _ = _trot_modes(_legs4(env, "thigh", asset_name))
    return _move_gate(env, command_name, v_start) * t.abs().clamp(max=cap)
