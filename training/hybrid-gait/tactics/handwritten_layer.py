"""The hand-written (non-learned) parts wrapped around the learned network in the submitted files.

This is a plain restatement of what the exported TorchScript module does, for reading and for unit tests. The TorchScript
file is the ground truth: tests/test_module_guards.py checks the claims below against the real file.

Observation layout of the exported module (term-major, oldest frame first): the first 3*H numbers are the command term,
H frames of (vx, vy, wz); H is the history length of the policy.

Four pieces:
  1. heading hold      : outer loop on an estimated heading, writes the yaw-rate command the network sees
  2. forward remap/cap : the command above `lo` is stretched by `k` and saturated at `cap`
  3. input guards      : reverse, lateral and yaw commands are clamped to the ranges the network was trained on
  4. generator values  : three numbers of the open-loop gait generator that sits in front of the network
"""
from __future__ import annotations

import os
import torch

# ---- configuration of the two submitted files ------------------------------------------------------------------------
F3V7 = dict(yaw_k=1.0, yaw_i=0.25, remap_lo=5.0, remap_k=1.5, remap_cap=6.5, vx_min=-0.5, vy_max=0.5, wz_max=0.5,
            generator=dict(accel_launch=12.0, accel=4.0, v_release=3.2))
F3V7_CAP5 = dict(F3V7, remap_lo=5.0, remap_k=0.0, remap_cap=99.0)      # forward command saturates at 5.0 m/s


def active_f3v7_cfg() -> dict:
    """Return F3V7 config with optional env-flag overrides (default off => identical to F3V7)."""
    cfg = {**F3V7, "generator": dict(F3V7["generator"])}
    if os.environ.get("DARK_CMD_CAP"):
        cfg["remap_cap"] = float(os.environ["DARK_CMD_CAP"])
    if os.environ.get("DARK_B_MAX"):
        cfg["generator"]["b_max"] = float(os.environ["DARK_B_MAX"])
    return cfg


# ---- 1. heading hold -----------------------------------------------------------------------------------------------
def heading_rate(wy, wz, gy, gz):
    """World yaw rate from body pitch/yaw rates (wy, wz) and the gravity vector in the body frame (gy, gz).
    Inverts the Euler kinematics; needs no attitude estimate. wy, wz in rad/s (the observation holds them scaled by 0.25)."""
    return -(wy * gy + wz * gz) / (gy * gy + gz * gz).clamp(min=0.25)


def yaw_hold(psi, psi_i, psi_dot, wz_cmd, v_ref, dt, k, ki=0.0, lim=0.6):
    """Heading outer loop. While the driver does not steer (|wz_cmd| < 0.02) and the gait is running (v_ref > 0.5):
    integrate the estimated heading rate into `psi`, and command -k*psi - ki*integral(psi), clamped to +-lim rad/s.
    Otherwise the state is zeroed and the driver's command passes through (the hold gives way to the driver)."""
    on = (wz_cmd.abs() < 0.02) & (v_ref > 0.5)
    psi = torch.where(on, psi + psi_dot * dt, torch.zeros_like(psi))
    if ki > 0.0:
        psi_i = torch.where(on, torch.clamp(psi_i + psi * dt, -lim / ki, lim / ki), torch.zeros_like(psi))
    out = torch.where(on, torch.clamp(-k * psi - ki * psi_i, -lim, lim), wz_cmd)
    return psi, psi_i, out


# ---- 2. forward remap and cap ---------------------------------------------------------------------------------------
def remap_forward(v, lo, k, cap):
    """v <= lo: unchanged. Above lo: lo + (v - lo) * k, saturated at `cap`.
    F3v7: a full stick of 6.0 (or anything above) becomes 6.5, the measured best command for this network."""
    return torch.where(v > lo, torch.clamp(lo + (v - lo) * k, max=cap), v)


# ---- 3. input guards ------------------------------------------------------------------------------------------------
def guard_commands(cmd, vx_min, vy_max, wz_max):
    """cmd [..., 3] = (vx, vy, wz). The network was trained on vx >= -0.5, |vy| <= 0.5, |wz| <= 0.5; a standing spin command of
    2.0 rad/s (inside the organisers' battery) made the unguarded policy fall."""
    vx = torch.clamp(cmd[..., 0], min=vx_min)
    vy = torch.clamp(cmd[..., 1], min=-vy_max, max=vy_max)
    wz = torch.clamp(cmd[..., 2], min=-wz_max, max=wz_max)
    return torch.stack((vx, vy, wz), dim=-1)


def input_layer(cmd, cfg=None):
    """Order used in the module: remap the forward command, then clamp all three components."""
    if cfg is None:
        cfg = active_f3v7_cfg()
    c = cmd.clone()
    c[..., 0] = remap_forward(c[..., 0], cfg["remap_lo"], cfg["remap_k"], cfg["remap_cap"])
    return guard_commands(c, cfg["vx_min"], cfg["vy_max"], cfg["wz_max"])


# ---- 4. generator values --------------------------------------------------------------------------------------------
# Defaults of the checkpoint -> values in the submitted files:  accel_launch 7.0 -> 12.0 (launch acceleration of the
# speed reference), accel 2.5 -> 4.0 (acceleration of the speed reference while running), v_release 2.5 -> 3.2
# (speed reference at which the launch latch hands over to the gait). These three were stacked by scanning one
# factor at a time (scripts/gscan2.sh); together they moved the flat 100 m from 18.06-18.26 s to 17.74-17.90 s.
