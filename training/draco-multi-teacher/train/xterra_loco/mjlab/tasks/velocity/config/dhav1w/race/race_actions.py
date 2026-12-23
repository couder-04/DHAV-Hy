"""DRACO-X / RMA4 CPG Action Prior and Skating Controller for DHAV-Hy.

Adds a phase-locked diagonal CPG reference to leg joint position targets:
    q_i^{cmd} = q_i^{def} + K_i a_i + g_v A_i(v) sin(phi + psi_i)

Diagonal offsets:
    psi_FL = psi_RR = 0.0,   psi_FR = psi_RL = pi.

When forward velocity command v_x exceeds v_on (3.0 m/s), the CPG activates
smoothly up to v_off (3.6 m/s), driving diagonal leg strokes that push the
quadruped past the pure-rolling limit (~3.096 - 3.44 m/s) up to 4.5 - 5.0 m/s.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from mjlab.envs.manager_based_rl_env import ManagerBasedRlEnv

try:
    from mjlab.envs.mdp.actions import JointPositionAction, JointPositionActionCfg
except ImportError:
    # Standalone fallback when mjlab is not in PYTHONPATH
    class JointPositionAction:
        def __init__(self, cfg, env):
            self.cfg = cfg
            self._env = env
            self._target_names = []
            self._processed_actions = None

        def process_actions(self, actions: torch.Tensor) -> None:
            self._processed_actions = actions.clone()

    class JointPositionActionCfg:
        pass


_DIAGONAL_PHASES = {
    "FL": 0.0,
    "RR": 0.0,
    "FR": math.pi,
    "RL": math.pi,
}


def compute_cpg_delta(
    cmd_vx: torch.Tensor,
    time_s: torch.Tensor,
    leg: str,
    joint_type: str = "thigh",
    v_on: float = 3.0,
    v_off: float = 3.6,
    f0: float = 1.5,
    kf: float = 0.4,
    f_min: float = 1.5,
    f_max: float = 4.0,
    v0: float = 3.0,
    amp_thigh: float = 0.15,
    amp_thigh_k: float = 0.10,
    amp_thigh_max: float = 0.50,
    amp_calf: float = 0.10,
    amp_calf_k: float = 0.08,
    amp_calf_max: float = 0.35,
    calf_lag: float = 0.20,
) -> torch.Tensor:
    """Compute harmonic CPG position delta for a single leg joint.
    
    Args:
        cmd_vx: (batch,) commanded forward velocity
        time_s: (batch,) elapsed episode time in seconds
        leg: 'FL', 'FR', 'RL', or 'RR'
        joint_type: 'thigh' or 'calf'
    """
    phase_offset = _DIAGONAL_PHASES.get(leg, 0.0)
    gate = torch.clamp((cmd_vx - v_on) / max(v_off - v_on, 1e-6), 0.0, 1.0)
    freq = torch.clamp(f0 + kf * (cmd_vx - v0), f_min, f_max)
    phase = (phase_offset + 2.0 * math.pi * freq * time_s) % (2.0 * math.pi)

    v_excess = torch.clamp(cmd_vx - v_on, min=0.0)

    if joint_type == "thigh":
        amp = torch.clamp(amp_thigh + amp_thigh_k * v_excess, 0.0, amp_thigh_max)
        return gate * amp * torch.sin(phase)
    elif joint_type == "calf":
        amp = torch.clamp(amp_calf + amp_calf_k * v_excess, 0.0, amp_calf_max)
        return gate * amp * torch.sin(phase + calf_lag)
    return torch.zeros_like(cmd_vx)


def compute_all_cpg_offsets(
    cmd_vx: torch.Tensor,
    time_s: torch.Tensor,
    device: torch.device | None = None,
) -> torch.Tensor:
    """Compute the 16-d joint offset vector for the entire DHAV-Hy robot.
    
    Order: FL (hip, thigh, calf, wheel), FR, RL, RR.
    Returns:
        (batch, 16) tensor of joint action offsets (zeros on hip and wheel).
    """
    if device is None:
        device = cmd_vx.device
    b = cmd_vx.shape[0]
    out = torch.zeros((b, 16), dtype=cmd_vx.dtype, device=device)

    legs = [("FL", 0), ("FR", 4), ("RL", 8), ("RR", 12)]
    for leg, base_idx in legs:
        # base_idx + 0: hip (no CPG oscillation)
        # base_idx + 1: thigh
        out[:, base_idx + 1] = compute_cpg_delta(cmd_vx, time_s, leg=leg, joint_type="thigh")
        # base_idx + 2: calf
        out[:, base_idx + 2] = compute_cpg_delta(cmd_vx, time_s, leg=leg, joint_type="calf")
        # base_idx + 3: wheel (velocity controlled)
    return out


class CPGPositionAction(JointPositionAction):
    """Joint position action that adds the diagonal skating CPG reference."""

    cfg: "CPGPositionActionCfg"

    def process_actions(self, actions: torch.Tensor) -> None:
        super().process_actions(actions)
        cmd = self._env.command_manager.get_command(self.cfg.command_name)[:, 0]
        v_on = float(self.cfg.v_on)
        v_off = float(self.cfg.v_off)
        gate = torch.clamp((cmd - v_on) / max(v_off - v_on, 1e-6), 0.0, 1.0)
        f = torch.clamp(
            float(self.cfg.f0) + float(self.cfg.kf) * (cmd - float(self.cfg.v0)),
            float(self.cfg.f_min),
            float(self.cfg.f_max),
        )
        t = self._env.episode_length_buf.to(cmd.dtype) * float(self._env.step_dt)
        phase = (float(self.cfg.phase_offset) + 2.0 * math.pi * f * t) % (2.0 * math.pi)
        vt = torch.clamp(cmd - 3.0, min=0.0)
        a_t = torch.clamp(
            float(self.cfg.amp_thigh) + float(self.cfg.amp_thigh_k) * vt,
            0.0,
            float(self.cfg.amp_thigh_max),
        )
        a_c = torch.clamp(
            float(self.cfg.amp_calf) + float(self.cfg.amp_calf_k) * vt,
            0.0,
            float(self.cfg.amp_calf_max),
        )
        for i, name in enumerate(self._target_names):
            if "thigh" in name:
                self._processed_actions[:, i] += gate * a_t * torch.sin(phase)
            elif "calf" in name:
                self._processed_actions[:, i] += gate * a_c * torch.sin(
                    phase + float(self.cfg.calf_lag)
                )


@dataclass(kw_only=True)
class CPGPositionActionCfg(JointPositionActionCfg):
    """Configuration for CPG-assisted diagonal position actions."""

    command_name: str = "twist"
    leg: str = "FL"
    phase_offset: float = 0.0
    f0: float = 1.5
    kf: float = 0.4
    f_min: float = 1.5
    f_max: float = 4.0
    v0: float = 3.0
    v_on: float = 3.0
    v_off: float = 3.6
    amp_thigh: float = 0.15
    amp_thigh_k: float = 0.10
    amp_thigh_max: float = 0.50
    amp_calf: float = 0.10
    amp_calf_k: float = 0.08
    amp_calf_max: float = 0.35
    calf_lag: float = 0.20
    cpg_prior: bool = True

    def build(self, env) -> CPGPositionAction:
        return CPGPositionAction(self, env)
