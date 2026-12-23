"""RMA4 diagonal phase clock and CPG leg prior.

The CPG is added to the position target after the policy's residual action.
The policy therefore learns a correction around a diagonal trot instead of
having to discover the gait from scratch.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch

from mjlab.envs.mdp.actions import JointPositionAction, JointPositionActionCfg


class CPGPositionAction(JointPositionAction):
    cfg: "CPGPositionActionCfg"

    def process_actions(self, actions: torch.Tensor) -> None:
        super().process_actions(actions)
        cmd = self._env.command_manager.get_command(self.cfg.command_name)[:, 0]
        v_on = float(self.cfg.v_on)
        v_off = float(self.cfg.v_off)
        gate = torch.clamp((cmd - v_on) / max(v_off - v_on, 1e-6), 0.0, 1.0)
        f = torch.clamp(
            float(self.cfg.f0) + float(self.cfg.kf) * (cmd - float(self.cfg.v0)),
            float(self.cfg.f_min), float(self.cfg.f_max),
        )
        t = self._env.episode_length_buf.to(cmd.dtype) * float(self._env.step_dt)
        phase = (float(self.cfg.phase_offset) + 2.0 * math.pi * f * t) % (2.0 * math.pi)
        vt = torch.clamp(cmd - 3.0, min=0.0)
        a_t = torch.clamp(
            float(self.cfg.amp_thigh) + float(self.cfg.amp_thigh_k) * vt,
            0.0, float(self.cfg.amp_thigh_max),
        )
        a_c = torch.clamp(
            float(self.cfg.amp_calf) + float(self.cfg.amp_calf_k) * vt,
            0.0, float(self.cfg.amp_calf_max),
        )
        for i, name in enumerate(self._target_names):
            if "thigh" in name:
                self._processed_actions[:, i] += gate * a_t * torch.sin(phase)
            elif "calf" in name:
                self._processed_actions[:, i] += gate * a_c * torch.sin(
                    phase + float(self.cfg.calf_lag)
                )
        # RMA10: actuator-side low-pass filter (benchmark factor action_filter), alpha drawn per episode by an event
        alpha = getattr(self._env, "_r10_lpf", None)
        if alpha is not None:
            prev = getattr(self, "_lpf_prev", None)
            if prev is None or prev.shape != self._processed_actions.shape:
                prev = self._processed_actions.clone()
            fresh = (self._env.episode_length_buf <= 1)[:, None]
            prev = torch.where(fresh, self._processed_actions, prev)
            a = alpha[:, None]
            self._processed_actions = a * prev + (1.0 - a) * self._processed_actions
            self._lpf_prev = self._processed_actions.clone()


@dataclass(kw_only=True)
class CPGPositionActionCfg(JointPositionActionCfg):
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
