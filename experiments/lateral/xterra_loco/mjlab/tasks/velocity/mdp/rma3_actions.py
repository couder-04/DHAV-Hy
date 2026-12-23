"""RMA3 wheel action with an explicit rolling-to-braked-foot mode blend."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from mjlab.envs.mdp.actions import JointVelocityAction, JointVelocityActionCfg


class RMA3WheelVelocityAction(JointVelocityAction):
    """Velocity target that fades to the saturated rolling speed above the ceiling.

    Below ``brake_start`` the policy's wheel target is untouched. Above it the
    wheel target is blended toward ``brake_target`` (the realistic rolling
    ceiling), so the wheel keeps rolling at its maximum useful speed and the
    legs must supply the additional stride velocity. The blend is
    smooth and per-env, and the raw action (last-action observation) is not
    modified.
    """

    cfg: "RMA3WheelVelocityActionCfg"

    def process_actions(self, actions: torch.Tensor) -> None:
        super().process_actions(actions)
        cmd = self._env.command_manager.get_command(self.cfg.command_name)
        gate = torch.clamp(
            (cmd[:, 0] - self.cfg.brake_start) / max(self.cfg.brake_width, 1e-6),
            0.0,
            1.0,
        ).unsqueeze(-1)
        brake = torch.full_like(self._processed_actions, float(self.cfg.brake_target))
        self._processed_actions = (1.0 - gate) * self._processed_actions + gate * brake


@dataclass(kw_only=True)
class RMA3WheelVelocityActionCfg(JointVelocityActionCfg):
    command_name: str = "twist"
    brake_start: float = 3.10
    brake_width: float = 0.30
    brake_target: float = 36.0
    mode_blend: bool = True

    def build(self, env) -> RMA3WheelVelocityAction:
        return RMA3WheelVelocityAction(self, env)
