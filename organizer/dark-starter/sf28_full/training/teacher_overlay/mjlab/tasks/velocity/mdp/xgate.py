"""Round 5 terms for the suite v1.2.2 gate and score (dash lane, MRS tracking).

Lane budget. The dash lane is +-2.5 m over 100 m, so the mean track angle (heading plus
sideslip) must stay under atan(2.5/100) = 1.43 deg; at 5 m/s that is a mean body-frame
lateral speed under 0.125 m/s. r8 holds its heading but crabs at -0.17 to -0.39 m/s and
ends 4.1 m off at 100 m. Heading hold alone cannot see sideslip, so the reward charges it
directly (privileged state, training only), plus the cross-track error it integrates to.

MRS. A step passes when |v - c| / c <= 0.10 at every command from 0.25 m/s up. A Gaussian
kernel with std = 0.4 c is nearly flat inside 10 %, so it gives almost no pull at the
criterion; rel_track_x charges the relative error past a 5 % deadband, quadratically.
"""
from __future__ import annotations

import torch


class LaneKeep:
    """(e / e0)^2 + (vy_b / s0)^2 while the command is straight and forward.

    e is the cross-track error from the line the robot was on when the straight command
    began: reference point and heading reset at episode start and whenever the command
    turns or strafes. vy_b is the body-frame lateral velocity (sideslip).
    """

    def __init__(self, cfg, env):
        n, dev = env.num_envs, env.device
        self.p0 = torch.zeros(n, 2, device=dev)
        self.h0 = torch.zeros(n, device=dev)
        self.init = torch.zeros(n, dtype=torch.bool, device=dev)

    def reset(self, env_ids=None):
        if env_ids is None:
            self.init[:] = False
        else:
            self.init[env_ids] = False

    def __call__(self, env, command_name: str = "twist", e0: float = 1.0, s0: float = 0.10,
                 v_on: float = 1.0, h0: float = 0.0):
        data = env.scene["robot"].data
        cmd = env.command_manager.get_command(command_name)
        straight = (cmd[:, 0] > v_on) & (cmd[:, 1].abs() < 0.05) & (cmd[:, 2].abs() < 0.05)
        p = data.root_link_pos_w[:, :2]
        fresh = ~self.init | ~straight
        self.p0 = torch.where(fresh[:, None], p, self.p0)
        self.h0 = torch.where(fresh, data.heading_w, self.h0)
        self.init |= True
        d = p - self.p0
        e = -torch.sin(self.h0) * d[:, 0] + torch.cos(self.h0) * d[:, 1]
        vy = data.root_link_lin_vel_b[:, 1]
        cost = (e / e0).square().clamp(max=9.0) + (vy / s0).square().clamp(max=9.0)
        if h0 > 0.0:                    # D3: heading error from the start of the straight run (rad)
            dh = torch.remainder(data.heading_w - self.h0 + torch.pi, 2 * torch.pi) - torch.pi
            cost = cost + (dh / h0).square().clamp(max=9.0)
        return straight.float() * cost


def rel_track_x(env, command_name: str = "twist", deadband: float = 0.05, c_min: float = 0.25):
    """max(0, |v - c| / max(|c|, c_min) - deadband)^2 for any nonzero forward command.

    Matches the MRS criterion (10 % relative error) with half of it as a free band, so the
    term is silent where the suite already passes and its slope grows with the miss.
    """
    c = env.command_manager.get_command(command_name)[:, 0]
    v = env.scene["robot"].data.root_link_lin_vel_b[:, 0]
    rel = (v - c).abs() / c.abs().clamp(min=c_min)
    return (c.abs() > 0.1).float() * (rel - deadband).clamp(min=0.0, max=2.0).square()
