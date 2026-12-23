"""Mirror-alternating sprint: run the sprint network and its left/right mirror image in turns (lead change), so the rotary
gallop's sideways crab alternates direction instead of accumulating.

    python merged/mirror_alt.py SPRINT_SHIMMED.pt OUT.pt --period 3.0        (0 = always mirrored, for testing)

Mirror of a policy: a_m(obs) = M_a( pi( M_o(obs) ) ) with the robot's left/right symmetry (mk9/model.py PERM / SIGN):
legs FL<->FR, RL<->RR, hip abduction sign flips; command vy / wz, gyro x / z, gravity y and pose roll flip.
Buffers: `period` (s, editable), `active` (1 = alternate, 0 = plain pi). Stateless apart from a step counter.
"""
from __future__ import annotations
import argparse
import torch
import torch.nn as nn

PERM = [4, 5, 6, 7, 0, 1, 2, 3, 12, 13, 14, 15, 8, 9, 10, 11]
SIGN = [-1., 1., 1., 1., -1., 1., 1., 1., -1., 1., 1., 1., -1., 1., 1., 1.]


class MirrorAlt(nn.Module):
    def __init__(self, inner: torch.jit.ScriptModule, period_s: float):
        super().__init__()
        self.inner = inner
        self.register_buffer("perm", torch.tensor(PERM, dtype=torch.long))
        self.register_buffer("sign", torch.tensor(SIGN))
        self.register_buffer("cmd_sign", torch.tensor([1., -1., -1.]))
        self.register_buffer("gyro_sign", torch.tensor([-1., 1., -1.]))
        self.register_buffer("grav_sign", torch.tensor([1., -1., 1.]))
        self.register_buffer("pose_sign", torch.tensor([1., 1., -1.]))
        self.register_buffer("period", torch.tensor(float(period_s)))
        self.register_buffer("active", torch.tensor(1.0))
        self.k = torch.zeros(1)
        self.mirrored = torch.zeros(1)
        self.ext = torch.zeros(1)          # period < 0: lead chosen by the caller (1 = mirrored)

    def mirror_obs(self, obs: torch.Tensor) -> torch.Tensor:
        b = obs.shape[0]
        c = (obs[:, 0:30].reshape(b, 10, 3) * self.cmd_sign).reshape(b, 30)
        g = (obs[:, 30:60].reshape(b, 10, 3) * self.gyro_sign).reshape(b, 30)
        gr = (obs[:, 60:90].reshape(b, 10, 3) * self.grav_sign).reshape(b, 30)
        q = (obs[:, 90:250].reshape(b, 10, 16)[:, :, self.perm] * self.sign).reshape(b, 160)
        dq = (obs[:, 250:410].reshape(b, 10, 16)[:, :, self.perm] * self.sign).reshape(b, 160)
        la = (obs[:, 410:570].reshape(b, 10, 16)[:, :, self.perm] * self.sign).reshape(b, 160)
        po = (obs[:, 570:600].reshape(b, 10, 3) * self.pose_sign).reshape(b, 30)
        return torch.cat([c, g, gr, q, dq, la, po], dim=1)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        b = obs.shape[0]
        if self.k.shape[0] != b:
            self.k = torch.zeros(b, device=obs.device)
            self.mirrored = torch.zeros(b, device=obs.device)
        fresh = obs[:, 410 + 144:570].abs().sum(dim=1) == 0.0
        self.k = torch.where(fresh, torch.zeros_like(self.k), self.k + 1.0)
        per = torch.clamp(self.period / 0.02, min=1.0)
        if self.ext.shape[0] != b:
            self.ext = torch.zeros(b, device=obs.device)
        m = torch.where(self.period == 0.0, torch.ones_like(self.k), torch.remainder(torch.floor(self.k / per), 2.0))
        m = torch.where(self.period < 0.0, self.ext, m)
        m = m * (self.active > 0.5).float()
        self.mirrored = m
        a = self.inner(obs)
        am = self.inner(self.mirror_obs(obs))[:, self.perm] * self.sign
        w = m.unsqueeze(1)
        return (1.0 - w) * a + w * am


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("src"); ap.add_argument("dst"); ap.add_argument("--period", type=float, default=3.0)
    a = ap.parse_args()
    torch.jit.script(MirrorAlt(torch.jit.load(a.src, map_location="cpu"), a.period).eval()).save(a.dst)
    print("wrote", a.dst)
