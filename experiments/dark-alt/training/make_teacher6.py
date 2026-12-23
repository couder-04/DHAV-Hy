"""Teacher v6: four networks, chosen by the command and by what the robot was just doing, cross-faded.

    straight sprint command (vx >= 4.5, |vy|, |wz| < 0.25)          -> sprint   (low-drift ES-tuned conv+GRU)
    within HOLD seconds after a sprint command ended                  -> agile    (fast_aux: brakes from 6 m/s safely)
    vx >= 4.5 with a turn (|wz| >= 0.25)                              -> agile    (turns at speed without falling)
    sideways or turning command (|vy| or |wz| >= 0.25)                -> side (variant C: a network that strafes and
                                                                         turns, sideways command capped at 0.5),
                                                                         agile (variant B) or low (variant A)
    everything else                                                   -> low      (policy 1700, forward capped at 3.5)

All three networks run every step so their memories stay continuous. The action is a blend whose weights move
toward the chosen network by at most 1/FADE_STEPS per step, so no hand-over is a jump.
usage: python make_teacher6.py <sprint.pt> <agile.pt> <low.pt> <side.pt> <out.pt> <A|B|C> [hold_s] [fade_s] [fresh 0|1|2]
"""
import sys

import torch
import torch.nn as nn


class Teacher6(nn.Module):
    def __init__(self, sprint, agile, low, side, mode: int, hold_steps: int, fade_steps: int, fresh: int = 1, snap: int = 0):
        super().__init__()
        self.sprint, self.agile, self.low, self.side = sprint, agile, low, side
        self.mode = mode   # sideways/turning commands go to: 0 low, 1 agile, 2 side
        # fresh: 1 = clear the side network's memory while it is not in use, 2 = also the agile network's.
        # Fed another network's gait, their memories drift; trained to start clean, they take over best from zero.
        self.fresh = fresh
        self.hold_steps = hold_steps
        self.rate = 1.0 / float(max(1, fade_steps))
        self.register_buffer("lat_state", torch.zeros(24))
        self.register_buffer("vx_idx", torch.arange(0, 30, 3))
        self.register_buffer("vy_idx", torch.arange(1, 30, 3))
        self.register_buffer("w", torch.tensor([[0.0, 0.0, 1.0, 0.0]]))   # weights: sprint, agile, low, side
        self.register_buffer("hot", torch.zeros(1, 1))
        self.snap = snap   # 1: the first step takes the chosen network at full weight (no fade in from 1700)
        self.register_buffer("started", torch.zeros(1))

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        n = obs.shape[0]
        if self.w.shape[0] != n:
            self.w = torch.tensor([[0.0, 0.0, 1.0, 0.0]], device=obs.device).repeat(n, 1)
            self.hot = torch.zeros(n, 1, device=obs.device)
        cmd = obs[:, 27:30]
        vx, vy, wz = cmd[:, 0:1], cmd[:, 1:2].abs(), cmd[:, 2:3].abs()
        a_s = self.sprint(obs)
        a_a = self.agile(obs)
        low_obs = obs.clone()
        low_obs[:, self.vx_idx] = low_obs[:, self.vx_idx].clamp(max=3.5)
        a_l = self.low(low_obs)
        side_obs = obs.clone()
        side_obs[:, self.vy_idx] = side_obs[:, self.vy_idx].clamp(-0.5, 0.5)
        a_d = self.side(side_obs)
        # A network that is not driving can blow up on another gait's observations; 0 x NaN would still poison the
        # blend (and the evaluator turns a non-finite action into zeros). Use a non-finite output as 0, restart it.
        if not bool(torch.isfinite(a_s).all()):
            a_s = torch.zeros_like(a_s); self.sprint.hx.zero_()
        if not bool(torch.isfinite(a_a).all()):
            a_a = torch.zeros_like(a_a); self.agile.hx.zero_()
        if not bool(torch.isfinite(a_d).all()):
            a_d = torch.zeros_like(a_d); self.side.hx.zero_()
        a_l = torch.nan_to_num(a_l, nan=0.0, posinf=0.0, neginf=0.0)
        straight = (vy < 0.25) & (wz < 0.25)
        sprint = (vx >= 4.5) & straight
        self.hot = torch.where(sprint, torch.full_like(self.hot, float(self.hot_steps())), (self.hot - 1.0).clamp(min=0.0))
        side = (vy >= 0.25) | (wz >= 0.25)
        use_agile = (~sprint) & ((self.hot > 0.0) | ((vx >= 4.5) & (wz >= 0.25)) | (side & (self.mode == 1)))
        use_side = (~sprint) & (~use_agile) & side & (self.mode == 2)
        tgt = torch.zeros_like(self.w)
        tgt[:, 0:1] = sprint.float()
        tgt[:, 1:2] = use_agile.float()
        tgt[:, 3:4] = use_side.float()
        tgt[:, 2:3] = ((~sprint) & (~use_agile) & (~use_side)).float()
        if self.snap == 1 and float(self.started[0]) == 0.0:
            self.w = tgt.clone()
        else:
            self.w = self.w + (tgt - self.w).clamp(-self.rate, self.rate)
        self.started.fill_(1.0)
        if self.fresh >= 1 and float(self.w[0, 3]) == 0.0:
            self.side.hx.zero_()
        if self.fresh >= 2 and float(self.w[0, 1]) == 0.0:
            self.agile.hx.zero_()
        w = self.w / self.w.sum(-1, keepdim=True).clamp(min=1e-6)
        return w[:, 0:1] * a_s + w[:, 1:2] * a_a + w[:, 2:3] * a_l + w[:, 3:4] * a_d

    def hot_steps(self) -> int:
        return self.hold_steps

    @torch.jit.export
    def get_latent_state(self) -> torch.Tensor:
        return self.lat_state


def main():
    sp, ag, lo, sd, out, variant = sys.argv[1:7]
    hold_s = float(sys.argv[7]) if len(sys.argv) > 7 else 3.0
    fade_s = float(sys.argv[8]) if len(sys.argv) > 8 else 0.3
    fresh = int(sys.argv[9]) if len(sys.argv) > 9 else 1
    snap = int(sys.argv[10]) if len(sys.argv) > 10 else 0
    t = Teacher6(*(torch.jit.load(p, map_location="cpu").eval() for p in (sp, ag, lo, sd)), {"A": 0, "B": 1, "C": 2}[variant],
                 int(round(hold_s / 0.02)), int(round(fade_s / 0.02)), fresh, snap)
    s = torch.jit.script(t.eval())
    s.save(out)
    x = torch.zeros(1, 600)
    plan = [(0, 0, 0)] * 10 + [(7, 0, 0)] * 100 + [(0, 0, 0)] * 200 + [(0, 0.5, 0)] * 30 + [(6, 0, 0.5)] * 30
    for k, c in enumerate(plan):
        x[0, 27:30] = torch.tensor(c, dtype=torch.float)
        s(x)
        if k in (9, 30, 109, 115, 200, 259, 309, 339, 369):
            print(k, c, [round(float(v), 2) for v in s.w[0]], int(float(s.hot)))


if __name__ == "__main__":
    main()
