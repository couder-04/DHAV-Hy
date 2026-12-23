"""Speed-scheduled bound CPG shared by training (env side + actor side) and deploy (TorchScript wrapper).

Phase phi in [0,1) advances at f(v_s) Hz, v_s = command speed slew-limited (+ACC_UP / -ACC_DN m/s^2).
Amplitude A(v_s) ramps 0 -> 1 between V_ON and V_FULL (pure wheel rolling below V_ON).
Features s = A sin(2 pi phi), c = A cos(2 pi phi) are written into the 4 wheel joint-position slots of the
observation (always zero otherwise): slots 3, 7 <- s and 11, 15 <- c (left/right symmetric).
Gait: left/right in phase (a bound, no alternating roll torque), rear legs half a cycle behind the front.
"""
from __future__ import annotations

import math

import torch
from torch import nn

DT = 0.02
ACC_UP = 4.5
ACC_DN = 6.0
V_ON = 3.0
V_FULL = 4.5
F_LO, F_HI, F_V0, F_V1 = 3.4, 4.4, 3.5, 8.5
OBS_DIM = 360
QREL0 = 54          # start of the joint_pos block (6 frames x 16, oldest first)
SLOTS_S = (3, 7)
SLOTS_C = (11, 15)
NEWEST = 5
FL_THIGH, FL_CALF = (1, 5, 9, 13), (2, 6, 10, 14)
FRONT_SIGN = (1.0, 1.0, -1.0, -1.0)   # rear legs half a cycle later: sin(x + pi) = -sin(x)
REAR_LAG = 0.5                         # used by the gait prior (env side only)


def freq(vs: torch.Tensor) -> torch.Tensor:
    return F_LO + (F_HI - F_LO) * torch.clamp((vs - F_V0) / (F_V1 - F_V0), 0.0, 1.0)


def amp(vs: torch.Tensor) -> torch.Tensor:
    return torch.clamp((vs - V_ON) / (V_FULL - V_ON), 0.0, 1.0)


def duty(vs: torch.Tensor) -> torch.Tensor:
    return torch.clamp(0.45 - 0.05 * (vs - 3.5), 0.18, 0.45)


class CPGResidual(nn.Module):
    """mlp(x) + gain * W @ [s, c] (W learnable, initialised to a bound pattern)."""

    def __init__(self, mlp: nn.Module, a_th: float = 0.8, a_ca: float = 0.6):
        super().__init__()
        self.mlp = mlp
        W = torch.zeros(16, 2)
        for i in range(4):
            W[FL_THIGH[i], 0] = a_th * FRONT_SIGN[i]
            W[FL_CALF[i], 1] = a_ca * FRONT_SIGN[i]
        self.ff = nn.Parameter(W, requires_grad=False)   # fixed symmetric bound pattern (learning it broke L/R symmetry)
        self.register_buffer("gain", torch.ones(1))
        self.i_s: int = QREL0 + 16 * NEWEST + SLOTS_S[0]
        self.i_c: int = QREL0 + 16 * NEWEST + SLOTS_C[0]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        sc = torch.stack((x[:, self.i_s], x[:, self.i_c]), dim=1)
        return self.mlp(x) + self.gain * (sc @ self.ff.t())


class DeployCPG(nn.Module):
    """TorchScript deploy wrapper: keeps the clock, writes the features into all 6 history frames."""

    def __init__(self, core: CPGResidual):
        super().__init__()
        self.core = core
        self.core.gain.fill_(1.0)
        self.register_buffer("phi", torch.zeros(1))
        self.register_buffer("vs", torch.zeros(1))
        self.register_buffer("hist", torch.zeros(6, 2))
        self.register_buffer("started", torch.zeros(1))
        self.obs_dim: int = OBS_DIM
        self.qrel0: int = QREL0
        self.dt: float = DT
        self.acc_up: float = ACC_UP
        self.acc_dn: float = ACC_DN
        self.v_on: float = V_ON
        self.v_full: float = V_FULL
        self.f_lo: float = F_LO
        self.f_hi: float = F_HI
        self.f_v0: float = F_V0
        self.f_v1: float = F_V1

    @torch.jit.export
    def reset(self):
        self.phi.zero_()
        self.vs.zero_()
        self.hist.zero_()
        self.started.zero_()

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        squeeze = obs.dim() == 1
        x = obs.reshape(1, self.obs_dim).clone()
        cmd = torch.clamp(x[0, 15:16], min=0.0)   # newest vx command (cmd block 0:18, oldest first)
        if self.started[0] > 0.5:
            dv = torch.clamp(cmd - self.vs, -self.acc_dn * self.dt, self.acc_up * self.dt)
            self.vs.copy_(self.vs + dv)
            f = self.f_lo + (self.f_hi - self.f_lo) * torch.clamp((self.vs - self.f_v0) / (self.f_v1 - self.f_v0), 0.0, 1.0)
            self.phi.copy_(torch.remainder(self.phi + f * self.dt, 1.0))
        else:
            self.started.fill_(1.0)
        a = torch.clamp((self.vs - self.v_on) / (self.v_full - self.v_on), 0.0, 1.0)
        s = a * torch.sin(6.283185307179586 * self.phi)
        c = a * torch.cos(6.283185307179586 * self.phi)
        self.hist.copy_(torch.cat((self.hist[1:], torch.stack((s, c), dim=1)), dim=0))
        for k in range(6):
            b = self.qrel0 + 16 * k
            x[0, b + 3] = self.hist[k, 0]
            x[0, b + 7] = self.hist[k, 0]
            x[0, b + 11] = self.hist[k, 1]
            x[0, b + 15] = self.hist[k, 1]
        y = self.core(x)
        if squeeze:
            return y.reshape(16)
        return y


# ----------------------------------------------------------------------------- env side
def env_state(env):
    """Advance the per-env clock once per env step; return (phi, vs, A)."""
    B, dev = env.num_envs, env.device
    st = getattr(env, "_cpg9", None)
    if st is None:
        st = {"phi": torch.rand(B, device=dev), "vs": torch.zeros(B, device=dev), "last": -1}
        env._cpg9 = st
    cnt = int(getattr(env, "common_step_counter", 0))
    if cnt != st["last"] and hasattr(env, "command_manager") and hasattr(env, "episode_length_buf"):
        st["last"] = cnt
        cmd = torch.clamp(env.command_manager.get_command("twist")[:, 0], min=0.0)
        fresh = env.episode_length_buf <= 1
        if fresh.any():
            v_meas = torch.clamp(env.scene["robot"].data.root_link_lin_vel_b[:, 0], min=0.0)
            st["vs"] = torch.where(fresh, v_meas, st["vs"])
            st["phi"] = torch.where(fresh, torch.rand(B, device=dev), st["phi"])
        dv = torch.clamp(cmd - st["vs"], -ACC_DN * DT, ACC_UP * DT)
        st["vs"] = st["vs"] + dv
        st["phi"] = torch.remainder(st["phi"] + freq(st["vs"]) * DT, 1.0)
    return st["phi"], st["vs"], amp(st["vs"])


def make_joint_pos_obs(orig_fn):
    def cpg_joint_pos(env, asset_cfg, wheel_joint_names=(".*_wheel_joint",), biased=False):
        out = orig_fn(env, asset_cfg=asset_cfg, wheel_joint_names=wheel_joint_names, biased=biased).clone()
        phi, _, a = env_state(env)
        s = a * torch.sin(2.0 * math.pi * phi)
        c = a * torch.cos(2.0 * math.pi * phi)
        for j in SLOTS_S:
            out[:, j] = s
        for j in SLOTS_C:
            out[:, j] = c
        return out
    return cpg_joint_pos


def gait_prior(env, sensor_name: str = "wheels_ground_contact") -> torch.Tensor:
    """Contact timing of a bound locked to the clock: front stance while frac(phi) < D, rear half a cycle later."""
    phi, vs, a = env_state(env)
    d = duty(vs)
    ref_f = (phi < d).float()
    ref_r = (torch.remainder(phi - REAR_LAG, 1.0) < d).float()
    ref = torch.stack((ref_f, ref_f, ref_r, ref_r), dim=1)
    c = (env.scene[sensor_name].data.found > 0).float()
    cmd = env.command_manager.get_command("twist")
    g = (cmd[:, 1].abs() < 0.12).float() * (cmd[:, 2].abs() < 0.25).float()
    return a * g * (1.0 - torch.abs(c - ref).mean(dim=1))
