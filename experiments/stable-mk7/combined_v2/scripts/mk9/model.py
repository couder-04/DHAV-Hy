"""MK9 networks (MK8_Stable + hardware descriptor input, wider estimator env head, deploy-time governor).

  estimator : 10-frame history -> v_hat (3), z (16) (+ supervised aux heads: slip, contact, env, terrain)      [same as safe_ffb_r0]
  actor     : MLP 85 -> 512 -> 256 -> 128 -> 16 on (newest frame, v_hat, z, hardware descriptor 6)            [MK8: 79]
  critic    : MLP 110 -> 512 -> 256 -> 128 -> 1 on (clean newest frame, 50 privileged values)                [new]

Mirror symmetry is part of the policy, in training AND in the export:
      mean(x) = 0.5 * ( pi(x) + M_a pi(M_o x) )
so the deployed network is exactly the trained one (no train/deploy mismatch) and it cannot have a left/right bias
(organisers: "yawing during a pure VX command" is poor tracking). A symmetric policy can still strafe and turn: those
commands change sign under the mirror.

The wheel drive/brake limiter of env._limit_action is applied after the mean in DeployPolicy, exactly as in the env.
"""

from __future__ import annotations

import copy
from typing import Tuple
import math
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Normal

import constants as C
import stepgait as SG

PERM = [4, 5, 6, 7, 0, 1, 2, 3, 12, 13, 14, 15, 8, 9, 10, 11]          # FL <-> FR, RL <-> RR
SIGN = [-1., 1., 1., 1., -1., 1., 1., 1., -1., 1., 1., 1., -1., 1., 1., 1.]  # hip abduction flips sign
CMD_SIGN = [1., -1., -1.]
GYRO_SIGN = [-1., 1., -1.]
GRAV_SIGN = [1., -1., 1.]
POSE_SIGN = [1., 1., -1.]
YAW_FF_SIGN = [0., 0., 0., -1., 0., 0., 0., 1., 0., 0., 0., -1., 0., 0., 0., 1.]   # +wz (turn left): right wheels forward, left back


def mlp(in_dim: int, hidden: tuple[int, ...], out_dim: int) -> nn.Sequential:
    layers: list[nn.Module] = []
    d = in_dim
    for h in hidden:
        layers += [nn.Linear(d, h), nn.ELU()]
        d = h
    layers.append(nn.Linear(d, out_dim))
    return nn.Sequential(*layers)


def mirror_frames(f: torch.Tensor) -> torch.Tensor:
    """(..., 60) frames -> left/right mirrored frames."""
    dev, dt = f.device, f.dtype
    perm = torch.tensor(PERM, device=dev)
    s16 = torch.tensor(SIGN, device=dev, dtype=dt)
    return torch.cat([f[..., 0:3] * torch.tensor(CMD_SIGN, device=dev, dtype=dt),
                      f[..., 3:6] * torch.tensor(GYRO_SIGN, device=dev, dtype=dt),
                      f[..., 6:9] * torch.tensor(GRAV_SIGN, device=dev, dtype=dt),
                      f[..., 9:25][..., perm] * s16, f[..., 25:41][..., perm] * s16, f[..., 41:57][..., perm] * s16,
                      f[..., 57:60] * torch.tensor(POSE_SIGN, device=dev, dtype=dt)], dim=-1)


def mirror_obs(obs: torch.Tensor) -> torch.Tensor:
    b = obs.shape[0]
    return mirror_frames(obs.reshape(b, C.HISTORY_LEN, C.ONE_STEP_OBS)).reshape(b, -1)


def mirror_actions(a: torch.Tensor) -> torch.Tensor:
    return a[..., PERM] * torch.tensor(SIGN, device=a.device, dtype=a.dtype)


class Estimator(nn.Module):
    """History (B, 600 frame-major) -> v_hat (B, 3), z (B, 16)."""

    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv1d(C.ONE_STEP_OBS, 64, kernel_size=3, padding=1), nn.ELU(),
            nn.Conv1d(64, 32, kernel_size=3, padding=1), nn.ELU(),
            nn.Flatten(),
            nn.Linear(32 * C.HISTORY_LEN, 128), nn.ELU(),
        )
        self.vel_head = mlp(128, (64,), 3)
        self.z_head = nn.Linear(128, C.LATENT_Z_DIM)
        self.slip_head = mlp(C.LATENT_Z_DIM, (32,), 4)
        self.contact_head = mlp(C.LATENT_Z_DIM, (32,), 4)
        self.env_head = mlp(C.LATENT_Z_DIM, (32,), C.ENV_AUX_DIM)
        self.terrain_head = mlp(C.LATENT_Z_DIM, (32,), 4)

    def forward(self, obs_hist: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x = obs_hist.reshape(-1, C.HISTORY_LEN, C.ONE_STEP_OBS).transpose(1, 2)
        h = self.encoder(x)
        return self.vel_head(h), F.normalize(self.z_head(h), dim=-1)

    def aux_predictions(self, obs_hist: torch.Tensor) -> dict[str, torch.Tensor]:
        """The aux heads read a DETACHED latent: they learn to decode z but cannot move the encoder. safe_ffb_r0 has no aux heads,
        so they start random; trained through the encoder they shifted v_hat and z (and with them the frozen actor's output:
        measured KL 1.2 in one critic-warm-up update). The encoder adapts through the velocity loss only."""
        v_hat, z = self.forward(obs_hist)
        zd = z.detach()
        return {"vel": v_hat, "slip": self.slip_head(zd), "contact_logits": self.contact_head(zd),
                "env": self.env_head(zd), "terrain": self.terrain_head(zd)}


class ActorCritic(nn.Module):
    def __init__(self):
        super().__init__()
        self.estimator = Estimator()
        self.actor = mlp(C.ACTOR_IN_DIM, C.ACTOR_HIDDEN, 16)
        self.critic = mlp(C.CRITIC_OBS_DIM, C.CRITIC_HIDDEN, 1)
        self.log_std = nn.Parameter(torch.full((16,), float(math.log(C.INIT_NOISE_STD))))
        self.est_grad = False                                     # distillation sets True: imitation shapes the latent (gait phase)

    def ac_parameters(self):
        return list(self.actor.parameters()) + list(self.critic.parameters()) + [self.log_std]

    def est_parameters(self):
        return list(self.estimator.parameters())

    def std(self) -> torch.Tensor:
        hi = torch.full_like(self.log_std, C.LOG_STD_MAX)
        hi[C.WHEEL_IDX] = C.LOG_STD_MAX_WHEELS
        return torch.exp(torch.maximum(torch.minimum(self.log_std, hi), torch.full_like(self.log_std, C.LOG_STD_MIN)))

    def raw_action(self, obs_hist: torch.Tensor, hw: torch.Tensor) -> torch.Tensor:
        """pi(x, hw): the plain network on frame-major history (B, 600) and the hardware descriptor (B, 6; zeros = unknown).
        The estimator is trained by its own loss only."""
        v_hat, z = self.estimator(obs_hist)
        current = obs_hist.reshape(-1, C.HISTORY_LEN, C.ONE_STEP_OBS)[:, -1, :]
        if not self.est_grad:                                    # RL: the estimator learns from its own losses only
            v_hat, z = v_hat.detach(), z.detach()
        return self.actor(torch.cat([current, v_hat, z, hw], dim=-1))

    def yaw_ff(self, obs_hist: torch.Tensor) -> torch.Tensor:
        """Fixed skid-steer wheel law (constants.YAW_FF_*): kinematic + yaw-rate feedback, faded in with the forward command."""
        f = obs_hist.reshape(-1, C.HISTORY_LEN, C.ONE_STEP_OBS)
        wz_cmd = f[:, -1, 2:3]
        wz_meas = f[:, -3:, 5].mean(dim=1, keepdim=True) / C.ANG_VEL_SCALE
        on = torch.clamp(wz_cmd.abs() / C.YAW_FF_WZ_ON, 0.0, 1.0)
        d = C.YAW_FF_KIN * wz_cmd + C.YAW_FF_FB * on * torch.clamp(wz_cmd - wz_meas, -C.YAW_FF_ERR_CLIP, C.YAW_FF_ERR_CLIP)
        d = torch.clamp(d, -C.YAW_FF_MAX, C.YAW_FF_MAX) * torch.clamp(f[:, -1, 0:1].abs() / C.YAW_FF_V, 0.0, 1.0)   # capped, only while moving
        return d * torch.tensor(YAW_FF_SIGN, device=obs_hist.device, dtype=obs_hist.dtype)

    def step_ff(self, obs_hist: torch.Tensor, step_state: torch.Tensor) -> torch.Tensor:
        """In-place stepping reference (stepgait.py) at the env's (phase, gate); the exported policy keeps the same state itself."""
        cmd = obs_hist.reshape(-1, C.HISTORY_LEN, C.ONE_STEP_OBS)[:, -1, 0:3]
        return SG.step_ff(torch, step_state[:, 0], step_state[:, 1], cmd)

    @staticmethod
    def hw_of(step_state: torch.Tensor) -> torch.Tensor:
        return step_state[:, 2:2 + C.HW_DESC_DIM]

    def mean_action(self, obs_hist: torch.Tensor, step_state: torch.Tensor) -> torch.Tensor:
        hw = self.hw_of(step_state)                              # the descriptor has no left/right part: unchanged by the mirror
        if not C.MIRROR_AVG:
            return self.raw_action(obs_hist, hw) + self.yaw_ff(obs_hist) + self.step_ff(obs_hist, step_state)
        return (0.5 * (self.raw_action(obs_hist, hw) + mirror_actions(self.raw_action(mirror_obs(obs_hist), hw)))
                + self.yaw_ff(obs_hist) + self.step_ff(obs_hist, step_state))

    def distribution(self, obs_hist: torch.Tensor, step_state: torch.Tensor) -> Normal:
        mean = self.mean_action(obs_hist, step_state)
        std = self.std()
        if C.MIRROR_AVG:
            std = 0.5 * (std + std[PERM])                 # symmetric exploration noise too
        return Normal(mean, std.expand_as(mean))

    def value(self, critic_obs: torch.Tensor) -> torch.Tensor:
        return self.critic(critic_obs).squeeze(-1)


def _upgrade_mk8(ac: ActorCritic, sd: dict) -> tuple[dict, bool]:
    """MK8 / safe_ffb_r0 -> MK9 shapes. New actor and critic input columns get ZERO weights, so the upgraded policy and value are
    exactly the old ones until training moves them (selftest 'upgrade'); the wider env head keeps its first 5 outputs."""
    own = ac.state_dict()
    sd = dict(sd)
    changed = False
    for key in ("actor.0.weight", "critic.0.weight"):
        if key in sd and sd[key].shape != own[key].shape:
            old = sd[key]
            new = torch.zeros_like(own[key])
            new[:, :old.shape[1]] = old
            sd[key] = new
            changed = True
    for key in ("estimator.env_head.2.weight", "estimator.env_head.2.bias"):
        if key in sd and sd[key].shape != own[key].shape:
            new = own[key].clone()
            new[:sd[key].shape[0]] = sd[key]
            sd[key] = new
            changed = True
    return sd, changed


def load_weights(ac: ActorCritic, sd: dict) -> str:
    """Accepts an MK9 checkpoint ('mk9'), an MK8 checkpoint ('mk8', upgraded) or safe_ffb_r0's weights ('safe_ffb_r0': estimator
    encoder/vel/z + actor, no critic, no aux heads). Missing parts keep their fresh initialisation; anything unexpected or
    misshapen (after the upgrade) fails loudly."""
    sd, upgraded = _upgrade_mk8(ac, sd)
    own = dict(ac.state_dict())
    for k, v in sd.items():
        assert k in own, f"unexpected key {k}"
        assert own[k].shape == v.shape, f"shape mismatch {k}: {tuple(v.shape)} vs {tuple(own[k].shape)}"
    res = ac.load_state_dict(sd, strict=False)
    kind = ("mk8" if upgraded else "mk9") if not res.missing_keys else "safe_ffb_r0"
    if kind == "safe_ffb_r0":
        allowed = ("critic.", "log_std", "estimator.slip_head", "estimator.contact_head", "estimator.env_head", "estimator.terrain_head")
        bad = [k for k in res.missing_keys if not k.startswith(allowed)]
        assert not bad, f"warm start is missing policy weights: {bad}"
    return kind


class DeployPolicy(nn.Module):
    """TERM-MAJOR (B, 600) -> action (B, 16) = governor -> mirror-averaged policy mean + yaw wheel law + stepping reference + the
    env's wheel limiter. State: the stepping phase and gate per robot (reset when the batch size changes). Any start phase is
    safe: the gate always ramps up from 0, so the gait fades in.

    MK9 buffers (edit an exported file with set_hardware.py, no retraining):
      hw      (6,) hardware descriptor, zeros = unknown (constants "Hardware descriptor"); also sets the limiter's wheel curve
      gov     (3,) governor: [vx cap, lateral acceleration limit, enabled]. Clamps the command in every history frame to
              vx in [VX_MIN, cap], |vy| <= VY_MAX, |wz| <= min(WZ_MAX, a_lat / max(|vx|, 0.5)): inside the trained ranges, so
              it never shows the policy a command it was not trained on."""

    TERM_DIMS = (3, 3, 3, 16, 16, 16, 3)

    def __init__(self, ac: ActorCritic):
        super().__init__()
        self.estimator = ac.estimator
        self.actor = ac.actor
        self.rho = float(C.WHEEL_SAT_LIMIT)
        self.brake_rho = float(C.WHEEL_BRAKE_LIMIT)
        self.clip = float(C.WHEEL_TARGET_CLIP)
        self.register_buffer("perm_16", torch.tensor(PERM, dtype=torch.long))
        self.register_buffer("sign_16", torch.tensor(SIGN, dtype=torch.float32))
        self.register_buffer("cmd_sign", torch.tensor(CMD_SIGN, dtype=torch.float32))
        self.register_buffer("gyro_sign", torch.tensor(GYRO_SIGN, dtype=torch.float32))
        self.register_buffer("grav_sign", torch.tensor(GRAV_SIGN, dtype=torch.float32))
        self.register_buffer("pose_sign", torch.tensor(POSE_SIGN, dtype=torch.float32))
        self.register_buffer("yaw_ff_sign", torch.tensor(YAW_FF_SIGN, dtype=torch.float32))
        self.yaw_kin = float(C.YAW_FF_KIN)
        self.yaw_fb = float(C.YAW_FF_FB)
        self.ang_scale = float(C.ANG_VEL_SCALE)
        self.yaw_v = float(C.YAW_FF_V)
        self.yaw_wz_on = float(C.YAW_FF_WZ_ON)
        self.yaw_err_clip = float(C.YAW_FF_ERR_CLIP)
        self.yaw_max = float(C.YAW_FF_MAX)
        self.mirror_avg = bool(C.MIRROR_AVG)
        self.recovery_step = bool(C.RECOVERY_STEP)
        self.phase = torch.zeros(1)
        self.gate = torch.zeros(1)
        self.register_buffer("hw", torch.zeros(C.HW_DESC_DIM))
        self.register_buffer("gov", torch.tensor([float(C.GOV_VX_CAP), float(C.GOV_A_LAT), 1.0]))
        # MK9 command slew (0 = off): a step in vx reaches the network as a ramp (up / down m/s^2), inside the trained command
        # distribution (CMD_ACCEL 1-3); the governed history is kept so all 10 frames stay consistent. Reset at episode start.
        self.register_buffer("slew", torch.tensor([0.0, 0.0]))
        self.vx_hist = torch.zeros(1, C.HISTORY_LEN)
        self.vx_min = float(C.VX_MIN)
        self.vy_max = float(C.VY_MAX)
        self.wz_max = float(C.WZ_MAX)
        self.register_buffer("sg_off", torch.tensor(SG.OFFSETS, dtype=torch.float32))
        self.register_buffer("sg_xl", torch.tensor(SG.X_LEVER, dtype=torch.float32))
        self.register_buffer("sg_xd", torch.tensor([h[0] for h in SG.HUB_DEF], dtype=torch.float32))
        self.register_buffer("sg_zd", torch.tensor([h[1] for h in SG.HUB_DEF], dtype=torch.float32))
        self.register_buffer("sg_t1d", torch.tensor([q[0] for q in SG.Q_DEF], dtype=torch.float32))
        self.register_buffer("sg_t2d", torch.tensor([q[1] for q in SG.Q_DEF], dtype=torch.float32))

    def _gate_next(self, g_prev: torch.Tensor, cmd: torch.Tensor, qrel: torch.Tensor) -> torch.Tensor:
        slow = torch.clamp(1.0 - (cmd[:, 0].abs() - SG.VX_SLOW[0]) / (SG.VX_SLOW[1] - SG.VX_SLOW[0]), 0.0, 1.0)
        tgt = torch.clamp(torch.maximum(cmd[:, 1].abs() / SG.VY_ON, cmd[:, 2].abs() / SG.WZ_ON * slow), 0.0, 1.0)
        if self.recovery_step:
            hip = qrel[:, 0::4].abs().amax(dim=1)
            thigh = qrel[:, 1::4].abs().amax(dim=1)
            stand = (cmd[:, 0].abs() < SG.REC_CMD) & (cmd[:, 1].abs() < SG.REC_CMD) & (cmd[:, 2].abs() < SG.REC_CMD)
            rec = torch.maximum(torch.clamp((hip - SG.REC_HIP[0]) / (SG.REC_HIP[1] - SG.REC_HIP[0]), 0.0, 1.0),
                                torch.clamp((thigh - SG.REC_THIGH[0]) / (SG.REC_THIGH[1] - SG.REC_THIGH[0]), 0.0, 1.0))
            tgt = torch.maximum(tgt, torch.where(stand, rec, torch.zeros_like(rec)))
        step = SG.DT / SG.RAMP
        return g_prev + torch.clamp(tgt - g_prev, -step, step)

    def _step_ff(self, phase: torch.Tensor, g: torch.Tensor, cmd: torch.Tensor) -> torch.Tensor:
        p = phase.unsqueeze(1) + self.sg_off
        p = p - torch.floor(p)
        swing = p < SG.SWING
        s_sw = torch.clamp(p / SG.SWING, 0.0, 1.0)
        s_st = torch.clamp((p - SG.SWING) / (1.0 - SG.SWING), 0.0, 1.0)
        m = -2.0 * SG.SWING / (1.0 - SG.SWING)
        h00 = 2 * s_sw ** 3 - 3 * s_sw ** 2 + 1
        h10 = s_sw ** 3 - 2 * s_sw ** 2 + s_sw
        h01 = -2 * s_sw ** 3 + 3 * s_sw ** 2
        h11 = s_sw ** 3 - s_sw ** 2
        shape = torch.where(swing, -h00 + m * h10 + h01 + m * h11, 1.0 - 2.0 * s_st)
        t_st = (1.0 - SG.SWING) / SG.FREQ
        A = 0.5 * t_st * (SG.VY_GAIN * cmd[:, 1:2] + cmd[:, 2:3] * SG.TURN_GAIN * SG.LEVER * self.sg_xl)
        gg = g.unsqueeze(1)
        hip = torch.clamp(gg * A * shape / SG.LEG_DZ, -SG.HIP_MAX, SG.HIP_MAX)
        lift = torch.where(swing, gg * SG.LIFT * torch.sin(math.pi * s_sw) ** 2, torch.zeros_like(s_sw))
        x = self.sg_xd + 0.0 * lift
        z = self.sg_zd + lift
        d = torch.clamp(torch.sqrt(x * x + z * z), abs(SG.L1 - SG.L2) + 1e-3, SG.L1 + SG.L2 - 1e-3)
        c = torch.clamp((d * d - SG.L1 * SG.L1 - SG.L2 * SG.L2) / (2.0 * SG.L1 * SG.L2), -1.0, 1.0)
        t2 = -torch.arccos(c)
        t1 = torch.atan2(-x, -z) - torch.atan2(SG.L2 * torch.sin(t2), SG.L1 + SG.L2 * torch.cos(t2))
        w_self = torch.where(swing, torch.sin(math.pi * s_sw) ** 2, torch.zeros_like(s_sw))
        po = p + 0.5
        po = po - torch.floor(po)
        w_other = torch.where(po < SG.SWING, torch.sin(math.pi * torch.clamp(po / SG.SWING, 0.0, 1.0)) ** 2, torch.zeros_like(s_sw))
        w0 = SG.MASS * 9.81 / 4.0
        dW = gg * w0 * (w_other - w_self)
        zp = -SG.L1 * torch.cos(t1) - SG.L2 * torch.cos(t1 + t2)
        ch, sh = torch.cos(hip), torch.sin(hip)
        kc = SG.GRAV_COMP / SG.KP_NOM
        hip = hip + kc * (w0 + dW) * sh * zp
        dt1 = (t1 - self.sg_t1d - kc * dW * ch * (SG.L1 * torch.sin(t1) + SG.L2 * torch.sin(t1 + t2))) / 0.25
        dt2 = (t2 - self.sg_t2d - kc * dW * ch * (SG.L2 * torch.sin(t1 + t2))) / 0.25
        zero = torch.zeros_like(hip[:, 0])
        cols = []
        for i in range(4):
            cols += [hip[:, i] / 0.125, dt1[:, i], dt2[:, i], zero]
        return torch.stack(cols, dim=1)

    def _pi(self, frames: torch.Tensor) -> torch.Tensor:
        b = frames.shape[0]
        v_hat, z = self.estimator(frames.reshape(b, C.OBS_DIM))
        return self.actor(torch.cat([frames[:, -1, :], v_hat, z, self.hw.unsqueeze(0).expand(b, -1)], dim=-1))

    def _govern(self, frames: torch.Tensor) -> torch.Tensor:
        if float(self.gov[2]) < 0.5:
            return frames
        vx = torch.clamp(frames[:, :, 0], min=self.vx_min, max=float(self.gov[0]))
        if float(self.slew[0]) > 0.0:
            b = frames.shape[0]
            fresh = frames[:, -1, 41:57].abs().sum(dim=1) == 0.0          # last action all zero: a new episode
            if self.vx_hist.shape[0] != b:
                self.vx_hist = vx.clone()
            self.vx_hist = torch.where(fresh.unsqueeze(1), torch.zeros_like(vx), self.vx_hist)   # a new episode starts at rest
            prev = self.vx_hist[:, -1]
            dv = vx[:, -1] - prev
            up = float(self.slew[0]) * SG.DT
            down = float(self.slew[1]) * SG.DT
            new = prev + torch.clamp(dv, min=-down, max=up)
            self.vx_hist = torch.cat([self.vx_hist[:, 1:], new.unsqueeze(1)], dim=1)
            vx = self.vx_hist
        vy = torch.clamp(frames[:, :, 1], min=-self.vy_max, max=self.vy_max)
        wlim = torch.clamp(float(self.gov[1]) / torch.clamp(vx.abs(), min=0.5), max=self.wz_max)
        wz = torch.maximum(torch.minimum(frames[:, :, 2], wlim), -wlim)
        return torch.cat([vx.unsqueeze(-1), vy.unsqueeze(-1), wz.unsqueeze(-1), frames[:, :, 3:]], dim=-1)

    def _wheel_curve(self) -> Tuple[float, float, float]:
        if float(self.hw[0]) > 0.5:
            vnl = float(self.hw[4]) * 10.0 + 50.0
            return 14.0 * (float(self.hw[3]) * 0.125 + 0.925), vnl, max(vnl, self.clip)
        return 14.0, 45.0, self.clip

    def _mirror(self, f: torch.Tensor) -> torch.Tensor:
        return torch.cat([f[..., 0:3] * self.cmd_sign, f[..., 3:6] * self.gyro_sign, f[..., 6:9] * self.grav_sign,
                          f[..., 9:25][:, :, self.perm_16] * self.sign_16, f[..., 25:41][:, :, self.perm_16] * self.sign_16,
                          f[..., 41:57][:, :, self.perm_16] * self.sign_16, f[..., 57:60] * self.pose_sign], dim=-1)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        b = obs.shape[0]
        if self.phase.shape[0] != b:
            self.phase = torch.zeros(b, device=obs.device)
            self.gate = torch.zeros(b, device=obs.device)
        frames = torch.cat([
            obs[:, 0:30].reshape(b, 10, 3), obs[:, 30:60].reshape(b, 10, 3), obs[:, 60:90].reshape(b, 10, 3),
            obs[:, 90:250].reshape(b, 10, 16), obs[:, 250:410].reshape(b, 10, 16), obs[:, 410:570].reshape(b, 10, 16),
            obs[:, 570:600].reshape(b, 10, 3)], dim=-1)
        frames = self._govern(frames)
        if self.mirror_avg:
            a = 0.5 * (self._pi(frames) + self._pi(self._mirror(frames))[:, self.perm_16] * self.sign_16)
        else:
            a = self._pi(frames)
        wz_cmd = frames[:, -1, 2:3]
        wz_meas = frames[:, -3:, 5].mean(dim=1, keepdim=True) / self.ang_scale
        fade = torch.clamp(frames[:, -1, 0:1].abs() / self.yaw_v, 0.0, 1.0)
        on = torch.clamp(wz_cmd.abs() / self.yaw_wz_on, 0.0, 1.0)
        d = self.yaw_kin * wz_cmd + self.yaw_fb * on * torch.clamp(wz_cmd - wz_meas, -self.yaw_err_clip, self.yaw_err_clip)
        a = a + torch.clamp(d, -self.yaw_max, self.yaw_max) * fade * self.yaw_ff_sign
        cmd = frames[:, -1, 0:3]
        g = self._gate_next(self.gate, cmd, frames[:, -1, 9:25])   # same order as env.py: gate from this frame, phase advances after
        a = a + self._step_ff(self.phase, g, cmd)
        p = self.phase + SG.FREQ * SG.DT * (g > 0.0).float()
        self.phase = p - torch.floor(p)
        self.gate = g
        a = torch.clamp(a, -100.0, 100.0)
        # wheel limiter (env._limit_action): drive torque under rho of available, braking under brake_rho
        stall, vnl, clip = self._wheel_curve()
        w_signed = frames[:, -1, [28, 32, 36, 40]] / 0.05
        w = torch.clamp(w_signed, min=0.0)
        tau_avail = torch.clamp(stall * (1.0 - w / vnl), min=0.5)
        max_a = torch.clamp(w + self.rho * tau_avail / 0.5, max=clip) / 5.0
        brake_avail = torch.clamp(stall * (1.0 + w_signed / vnl), min=0.0, max=stall)
        min_a = torch.clamp(w_signed - self.brake_rho * brake_avail / 0.5, min=-clip, max=clip) / 5.0
        out = a.clone()
        for i in range(4):
            j = 4 * i + 3
            out[:, j] = torch.maximum(torch.minimum(a[:, j], max_a[:, i]), min_a[:, i])
        return out


def frame_major_to_term_major(obs: torch.Tensor) -> torch.Tensor:
    b = obs.shape[0]
    frames = obs.reshape(b, C.HISTORY_LEN, C.ONE_STEP_OBS)
    out, start = [], 0
    for d in DeployPolicy.TERM_DIMS:
        out.append(frames[:, :, start:start + d].reshape(b, -1))
        start += d
    return torch.cat(out, dim=-1)


def export_policy(ac: ActorCritic, path: str | Path, hw=None, vx_cap=None) -> None:
    pol = DeployPolicy(copy.deepcopy(ac).cpu()).eval()
    if hw is not None:
        pol.hw.copy_(torch.as_tensor(hw, dtype=torch.float32))
    if vx_cap is not None:
        pol.gov[0] = float(vx_cap)
    with torch.no_grad():
        scripted = torch.jit.script(pol)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    scripted.save(str(path))
