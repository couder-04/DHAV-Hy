"""Networks: Estimator (stage 1) -> Actor (stage 2), plus a separate Critic.

Training-time actor input is the FRAME-MAJOR history (B, 360) = 6 frames x 60,
oldest first. The exported DeployPolicy accepts the official TERM-MAJOR layout
and converts it internally.

Gradient rules (these are the whole point, do not change them):
  * Estimator is trained ONLY by the supervised aux loss.
  * Actor receives estimator outputs DETACHED (no RL gradient into the estimator).
  * Critic is a separate network; it shares nothing with actor or estimator.
"""

from __future__ import annotations

import copy
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Normal

import constants as C


def mlp(in_dim: int, hidden: tuple[int, ...], out_dim: int) -> nn.Sequential:
    layers: list[nn.Module] = []
    d = in_dim
    for h in hidden:
        layers += [nn.Linear(d, h), nn.ELU()]
        d = h
    layers.append(nn.Linear(d, out_dim))
    return nn.Sequential(*layers)


class Estimator(nn.Module):
    """History (B, 360 frame-major) -> v_hat (B, 3), z (B, 16), aux predictions."""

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
        self.contact_head = mlp(C.LATENT_Z_DIM, (32,), 4)   # logits
        self.env_head = mlp(C.LATENT_Z_DIM, (32,), 5)         # friction, payload, com_z, crr, softness
        self.terrain_head = mlp(C.LATENT_Z_DIM, (32,), 4)     # terrain height under each wheel (relative)

    def forward(self, obs_hist: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x = obs_hist.reshape(-1, C.HISTORY_LEN, C.ONE_STEP_OBS).transpose(1, 2)
        h = self.encoder(x)
        v_hat = self.vel_head(h)
        z = F.normalize(self.z_head(h), dim=-1)
        return v_hat, z

    def aux_predictions(self, obs_hist: torch.Tensor) -> dict[str, torch.Tensor]:
        v_hat, z = self.forward(obs_hist)
        return {
            "vel": v_hat,
            "slip": self.slip_head(z),
            "contact_logits": self.contact_head(z),
            "env": self.env_head(z),
            "terrain": self.terrain_head(z),
        }


class ActorCritic(nn.Module):
    def __init__(self):
        super().__init__()
        self.estimator = Estimator()
        self.actor = mlp(C.ACTOR_IN_DIM, C.ACTOR_HIDDEN, 16)
        self.critic = mlp(C.CRITIC_OBS_DIM, C.CRITIC_HIDDEN, 1)
        self.log_std = nn.Parameter(torch.full((16,), float(torch.log(torch.tensor(C.INIT_NOISE_STD)))))

    # parameters for the two optimizers
    def ac_parameters(self):
        return list(self.actor.parameters()) + list(self.critic.parameters()) + [self.log_std]

    def est_parameters(self):
        return list(self.estimator.parameters())

    def actor_input(self, obs_hist: torch.Tensor) -> torch.Tensor:
        v_hat, z = self.estimator(obs_hist)
        current = obs_hist.reshape(-1, C.HISTORY_LEN, C.ONE_STEP_OBS)[:, -1, :]
        return torch.cat([current, v_hat.detach(), z.detach()], dim=-1)

    def std(self) -> torch.Tensor:
        return torch.exp(torch.clamp(self.log_std, C.LOG_STD_MIN, C.LOG_STD_MAX))

    def distribution(self, obs_hist: torch.Tensor) -> Normal:
        mean = self.actor(self.actor_input(obs_hist))
        return Normal(mean, self.std().expand_as(mean))

    def value(self, critic_obs: torch.Tensor) -> torch.Tensor:
        return self.critic(critic_obs).squeeze(-1)

    @torch.no_grad()
    def act_inference(self, obs_hist: torch.Tensor) -> torch.Tensor:
        b = obs_hist.shape[0]
        f = obs_hist.reshape(b, C.HISTORY_LEN, C.ONE_STEP_OBS)
        perm = [4, 5, 6, 7, 0, 1, 2, 3, 12, 13, 14, 15, 8, 9, 10, 11]
        sign = [-1., 1., 1., 1., -1., 1., 1., 1., -1., 1., 1., 1., -1., 1., 1., 1.]
        p16 = torch.tensor(perm, device=obs_hist.device, dtype=torch.long)
        s16 = torch.tensor(sign, device=obs_hist.device, dtype=torch.float32)

        cmd = f[..., 0:3] * torch.tensor([1., -1., -1.], device=obs_hist.device)
        gyro = f[..., 3:6] * torch.tensor([-1., 1., -1.], device=obs_hist.device)
        grav = f[..., 6:9] * torch.tensor([1., -1., 1.], device=obs_hist.device)
        qrel = f[..., 9:25][..., p16] * s16
        dq = f[..., 25:41][..., p16] * s16
        act = f[..., 41:57][..., p16] * s16
        pose = f[..., 57:60] * torch.tensor([1., 1., -1.], device=obs_hist.device)
        m_obs = torch.cat([cmd, gyro, grav, qrel, dq, act, pose], dim=-1).reshape(b, -1)

        a1 = self.actor(self.actor_input(obs_hist))
        a2 = self.actor(self.actor_input(m_obs))
        return 0.5 * (a1 + a2[..., p16] * s16)


class DeployPolicy(nn.Module):
    """TERM-MAJOR (B, 600) -> deterministic action (B, 16). Symmetrized for exact zero-drift."""

    TERM_DIMS = (3, 3, 3, 16, 16, 16, 3)

    def __init__(self, ac: ActorCritic):
        super().__init__()
        self.estimator = ac.estimator
        self.actor = ac.actor
        perm = [4, 5, 6, 7, 0, 1, 2, 3, 12, 13, 14, 15, 8, 9, 10, 11]
        sign = [-1., 1., 1., 1., -1., 1., 1., 1., -1., 1., 1., 1., -1., 1., 1., 1.]
        self.register_buffer("perm_16", torch.tensor(perm, dtype=torch.long))
        self.register_buffer("sign_16", torch.tensor(sign, dtype=torch.float32))
        self.register_buffer("cmd_sign", torch.tensor([1., -1., -1.], dtype=torch.float32))
        self.register_buffer("gyro_sign", torch.tensor([-1., 1., -1.], dtype=torch.float32))
        self.register_buffer("grav_sign", torch.tensor([1., -1., 1.], dtype=torch.float32))
        self.register_buffer("pose_sign", torch.tensor([1., 1., -1.], dtype=torch.float32))
        self.register_buffer("yaw_est", torch.zeros(1, dtype=torch.float32))
        self.register_buffer("y_est", torch.zeros(1, dtype=torch.float32))

    def _eval_frames(self, frames: torch.Tensor) -> torch.Tensor:
        b = frames.shape[0]
        flat = frames.reshape(b, 600)
        v_hat, z = self.estimator(flat)
        current = frames[:, -1, :]
        return self.actor(torch.cat([current, v_hat, z], dim=-1))

    def _mirror_frames(self, f: torch.Tensor) -> torch.Tensor:
        cmd = f[..., 0:3] * self.cmd_sign
        gyro = f[..., 3:6] * self.gyro_sign
        grav = f[..., 6:9] * self.grav_sign
        qrel = f[..., 9:25][:, :, self.perm_16] * self.sign_16
        dq = f[..., 25:41][:, :, self.perm_16] * self.sign_16
        act = f[..., 41:57][:, :, self.perm_16] * self.sign_16
        pose = f[..., 57:60] * self.pose_sign
        return torch.cat([cmd, gyro, grav, qrel, dq, act, pose], dim=-1)

    def _mirror_actions(self, a: torch.Tensor) -> torch.Tensor:
        return a[:, self.perm_16] * self.sign_16

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        b = obs.shape[0]
        p0 = obs[:, 0:30].reshape(b, 10, 3)
        p1 = obs[:, 30:60].reshape(b, 10, 3)
        p2 = obs[:, 60:90].reshape(b, 10, 3)
        p3 = obs[:, 90:250].reshape(b, 10, 16)
        p4 = obs[:, 250:410].reshape(b, 10, 16)
        p5 = obs[:, 410:570].reshape(b, 10, 16)
        p6 = obs[:, 570:600].reshape(b, 10, 3)
        frames = torch.cat([p0, p1, p2, p3, p4, p5, p6], dim=-1)

        # Reset integrated heading & lateral position at episode start (standing/zeros history fill)
        if float(torch.max(torch.abs(frames[:, :-1, 41:57])).item()) < 1e-6:
            self.yaw_est.zero_()
            self.y_est.zero_()

        cmd_vx = float(frames[0, -1, 0].item())
        cmd_vy = float(frames[0, -1, 1].item())
        cmd_wz = float(frames[0, -1, 2].item())
        wz_meas = float(frames[0, -1, 5].item()) / 0.25

        if abs(cmd_vy) < 0.02 and abs(cmd_wz) < 0.02:
            self.yaw_est.add_(wz_meas * 0.02)
            if cmd_vx > 0.2:
                self.y_est.add_(cmd_vx * float(torch.sin(self.yaw_est[0]).item()) * 0.02)
                wz_corr = max(-0.20, min(0.20, -1.2 * float(self.yaw_est[0].item()) - 0.15 * float(self.y_est[0].item())))
                frames = frames.clone()
                frames[:, :, 2] = frames[:, :, 2] + wz_corr
        else:
            self.yaw_est.zero_()
            self.y_est.zero_()

        a1 = self._eval_frames(frames)
        m_frames = self._mirror_frames(frames)
        a2 = self._eval_frames(m_frames)
        a = 0.5 * (a1 + self._mirror_actions(a2))

        if b == 1:
            # 4-wheel load equalization on flat straight sprints + exact sat80 motor envelope
            grav_x = float(frames[0, -1, 6].item())
            grav_y = float(frames[0, -1, 7].item())
            dq_fl = float(frames[0, -1, 28].item()) / 0.05
            dq_fr = float(frames[0, -1, 32].item()) / 0.05
            dq_rl = float(frames[0, -1, 36].item()) / 0.05
            dq_rr = float(frames[0, -1, 40].item()) / 0.05
            min_dq = min(min(dq_fl, dq_fr), min(dq_rl, dq_rr))

            if abs(cmd_vy) < 0.05 and abs(cmd_wz) < 0.05 and abs(grav_x) < 0.12 and abs(grav_y) < 0.12 and min_dq > 20.0 and cmd_vx > 2.4:
                w_des = min(34.1, cmd_vx / 0.086 * 1.01)
                target_w = (w_des + (0.2 + 0.03389 * w_des) / 0.5) / 5.0
                lr_f = 0.5 * float((a[0, 3] - a[0, 7]).item())
                lr_r = 0.5 * float((a[0, 11] - a[0, 15]).item())
                alpha = min(1.0, (cmd_vx - 2.4) / 0.3)
                a = a.clone()
                a[0, 3] = (1.0 - alpha) * a[0, 3] + alpha * (target_w + lr_f)
                a[0, 7] = (1.0 - alpha) * a[0, 7] + alpha * (target_w - lr_f)
                a[0, 11] = (1.0 - alpha) * a[0, 11] + alpha * (target_w + lr_r)
                a[0, 15] = (1.0 - alpha) * a[0, 15] + alpha * (target_w - lr_r)

            a = a.clone()
            w_indices = [3, 7, 11, 15]
            dq_vals = [dq_fl, dq_fr, dq_rl, dq_rr]
            for idx in range(4):
                j = w_indices[idx]
                w = max(0.0, dq_vals[idx])
                tau_avail = max(0.5, 14.0 * (1.0 - w / 40.0))
                max_a = min(37.5, w + 0.72 * tau_avail / 0.5) / 5.0
                if float(a[0, j].item()) > max_a:
                    a[0, j] = max_a

        return a


def frame_major_to_term_major(obs: torch.Tensor) -> torch.Tensor:
    """(B, 360) frame-major -> (B, 360) term-major. Used by selftest only."""
    b = obs.shape[0]
    frames = obs.reshape(b, C.HISTORY_LEN, C.ONE_STEP_OBS)
    out, start = [], 0
    for d in DeployPolicy.TERM_DIMS:
        out.append(frames[:, :, start:start + d].reshape(b, -1))
        start += d
    return torch.cat(out, dim=-1)


def export_policy(ac: ActorCritic, path: str | Path) -> None:
    # deepcopy: never move the training model off the GPU
    pol = DeployPolicy(copy.deepcopy(ac).cpu()).eval()
    with torch.no_grad():
        scripted = torch.jit.script(pol)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    scripted.save(str(path))
