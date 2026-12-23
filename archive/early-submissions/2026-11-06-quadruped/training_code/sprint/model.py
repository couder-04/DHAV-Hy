"""Networks and the stride feed-forward.

a = (1 - alpha) * pi_roll(x) + alpha * pi_stride(x) + FF(phase, alpha, frame),   x = (frame, v_hat, z, phase)

pi_roll is the parent. pi_stride is new, its last layer starts at zero, so at speed the policy starts out as
exactly the scripted stride (which already holds 4+ m/s in evaluator physics) and only learns corrections.

* Estimator (supervised only): history -> v_hat, z, plus a NEW phase head: sin, cos of the stride phase.
* FF is plain geometry (gait.py), no weights. alpha = f(command, v_hat), so below about 2.7 m/s FF is
  exactly zero and the policy is the rolling parent.
* During open-clock training `phase` comes from the env. When deployed it comes from the estimator, so
  the exported module has no internal state: the stride phase is read from the 10-frame history.
"""

from __future__ import annotations

import copy
import math
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Normal

import constants as C
import gait as G


def mlp(in_dim: int, hidden: tuple[int, ...], out_dim: int) -> nn.Sequential:
    layers: list[nn.Module] = []
    d = in_dim
    for h in hidden:
        layers += [nn.Linear(d, h), nn.ELU()]
        d = h
    layers.append(nn.Linear(d, out_dim))
    return nn.Sequential(*layers)


class Estimator(nn.Module):
    """History (B, 600 frame-major) -> v_hat (B, 3), z (B, 16), phase (B, 2) and aux predictions."""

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
        # The phase has its own small network. It must not share layers with v_hat and z: training a new head
        # through the parent's encoder drifts both and the rolling skill collapses (measured: 3.0 -> 1.2 m/s).
        self.phase_net = nn.Sequential(
            nn.Conv1d(C.ONE_STEP_OBS, 48, kernel_size=3, padding=1), nn.ELU(),
            nn.Conv1d(48, 24, kernel_size=3, padding=1), nn.ELU(),
            nn.Flatten(),
            nn.Linear(24 * C.HISTORY_LEN, 64), nn.ELU(),
            nn.Linear(64, 2),
        )
        self.slip_head = mlp(C.LATENT_Z_DIM, (32,), 4)
        self.contact_head = mlp(C.LATENT_Z_DIM, (32,), 4)     # logits
        self.env_head = mlp(C.LATENT_Z_DIM, (32,), 5)         # friction, payload, com_z, crr, softness
        self.terrain_head = mlp(C.LATENT_Z_DIM, (32,), 4)     # terrain height under each wheel (relative)

    def forward(self, obs_hist: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        x = obs_hist.reshape(-1, C.HISTORY_LEN, C.ONE_STEP_OBS).transpose(1, 2)
        h = self.encoder(x)
        return self.vel_head(h), F.normalize(self.z_head(h), dim=-1), self.phase_net(x)

    def aux_predictions(self, obs_hist: torch.Tensor) -> dict[str, torch.Tensor]:
        v_hat, z, p = self.forward(obs_hist)
        return {"vel": v_hat, "phase": p, "slip": self.slip_head(z), "contact_logits": self.contact_head(z),
                "env": self.env_head(z), "terrain": self.terrain_head(z)}


class StrideFF(nn.Module):
    """TorchScript copy of gait.leg_targets, in action units. Zero at alpha = 0. Tested against the JAX copy."""

    def __init__(self):
        super().__init__()
        g = C.GAIT
        self.S, self.f, self.D, self.h, self.z0 = float(g["S"]), float(g["f"]), float(g["D"]), float(g["h"]), float(g["z0"])
        self.v_on, self.v_full = float(g["v_on"]), float(g["v_full"])
        self.wheel_ff = float(g["wheel_ff"])
        self.dyn = float(g["dyn"])
        self.lead = float(g["lead"])
        self.kap = float(g.get("kap", 0.0))
        self.arc = float(g.get("arc", 0.0))
        self.wheel_margin = float(g["wheel_margin"])
        self.k_yaw = float(g.get("k_yaw", 2.0))
        self.speed_cap = float(g.get("speed_cap", 0.0))
        self.kp_pitch, self.kd_pitch = float(g["kp_pitch"]), float(g["kd_pitch"])
        self.kp_roll, self.kd_roll = float(g["kp_roll"]), float(g["kd_roll"])
        self.register_buffer("sp", torch.tensor([1.0, 1.0, -1.0, -1.0]))
        self.register_buffer("sr", torch.tensor([1.0, -1.0, 1.0, -1.0]))
        self.clip = float(C.WHEEL_TARGET_CLIP)
        hubs = G.default_hubs()
        self.register_buffer("offs", torch.tensor([0.0, 0.5, 0.5 + g["delta"], g["delta"]]))
        self.register_buffer("x_def", torch.tensor([h[0] for h in hubs]))
        self.register_buffer("z_def", torch.tensor([h[1] for h in hubs]))
        self.register_buffer("dx", torch.tensor([g["dx_f"], g["dx_f"], g["dx_r"], g["dx_r"]]))
        q = [(0.65, -1.44), (0.65, -1.44), (0.87, -1.37528), (0.87, -1.37528)]
        self.register_buffer("t1_def", torch.tensor([a for a, _ in q]))
        self.register_buffer("t2_def", torch.tensor([b for _, b in q]))

    def sweep(self, a: torch.Tensor) -> torch.Tensor:
        """Planned hub sweep speed at blend a. Added to the wheel rim speed this is a speed that does not come from the learned estimator."""
        return self.S * a * (G.F_LOW + (self.f - G.F_LOW) * a) / self.D

    def alpha(self, cmd_vx: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        vv = torch.minimum(cmd_vx, v + 0.4)
        return torch.clamp((vv - self.v_on) / (self.v_full - self.v_on), 0.0, 1.0)

    def _kin(self, phi: torch.Tensor, a: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        pv = phi.unsqueeze(1) + self.offs
        pv = pv - torch.floor(pv)
        S = self.S * a
        f = G.F_LOW + (self.f - G.F_LOW) * a
        u = S * f / self.D
        in_st = pv < self.D
        x_st = 0.5 * S - S * (pv / self.D)
        s = torch.clamp((pv - self.D) / (1.0 - self.D), 0.0, 1.0)
        m = -u * (1.0 - self.D) / f / (1.0 - self.kap)
        lift_s = s
        s = s - self.kap * torch.sin(2.0 * math.pi * s) / (2.0 * math.pi)
        h00 = 2.0 * s ** 3 - 3.0 * s ** 2 + 1.0
        h10 = s ** 3 - 2.0 * s ** 2 + s
        h01 = -2.0 * s ** 3 + 3.0 * s ** 2
        h11 = s ** 3 - s ** 2
        x_sw = h00 * (-0.5 * S) + h10 * m + h01 * (0.5 * S) + h11 * m
        x = torch.where(in_st, x_st, x_sw)
        lift = torch.where(in_st, torch.zeros_like(s), self.h * a * torch.sin(math.pi * lift_s) ** 2)
        x0 = self.x_def * (1.0 - a) + self.dx * a
        zb = self.z_def * (1.0 - a) + self.z0 * a
        x = x + x0
        zc = -torch.sqrt(torch.clamp(x0 * x0 + zb * zb - x * x, min=0.01))
        z = zb + self.arc * a * (zc - zb) + lift
        d = torch.clamp(torch.sqrt(x * x + z * z), abs(G.L1 - G.L2) + 1e-3, G.L1 + G.L2 - 1e-3)
        c = torch.clamp((d * d - G.L1 * G.L1 - G.L2 * G.L2) / (2.0 * G.L1 * G.L2), -1.0, 1.0)
        t2 = -torch.acos(c)
        t1 = torch.atan2(-x, -z) - torch.atan2(G.L2 * torch.sin(t2), G.L1 + G.L2 * torch.cos(t2))
        return t1, torch.clamp(t2, max=G.CALF_MAX)

    def forward(self, phase: torch.Tensor, alpha: torch.Tensor, v: torch.Tensor, frame: torch.Tensor) -> torch.Tensor:
        """phase (B, 2) = sin, cos; alpha (B,); v (B,) trunk speed; frame (B, 60) newest observation. Returns (B, 16).
        Legs follow gait.leg_targets; the balance loop and wheel law are the ones search_gait.py found the gait with."""
        phi = torch.atan2(phase[:, 0], phase[:, 1]) / (2.0 * math.pi)
        a = alpha.unsqueeze(1)
        lead = self.lead * alpha
        t1, _ = self._kin(phi + lead, a)
        _, t2 = self._kin(phi, a)
        f = G.F_LOW + (self.f - G.F_LOW) * a
        if self.dyn != 0.0:
            p1, _ = self._kin(phi + lead + G.DPHI, a)
            m1, _ = self._kin(phi + lead - G.DPHI, a)
            _, p2 = self._kin(phi + G.DPHI, a)
            _, m2 = self._kin(phi - G.DPHI, a)
            v1 = (p1 - m1) / (2.0 * G.DPHI) * f
            a1 = (p1 - 2.0 * t1 + m1) / (G.DPHI * G.DPHI) * f * f
            v2 = (p2 - m2) / (2.0 * G.DPHI) * f
            a2 = (p2 - 2.0 * t2 + m2) / (G.DPHI * G.DPHI) * f * f
            t1 = t1 + self.dyn * a * (G.I_THIGH * a1 + G.KD * v1) / G.KP
            t2 = t2 + self.dyn * a * (G.I_CALF * a2 + G.KD * v2) / G.KP
        # balance: raise or lower each hub against pitch and roll
        gyro = frame[:, 3:6] / C.ANG_VEL_SCALE
        grav = frame[:, 6:9]
        pitch = (self.kp_pitch * grav[:, 0] + self.kd_pitch * gyro[:, 1]).unsqueeze(1)
        roll = (self.kp_roll * grav[:, 1] - self.kd_roll * gyro[:, 0]).unsqueeze(1)
        dz = torch.clamp(-pitch * self.sp * 0.5 + roll * self.sr * 0.5, -0.07, 0.07) * a
        t1 = t1 + 2.4 * dz
        t2 = t2 - 4.8 * dz
        # alpha = 0 is EXACTLY zero, whatever the IK rounding
        d1 = (t1 - self.t1_def) / 0.25 * (a > 0.0).float()
        d2 = (t2 - self.t2_def) / 0.25 * (a > 0.0).float()
        # Wheels: rim = trunk speed - sweep + margin. A rim tied to anything else drags the hub (measured: sweep about zero).
        u = (self.S * a * f / self.D).squeeze(1)
        v_push = torch.clamp(v, min=3.0) + 0.3
        if self.speed_cap > 0.0:
            # follow the speed command: aim at most a little past it, and fade the push margin out once the trunk reaches it
            cmd_vx = frame[:, 0]
            v_push = torch.minimum(v_push, cmd_vx + 0.15)
            push = torch.clamp((cmd_vx - v) / 0.5 + 1.0, 0.0, 1.0)      # full push up to the command, gone 0.5 m/s past it
            om = torch.clamp((v_push - u) / G.R_WHEEL + self.wheel_margin * push, 0.0, self.clip)
        else:
            om = torch.clamp((v_push - u) / G.R_WHEEL + self.wheel_margin, 0.0, self.clip)
        yaw = self.k_yaw * (gyro[:, 2] - frame[:, 2])
        wl = self.wheel_ff * alpha * (om + yaw) / 5.0
        wr = self.wheel_ff * alpha * (om - yaw) / 5.0
        zero = torch.zeros_like(wl)
        rows = [zero, d1[:, 0], d2[:, 0], wl, zero, d1[:, 1], d2[:, 1], wr,
                zero, d1[:, 2], d2[:, 2], wl, zero, d1[:, 3], d2[:, 3], wr]
        return torch.stack(rows, dim=1)


class ActorCritic(nn.Module):
    def __init__(self):
        super().__init__()
        self.estimator = Estimator()
        self.actor = mlp(C.ACTOR_IN_DIM, C.ACTOR_HIDDEN, 16)
        self.actor_stride = mlp(C.ACTOR_IN_DIM, C.STRIDE_HIDDEN, 16)
        nn.init.zeros_(self.actor_stride[-1].weight)
        nn.init.zeros_(self.actor_stride[-1].bias)
        self.critic = mlp(C.CRITIC_OBS_DIM, C.CRITIC_HIDDEN, 1)
        self.log_std = nn.Parameter(torch.full((16,), float(math.log(C.INIT_NOISE_STD))))
        self.ff = StrideFF()

    def ac_parameters(self):
        return list(self.actor.parameters()) + list(self.actor_stride.parameters()) + list(self.critic.parameters()) + [self.log_std]

    def est_parameters(self):
        return [p for n, p in self.estimator.named_parameters() if not n.startswith("phase_net")]

    def phase_parameters(self):
        return list(self.estimator.phase_net.parameters())

    def std(self) -> torch.Tensor:
        return torch.exp(torch.clamp(self.log_std, C.LOG_STD_MIN, C.LOG_STD_MAX))

    def phase_estimate(self, obs_hist: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.estimator(obs_hist)[2].detach(), dim=-1, eps=1e-4)

    def mean_action(self, obs_hist: torch.Tensor, phase: torch.Tensor) -> torch.Tensor:
        v_hat, z, _ = self.estimator(obs_hist)
        current = obs_hist.reshape(-1, C.HISTORY_LEN, C.ONE_STEP_OBS)[:, -1, :]
        x = torch.cat([current, v_hat.detach(), z.detach(), phase], dim=-1)
        # The stride blend and the wheel targets follow the wheels, not the learned speed estimate. The estimate reads low at stride
        # speeds, which lowered the blend, which lowered the speed: the collapse seen in every training run.
        v_rim = torch.clamp(current[:, [28, 32, 36, 40]] / 0.05, min=0.0).mean(dim=1) * G.R_WHEEL
        al = self.ff.alpha(current[:, 0], v_rim + 0.2)
        a = al.unsqueeze(1)
        return (1.0 - a) * self.actor(x) + a * self.actor_stride(x) + self.ff(phase, al, v_rim + self.ff.sweep(al), current)

    def distribution(self, obs_hist: torch.Tensor, phase: torch.Tensor) -> Normal:
        mean = self.mean_action(obs_hist, phase)
        return Normal(mean, self.std().expand_as(mean))

    def value(self, critic_obs: torch.Tensor) -> torch.Tensor:
        return self.critic(critic_obs).squeeze(-1)


class ParentPolicy(nn.Module):
    """The frozen rolling policy (79-input actor), used by the anchor loss."""

    def __init__(self, sd: dict):
        super().__init__()
        self.estimator = Estimator()
        self.actor = mlp(C.PARENT_ACTOR_IN_DIM, C.ACTOR_HIDDEN, 16)
        self.estimator.load_state_dict({k[len("estimator."):]: v for k, v in sd.items() if k.startswith("estimator.")}, strict=False)
        self.actor.load_state_dict({k[len("actor."):]: v for k, v in sd.items() if k.startswith("actor.")})

    def forward(self, obs_hist: torch.Tensor) -> torch.Tensor:
        v_hat, z, _ = self.estimator(obs_hist)
        current = obs_hist.reshape(-1, C.HISTORY_LEN, C.ONE_STEP_OBS)[:, -1, :]
        return self.actor(torch.cat([current, v_hat, z], dim=-1))


def load_weights(ac: ActorCritic, sd: dict) -> str:
    """Accepts a sprint checkpoint, or a parent (79-input actor, 98-input critic): widens with zeros, so the
    new inputs start with no effect and the parent's behaviour is preserved."""
    # ff.* buffers describe a gait. The gait in force is the one in the current config, never the checkpoint's.
    sd = {k: v for k, v in sd.items() if not k.startswith("ff.")}
    kind = "sprint"
    for key, name in (("actor.0.weight", "actor"), ("critic.0.weight", "critic")):
        old, new = sd[key], dict(ac.named_parameters())[key]
        if old.shape != new.shape:
            kind = "parent"
            w = torch.zeros_like(new)
            w[:, :old.shape[1]] = old
            sd[key] = w
    res = ac.load_state_dict(sd, strict=False)
    bad = [k for k in res.missing_keys if not (k.startswith(("estimator.phase_net", "ff.", "actor_stride.")))]
    assert not bad and not res.unexpected_keys, (bad, res.unexpected_keys)
    return kind


PERM = [4, 5, 6, 7, 0, 1, 2, 3, 12, 13, 14, 15, 8, 9, 10, 11]
SIGN = [-1., 1., 1., 1., -1., 1., 1., 1., -1., 1., 1., 1., -1., 1., 1., 1.]


class DeployPolicy(nn.Module):
    """TERM-MAJOR (B, 600) -> action (B, 16). Stateless. Phase comes from the history, via the estimator."""

    TERM_DIMS = (3, 3, 3, 16, 16, 16, 3)

    def __init__(self, ac: ActorCritic):
        super().__init__()
        self.estimator = ac.estimator
        self.actor = ac.actor
        self.actor_stride = ac.actor_stride
        self.ff = ac.ff
        self.rho = float(C.WHEEL_SAT_LIMIT)
        self.brake_rho = float(C.WHEEL_BRAKE_LIMIT)
        self.clip = float(C.WHEEL_TARGET_CLIP)
        self.register_buffer("perm_16", torch.tensor(PERM, dtype=torch.long))
        self.register_buffer("sign_16", torch.tensor(SIGN, dtype=torch.float32))
        self.register_buffer("cmd_sign", torch.tensor([1., -1., -1.], dtype=torch.float32))
        self.register_buffer("gyro_sign", torch.tensor([-1., 1., -1.], dtype=torch.float32))
        self.register_buffer("grav_sign", torch.tensor([1., -1., 1.], dtype=torch.float32))
        self.register_buffer("pose_sign", torch.tensor([1., 1., -1.], dtype=torch.float32))

    def _eval_frames(self, frames: torch.Tensor) -> torch.Tensor:
        b = frames.shape[0]
        v_hat, z, p = self.estimator(frames.reshape(b, 600))
        p = F.normalize(p, dim=-1, eps=1e-4)
        current = frames[:, -1, :]
        x = torch.cat([current, v_hat, z, p], dim=-1)
        v_rim = torch.clamp(current[:, [28, 32, 36, 40]] / 0.05, min=0.0).mean(dim=1) * G.R_WHEEL
        al = self.ff.alpha(current[:, 0], v_rim + 0.2)
        a = al.unsqueeze(1)
        return (1.0 - a) * self.actor(x) + a * self.actor_stride(x) + self.ff(p, al, v_rim + self.ff.sweep(al), current)

    def _mirror_frames(self, f: torch.Tensor) -> torch.Tensor:
        cmd = f[..., 0:3] * self.cmd_sign
        gyro = f[..., 3:6] * self.gyro_sign
        grav = f[..., 6:9] * self.grav_sign
        qrel = f[..., 9:25][:, :, self.perm_16] * self.sign_16
        dq = f[..., 25:41][:, :, self.perm_16] * self.sign_16
        act = f[..., 41:57][:, :, self.perm_16] * self.sign_16
        pose = f[..., 57:60] * self.pose_sign
        return torch.cat([cmd, gyro, grav, qrel, dq, act, pose], dim=-1)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        b = obs.shape[0]
        frames = torch.cat([
            obs[:, 0:30].reshape(b, 10, 3), obs[:, 30:60].reshape(b, 10, 3), obs[:, 60:90].reshape(b, 10, 3),
            obs[:, 90:250].reshape(b, 10, 16), obs[:, 250:410].reshape(b, 10, 16), obs[:, 410:570].reshape(b, 10, 16),
            obs[:, 570:600].reshape(b, 10, 3)], dim=-1)
        a1 = self._eval_frames(frames)
        a2 = self._eval_frames(self._mirror_frames(frames))
        a = 0.5 * (a1 + a2[:, self.perm_16] * self.sign_16)
        # same wheel limiter as env._step_one: wheel torque stays under rho of what is available
        w = torch.clamp(frames[:, -1, [28, 32, 36, 40]] / 0.05, min=0.0)
        tau_avail = torch.clamp(14.0 * (1.0 - w / 45.0), min=0.5)
        max_a = torch.clamp(w + self.rho * tau_avail / 0.5, max=self.clip) / 5.0
        w_signed = frames[:, -1, [28, 32, 36, 40]] / 0.05
        brake_avail = torch.clamp(14.0 * (1.0 + w_signed / 45.0), min=0.0, max=14.0)
        min_a = torch.clamp(w_signed - self.brake_rho * brake_avail / 0.5, min=-self.clip, max=self.clip) / 5.0
        out = a.clone()
        for i in range(4):
            j = 4 * i + 3
            out[:, j] = torch.minimum(a[:, j], max_a[:, i])
            if self.brake_rho < 1.0:
                out[:, j] = torch.maximum(out[:, j], min_a[:, i])
        return out


def frame_major_to_term_major(obs: torch.Tensor) -> torch.Tensor:
    b = obs.shape[0]
    frames = obs.reshape(b, C.HISTORY_LEN, C.ONE_STEP_OBS)
    out, start = [], 0
    for d in DeployPolicy.TERM_DIMS:
        out.append(frames[:, :, start:start + d].reshape(b, -1))
        start += d
    return torch.cat(out, dim=-1)


def export_policy(ac: ActorCritic, path: str | Path) -> None:
    pol = DeployPolicy(copy.deepcopy(ac).cpu()).eval()
    with torch.no_grad():
        scripted = torch.jit.script(pol)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    scripted.save(str(path))
