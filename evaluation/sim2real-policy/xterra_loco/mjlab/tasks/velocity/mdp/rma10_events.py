"""RMA10 per-step disturbances from the benchmark's dynamics factors: quadratic air drag, constant cable drag and
correlated random cable tug, all as one external force on the trunk. Parameters are redrawn each episode."""
from __future__ import annotations
import torch


class trunk_drag_cable:
    def __init__(self, cfg, env):
        self.n = env.num_envs
        z = lambda: torch.zeros(self.n, device=env.device)
        self.drag, self.cable, self.tug_std, self.tug = z(), z(), z(), torch.zeros(self.n, 2, device=env.device)

    def reset(self, env_ids=None):
        pass

    def __call__(self, env, env_ids, drag_max: float, cable_max: float, tug_max: float, tau_s: float = 0.5, asset_cfg=None):
        robot = env.scene[asset_cfg.name]
        new = env.episode_length_buf <= 1
        if new.any():
            u = lambda hi: torch.rand(int(new.sum()), device=env.device) * hi
            self.drag[new], self.cable[new], self.tug_std[new] = u(drag_max), u(cable_max), u(tug_max)
            self.tug[new] = 0.0
        v = robot.data.root_link_lin_vel_w[:, :2]
        sp = v.norm(dim=1, keepdim=True)
        a = float(torch.exp(torch.tensor(-env.step_dt / tau_s)))
        self.tug = a * self.tug + (1 - a * a) ** 0.5 * torch.randn_like(self.tug) * self.tug_std[:, None]
        f = -self.drag[:, None] * sp * v - self.cable[:, None] * v / (sp + 1e-3) * (sp > 0.05) + self.tug
        forces = torch.zeros(self.n, 1, 3, device=env.device); forces[:, 0, :2] = f
        robot.write_external_wrench_to_sim(forces, torch.zeros_like(forces), env_ids=None, body_ids=asset_cfg.body_ids)


def sample_action_lpf(env, env_ids, lpf_max: float):
    """Per-episode actuator-side low-pass coefficient (benchmark factor action_filter, 0..0.8 beyond spec)."""
    if getattr(env, "_r10_lpf", None) is None:
        env._r10_lpf = torch.zeros(env.num_envs, device=env.device)
    ids = torch.arange(env.num_envs, device=env.device) if env_ids is None else env_ids
    env._r10_lpf[ids] = torch.rand(len(ids), device=env.device) * lpf_max


class joint_pos_encoder(object):
    """Actor joint_pos observation with the benchmark's encoder effects: gear backlash (hysteresis, up to b rad),
    transmission compliance (encoder reads output + c * torque) and quantisation. Wraps the original term function."""

    def __init__(self, cfg, env):
        self.env = env
        self.base = cfg.params["base_func"]
        self.n = env.num_envs
        d = env.device
        self.b = torch.zeros(self.n, 1, device=d); self.c = torch.zeros(self.n, 1, device=d)
        self.read = None
        self.last_ep = torch.zeros(self.n, dtype=torch.long, device=d)

    def reset(self, env_ids=None):
        pass

    def __call__(self, env, base_func, asset_cfg, biased=True, backlash_max=0.01, compliance_max=0.001, quant=0.003):
        q = self.base(env, asset_cfg=asset_cfg, biased=biased)
        robot = env.scene[asset_cfg.name]
        new = env.episode_length_buf <= 1
        if self.read is None or self.read.shape != q.shape:
            self.read = q.clone()
        if new.any():
            k = int(new.sum())
            self.b[new] = torch.rand(k, 1, device=env.device) * backlash_max
            self.c[new] = torch.rand(k, 1, device=env.device) * compliance_max
            self.read[new] = q[new]
        tau = robot.data.qfrc_actuator[:, -q.shape[1]:]
        x = q + self.c * tau * (q != 0).float()       # wheel entries are exactly 0 and stay 0
        lo, hi = x - 0.5 * self.b, x + 0.5 * self.b
        self.read = torch.minimum(torch.maximum(self.read, lo), hi)
        out = self.read
        if quant > 0:
            out = torch.round(out / quant) * quant
        return out
