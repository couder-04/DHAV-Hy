"""RMA6 vectorized action term: 16 residuals -> 12 leg positions + 4 wheel speeds."""
from __future__ import annotations
from dataclasses import dataclass
import math
import torch
from mjlab.managers.action_manager import ActionTerm, ActionTermCfg

LEGS = ("FL", "FR", "RL", "RR")
FOOT_Y = 0.19761966
FOOT_X = (0.00560874, 0.00560874, -0.08416302, -0.08416302)
OFFSETS_TROT = torch.tensor([0.0, math.pi, math.pi, 0.0])
OFFSETS_GALLOP = torch.tensor([0.0, math.pi / 2, math.pi, 1.5 * math.pi])
Q_LO = torch.tensor([-0.8378, -1.7169, -2.80] * 4)
Q_HI = torch.tensor([0.8378, 2.5758, -0.86] * 4)
QD = torch.tensor([19.0315, 19.0315, 9.51575] * 4)
R = 0.086
W_CAP = 32.0  # below 36: audit shows >80% torque gate violated near the cap
G = 9.81


@dataclass(kw_only=True)
class RMA6ActionCfg(ActionTermCfg):
    leg_joint_names: tuple = tuple(f"{l}_{j}_joint" for l in LEGS for j in ("hip", "thigh", "calf"))
    wheel_joint_names: tuple = tuple(f"{l}_wheel_joint" for l in LEGS)
    command_name: str = "twist"
    dt: float = 0.02
    nominal_height: float = 0.44049

    def build(self, env) -> "RMA6Action":
        return RMA6Action(self, env)


class RMA6Action(ActionTerm):
    cfg: RMA6ActionCfg

    def __init__(self, cfg: RMA6ActionCfg, env):
        super().__init__(cfg, env)
        self._leg_ids, self._leg_names = self._entity.find_joints(cfg.leg_joint_names, preserve_order=True)
        self._wheel_ids, self._wheel_names = self._entity.find_joints(cfg.wheel_joint_names, preserve_order=True)
        self._leg_ids = torch.tensor(self._leg_ids, device=self.device, dtype=torch.long)
        self._wheel_ids = torch.tensor(self._wheel_ids, device=self.device, dtype=torch.long)
        self._phase = torch.zeros(self.num_envs, device=self.device)
        self._mode = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self._q_prev = self._entity.data.default_joint_pos[:, self._leg_ids].clone()
        self._w_prev = torch.zeros(self.num_envs, 4, device=self.device)
        self._raw = torch.zeros(self.num_envs, 16, device=self.device)
        self._applied = torch.zeros(self.num_envs, 16, device=self.device)
        self._f_used = torch.full((self.num_envs,), 1.5, device=self.device)
        self._duty_used = torch.full((self.num_envs,), 0.55, device=self.device)
        self._hsw_used = torch.full((self.num_envs,), 0.06, device=self.device)
        self._gallop_used = torch.zeros(self.num_envs, device=self.device)
        self.ovr = {}  # optional per-env gait overrides (gait lab): f, duty, hsw, dxs, gallop, gate
        self._lo = Q_LO.to(self.device); self._hi = Q_HI.to(self.device); self._qd = QD.to(self.device)

    @property
    def action_dim(self):
        return 16

    @property
    def raw_action(self):
        return self._raw

    def reset(self, env_ids=None):
        if env_ids is None:
            env_ids = slice(None)
        self._phase[env_ids] = 0.0
        self._mode[env_ids] = 0
        self._q_prev[env_ids] = self._entity.data.default_joint_pos[env_ids][:, self._leg_ids]
        self._w_prev[env_ids] = 0.0
        self._raw[env_ids] = 0.0

    def process_actions(self, actions):
        self._raw[:] = actions
        cmd = self._env.command_manager.get_command(self.cfg.command_name)
        vx, vy, wz = cmd[:, 0], cmd[:, 1], cmd[:, 2]
        speed = torch.maximum(vx.abs(), vy.abs())
        # Scheduler: 0 stand/roll, 1 trot, 2 gallop, 3 step.
        step_req = bool(getattr(self._env, "_rma6_step_request", False))
        cand = torch.where(speed > 4.0, 2, torch.where(speed > 2.8, 1, 0))
        cand = torch.where(torch.tensor(step_req, device=self.device), 3, cand)
        # hysteresis: don't drop gallop until below 3.8
        old = self._mode
        cand = torch.where((old == 2) & (speed >= 3.8), torch.full_like(cand, 2), cand)
        self._mode = cand
        gallop = (cand == 2).float().unsqueeze(1)
        trot = ((cand == 1) | (cand == 2) | (cand == 3)).float().unsqueeze(1)
        step = (cand == 3).float().unsqueeze(1)
        f = torch.clamp(1.5 + 0.4 * (vx - 3.0), 1.5, 4.0)
        gate = trot.squeeze(1)
        duty = torch.where(cand == 3, torch.full_like(f, 0.65), torch.full_like(f, 0.55))
        hsw = torch.where(cand == 3, torch.full_like(f, 0.15), torch.full_like(f, 0.06))
        dxs = 1.0
        if self.ovr:
            f = self.ovr.get("f", f); duty = self.ovr.get("duty", duty); hsw = self.ovr.get("hsw", hsw)
            dxs = self.ovr.get("dxs", 1.0)
            if "gallop" in self.ovr: gallop = self.ovr["gallop"].unsqueeze(1)
            if "gate" in self.ovr: gate = self.ovr["gate"]
        # residual mapping: 4 hip, 4 foot x, 4 foot z, 1 freq, 1 height, 2 wheel
        hip_res = (actions[:, 0:4] * 0.12).clamp(-0.3, 0.3)
        fx = (actions[:, 4:8] * 0.02).clamp(-0.05, 0.05)
        fz = (actions[:, 8:12] * 0.02).clamp(-0.05, 0.05)
        f = torch.clamp(f + (actions[:, 12] * 0.3).clamp(-0.8, 0.8), 1.5, 6.0)
        height = self.cfg.nominal_height + (actions[:, 13] * 0.02).clamp(-0.05, 0.05)
        wheel_res = 6.0 * torch.stack((actions[:, 14], actions[:, 14], actions[:, 15], actions[:, 15]), dim=1)
        self._f_used = f.detach(); self._duty_used = duty.detach(); self._hsw_used = hsw.detach()
        self._gallop_used = gallop.squeeze(1).detach()
        z0 = -(height - R)
        off = OFFSETS_TROT.to(self.device).unsqueeze(0) * (1.0 - gallop) + OFFSETS_GALLOP.to(self.device).unsqueeze(0) * gallop
        phase = self._phase.unsqueeze(1) + off
        phase = phase % (2 * math.pi)
        duty2 = duty.unsqueeze(1) if duty.ndim == 1 else duty
        stance = phase < 2 * math.pi * duty2
        s = torch.where(stance, phase / (2 * math.pi * duty2),
                        (phase - 2 * math.pi * duty2) / (2 * math.pi * (1 - duty2)))
        dx = dxs * (vx - W_CAP * R) * duty / f
        x_nom = torch.tensor(FOOT_X, device=self.device).unsqueeze(0)
        y_nom = torch.tensor([FOOT_Y, -FOOT_Y, FOOT_Y, -FOOT_Y], device=self.device).unsqueeze(0)
        x = torch.where(stance, x_nom + gate.unsqueeze(1) * dx.unsqueeze(1) * (0.5 - s),
                        x_nom + gate.unsqueeze(1) * dx.unsqueeze(1) * (-0.5 + s)) + gate.unsqueeze(1) * fx
        z = z0.unsqueeze(1) + torch.where(stance, torch.zeros_like(s),
                                          gate.unsqueeze(1) * hsw.unsqueeze(1) * torch.sin(math.pi * s)) + gate.unsqueeze(1) * fz
        q2 = -torch.acos(torch.clamp((x*x + z*z - 0.25**2 - 0.22088353**2) /
                                     (2 * 0.25 * 0.22088353), -1.0, 1.0))
        q1 = torch.atan2(-x, -z) - torch.atan2(0.22088353 * torch.sin(q2),
                                               0.25 + 0.22088353 * torch.cos(q2))
        q = torch.stack((hip_res, q1, q2), dim=2).reshape(self.num_envs, 12)
        q = torch.maximum(torch.minimum(q, self._hi - 0.02), self._lo + 0.02)
        q = torch.maximum(torch.minimum(q, self._q_prev + 0.85 * self._qd * self.cfg.dt),
                          self._q_prev - 0.85 * self._qd * self.cfg.dt)
        self._q_prev = q
        w = 1.1 * (vx.unsqueeze(1) - wz.unsqueeze(1) * y_nom) / R + wheel_res
        w = torch.where((step > 0.5) & stance, torch.zeros_like(w), w)
        w = torch.maximum(torch.minimum(w, self._w_prev + 120.0 * self.cfg.dt), self._w_prev - 120.0 * self.cfg.dt)
        w = torch.clamp(w, -W_CAP, W_CAP)
        self._w_prev = w
        self._applied = torch.cat((q, w), dim=1)
        self._phase = (self._phase + 2 * math.pi * f * self.cfg.dt) % (2 * math.pi)

    def apply_actions(self):
        self._entity.set_joint_position_target(self._applied[:, :12], joint_ids=self._leg_ids)
        self._entity.set_joint_velocity_target(self._applied[:, 12:], joint_ids=self._wheel_ids)
