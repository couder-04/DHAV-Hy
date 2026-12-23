"""Stair router: wraps ANY inner policy (360 -> 16, stateful) with the stair logic of the earlier composite.

Port of section 3 (stair detector) and the blend of the earlier composite builder. The inner policy runs every step
(it is stateful); with stair mode and low-speed routing off the output IS the inner output (no arithmetic on it).

Substitutions for signals the inner policy does not expose (see build_stairs.py header and the report):
  v_hat (estimator speed)  -> v_est: stance-leg kinematic speed (wheel rim speed minus foot x-velocity, mean of the 2 lowest
                              wheels, EMA 0.03).  The inner low gear does not roll its wheels, so plain rim speed is useless.
  sprint weight / post-sprint -> command gate: stair detection only while the stick vx_u < cmd_gate
  lateral weight            -> stick: strafe / turn-in-place command counts as lateral
  payload estimate          -> dropped (no_payload = True)
  heading-hold psi          -> integrated from gyro + gravity vs the stick turn command, as before (also used to steer s8)
"""
from __future__ import annotations

import torch
from torch import nn


class StairCleanWrap(nn.Module):
    """6-frame wrapper for the s8 stair specialist with non-negative passive damping compensation (as in the old builder)."""

    def __init__(self, inner: nn.Module, kd_s: torch.Tensor, kd_f: torch.Tensor, kp: torch.Tensor, scale: torch.Tensor):
        super().__init__()
        self.inner = inner
        self.register_buffer("cmd_hist", torch.zeros(6, 3))
        self.register_buffer("act_hist", torch.zeros(6, 16))
        self.register_buffer("primed", torch.zeros(1))
        leg = torch.tensor([i % 4 != 3 for i in range(16)], dtype=torch.bool)
        self.register_buffer("leg", leg)
        g = torch.zeros(16)
        g[leg] = ((kd_s[leg] - kd_f[leg]) / (kp[leg] * scale[leg])).clamp(min=0.0)
        self.register_buffer("g", g)
        r = torch.ones(16)
        r[~leg] = kd_s[~leg] / kd_f[~leg]
        self.register_buffer("r", r)

    @torch.jit.export
    def reset(self) -> None:
        self.cmd_hist.zero_()
        self.act_hist.zero_()
        self.primed.zero_()

    def forward(self, obs: torch.Tensor, cmd: torch.Tensor) -> torch.Tensor:
        if self.primed[0] < 0.5:
            self.cmd_hist.copy_(cmd.reshape(1, 3).expand(6, 3))
            self.primed.fill_(1.0)
        else:
            self.cmd_hist.copy_(torch.cat((self.cmd_hist[1:], cmd.reshape(1, 3)), dim=0))
        x = obs.reshape(1, 360).clone()
        x[0, 0:18] = self.cmd_hist.reshape(-1)
        x[0, 246:342] = self.act_hist.reshape(-1)
        a = self.inner(x).reshape(-1)
        self.act_hist.copy_(torch.cat((self.act_hist[1:], a.reshape(1, 16)), dim=0))
        dq = x[0, 150:246].reshape(6, 16)[5] / 0.05
        vt = torch.clamp(5.0 * a, -45.0, 45.0)
        a_leg = a - self.g * dq
        a_wh = (dq + self.r * (vt - dq)) / 5.0
        return torch.where(self.leg, a_leg, a_wh).unsqueeze(0)


class StairRouter(nn.Module):
    def __init__(self, base: nn.Module, stair: StairCleanWrap, default_q: torch.Tensor,
                 low_max: float = 2.4, cmd_gate: float = 3.5, use_blocked: bool = True, use_head: bool = True,
                 use_fk: bool = True, blocked_steps: float = 60.0, v_blocked: float = 0.25,
                 fk_need: float = 10.0, fk_need_after: float = 5.0, fast_recent_s: float = 0.0,
                 fast_settle_s: float = 2.0, fast_v: float = 3.5, settle_v_est: float = 2.0):
        super().__init__()
        self.base = base
        self.stair = stair
        self.low_max = float(low_max)          # route |vx| in [0.15, low_max] to s8 (0 = off)
        self.cmd_gate = float(cmd_gate)        # stair detection only while stick vx < cmd_gate
        self.use_blocked = bool(use_blocked)
        self.use_head = bool(use_head)
        self.use_fk = bool(use_fk)
        self.blocked_steps = float(blocked_steps)
        self.v_blocked = float(v_blocked)
        self.fk_need = float(fk_need)
        self.fk_need_after = float(fk_need_after)
        # coming down from speed: no low-speed routing until the stick has sat in the walking band for fast_settle_s
        # and the speed estimate is below settle_v_est (0 = off = faithful port)
        self.fast_recent_n = float(fast_recent_s) / 0.02
        self.fast_settle_n = float(fast_settle_s) / 0.02
        self.fast_v = float(fast_v)
        self.settle_v_est = float(settle_v_est)
        self.register_buffer("since_fast", torch.tensor([1e6]))
        self.register_buffer("walk_t", torch.zeros(1))
        self.register_buffer("q0", default_q.clone())
        self.register_buffer("hip", torch.tensor([[0.2235, 0.0535, 0.0], [0.2235, -0.0535, 0.0],
                                                   [-0.2235, 0.0535, 0.0], [-0.2235, -0.0535, 0.0]]))
        self.register_buffer("side", torch.tensor([1.0, -1.0, 1.0, -1.0]))
        # stair state
        self.register_buffer("st_mode", torch.zeros(1))
        self.register_buffer("w_st", torch.zeros(1))
        self.register_buffer("w_sp", torch.zeros(1))     # constant 0: read by the driver HUD only
        self.register_buffer("w_lat", torch.zeros(1))    # constant 0
        self.register_buffer("c_up", torch.zeros(1))
        self.register_buffer("c_flat", torch.zeros(1))
        self.register_buffer("since_exit", torch.tensor([1e6]))
        self.register_buffer("blk", torch.zeros(1))
        self.register_buffer("head_bad", torch.zeros(1))
        self.register_buffer("st_t", torch.zeros(1))
        self.register_buffer("psi", torch.zeros(1))
        self.register_buffer("psi_i", torch.zeros(1))
        self.register_buffer("move_t", torch.zeros(1))
        self.register_buffer("v_f", torch.zeros(1))
        self.register_buffer("primed", torch.zeros(1))
        # own-action memory for clean hand-over of the inner policy
        self.register_buffer("base_last", torch.zeros(6, 16))
        self.register_buffer("base_foreign", torch.zeros(6))
        self.register_buffer("dbg", torch.zeros(32))

    @torch.jit.export
    def reset(self) -> None:
        self.base.reset()
        self.stair.reset()
        self._reset_local()

    def _reset_local(self) -> None:
        self.since_fast.fill_(1e6)
        self.walk_t.zero_()
        self.st_mode.zero_(); self.w_st.zero_(); self.c_up.zero_(); self.c_flat.zero_()
        self.since_exit.fill_(1e6); self.blk.zero_(); self.head_bad.zero_(); self.st_t.zero_()
        self.psi.zero_(); self.psi_i.zero_(); self.move_t.zero_(); self.v_f.zero_(); self.primed.zero_()
        self.base_last.zero_(); self.base_foreign.zero_(); self.dbg.zero_()

    def _wheel_heights(self, q: torch.Tensor, g: torch.Tensor) -> torch.Tensor:
        qq = q.reshape(4, 4)
        ch, sh = torch.cos(qq[:, 0]), torch.sin(qq[:, 0])
        a1 = qq[:, 1]
        a2 = qq[:, 1] + qq[:, 2]
        yl = self.side * (0.0982 + 0.046)
        xl = -0.25 * torch.sin(a1) - 0.2209 * torch.sin(a2)
        zl = -0.25 * torch.cos(a1) - 0.2209 * torch.cos(a2)
        px = self.hip[:, 0] + xl
        py = self.hip[:, 1] + ch * yl - sh * zl
        pz = self.hip[:, 2] + sh * yl + ch * zl
        return -(px * g[0] + py * g[1] + pz * g[2])

    def _foot_dx(self, q: torch.Tensor, dq: torch.Tensor) -> torch.Tensor:
        qq = q.reshape(4, 4)
        dd = dq.reshape(4, 4)
        a1 = qq[:, 1]
        a2 = qq[:, 1] + qq[:, 2]
        return -0.25 * torch.cos(a1) * dd[:, 1] - 0.2209 * torch.cos(a2) * (dd[:, 1] + dd[:, 2])

    def _stance_speed(self, q: torch.Tensor, dq: torch.Tensor) -> torch.Tensor:
        """Body forward speed from each leg assuming that wheel is on the ground: r*dq_wheel - d(foot x)/dt (body frame)."""
        qq = q.reshape(4, 4)
        dd = dq.reshape(4, 4)
        a1 = qq[:, 1]
        a2 = qq[:, 1] + qq[:, 2]
        dpx = -0.25 * torch.cos(a1) * dd[:, 1] - 0.2209 * torch.cos(a2) * (dd[:, 1] + dd[:, 2])
        return 0.086 * dd[:, 3] - dpx

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        x = obs.reshape(-1)
        cmd_raw = x[15:18]
        ang_w = 4.0 * x[33:36]
        g = x[51:54]
        q_rel = x[134:150]
        dq = x[230:246] / 0.05
        last_act = x[326:342]

        if bool(last_act.abs().max() < 1e-6):
            self.stair.reset()
            self._reset_local()

        vx_u = float(cmd_raw[0])
        vy_u = float(cmd_raw[1])
        wz_u = float(cmd_raw[2])
        if abs(wz_u) < 0.05:
            wz_u = 0.0

        # --- measured speed substitute: stance-leg kinematics of the two lowest wheels, EMA 0.03 (about 1.7 s)
        e = self._stance_speed(q_rel + self.q0, dq)
        z0 = self._wheel_heights(q_rel + self.q0, g)
        low2 = torch.argsort(z0)[:2]
        v_med = float(e[low2].mean())
        if self.primed[0] < 0.5:
            self.v_f.fill_(v_med)
            self.primed.fill_(1.0)
        else:
            self.v_f.mul_(0.97).add_(0.03 * v_med)
        v_est = float(self.v_f[0])

        # --- heading error psi (integrated gyro world yaw rate minus stick turn), as in the old heading hold
        if abs(vx_u) > 0.15 or abs(vy_u) > 0.10:
            self.move_t.fill_(150.0)
        elif bool(self.move_t[0] > 0.0):
            self.move_t.sub_(1.0)
        wz_eff = wz_u
        if bool(self.move_t[0] > 0.0) and (abs(vx_u) >= 0.15 or wz_u == 0.0):
            rate = -(ang_w[1] * g[1] + ang_w[2] * g[2]) / torch.clamp(g[1] * g[1] + g[2] * g[2], min=0.25)
            self.psi.copy_(torch.clamp(self.psi + (rate - wz_u) * 0.02, -0.3, 0.3))
            if (abs(vx_u) < 0.5 and abs(vy_u) < 0.1) or wz_u != 0.0:
                self.psi_i.zero_()
            else:
                self.psi_i.copy_(torch.clamp(self.psi_i + self.psi * 0.02, -0.5, 0.5))
            lim = 0.50 if abs(vx_u) >= 0.5 else max(0.12, abs(wz_u))
            wz_eff = float(torch.clamp(wz_u - 3.0 * self.psi - 1.0 * self.psi_i, -lim, lim)[0])
        else:
            self.psi.zero_()
            self.psi_i.zero_()
        wz_lim = min(0.5, max(0.15, 1.2 / max(v_est, 1.0)))
        wz_eff = max(-wz_lim, min(wz_lim, wz_eff))
        cmd = torch.tensor([vx_u, vy_u, wz_eff], dtype=obs.dtype)

        in_st = bool(self.w_st[0] > 0.0) or bool(self.st_mode[0] > 0.5)

        # --- inner policy, every step. While the stair net drives it sees the clamped stair command and its own actions.
        if in_st or bool(self.base_foreign.max() > 0.5):
            xb = obs.reshape(1, 360).clone()
            if in_st:
                scmd_b = torch.stack((torch.clamp(cmd[0], -0.6, 1.2), torch.clamp(cmd[1], -0.3, 0.3),
                                      torch.clamp(cmd[2], -0.8, 0.8)))
                xb[0, 0:18] = scmd_b.reshape(1, 3).expand(6, 3).reshape(-1)
            la_b = xb[0, 246:342].reshape(6, 16)
            mb = (self.base_foreign > 0.5).unsqueeze(1)
            xb[0, 246:342] = torch.where(mb, self.base_last, la_b).reshape(-1)
            a_base = self.base(xb.reshape(obs.shape))
        else:
            a_base = self.base(obs)
        self.base_last.copy_(torch.cat((self.base_last[1:], a_base.reshape(1, 16)), dim=0))

        # --- stair detector (FK wheel heights)
        z = self._wheel_heights(q_rel + self.q0, g)
        d_fr = torch.minimum(z[0], z[1]) - torch.minimum(z[2], z[3])
        d_lr = torch.minimum(z[0], z[2]) - torch.minimum(z[1], z[3])
        tilt_cos = -g[2] / torch.clamp(g.norm(), min=1e-6)
        strafe = (abs(vx_u) < 0.8 and abs(vy_u) > 0.15) or (abs(vx_u) < 0.15 and abs(wz_u) > 0.15)
        base_on = bool(self.w_st[0] < 0.05) and (not strafe)
        can_stair = vx_u < self.cmd_gate
        up = self.use_fk and can_stair and bool(d_fr.abs() > 0.07) and (vx_u > 0.3)
        if up:
            self.c_up.add_(1.0)
        else:
            self.c_up.zero_()
        blocked = self.use_blocked and base_on and can_stair and (vx_u > 0.3) and (v_est < self.v_blocked)
        if blocked:
            self.blk.add_(1.0)
        else:
            self.blk.zero_()
        lost = self.use_head and base_on and can_stair and (vx_u > 0.3) and bool(self.psi[0].abs() >= 0.29) and (abs(wz_u) >= 0.3) \
            and bool(tilt_cos > 0.985)
        if lost:
            self.head_bad.add_(1.0)
        else:
            self.head_bad.zero_()
        flat = bool(d_fr.abs() < 0.03) and bool(d_lr.abs() < 0.03) and bool(tilt_cos > 0.9945)
        if flat:
            self.c_flat.add_(1.0)
        else:
            self.c_flat.zero_()
        if self.st_mode[0] < 0.5:
            self.since_exit.add_(1.0)
            need = self.fk_need_after if bool(self.since_exit[0] < 150.0) else self.fk_need
            if bool(self.c_up[0] >= need) or bool(self.blk[0] >= self.blocked_steps) or bool(self.head_bad[0] >= 50.0):
                self.st_mode.fill_(1.0)
                self.c_flat.zero_()
                self.st_t.zero_()
                self.blk.zero_()
                self.head_bad.zero_()
        else:
            self.st_t.add_(1.0)
            if bool(self.c_flat[0] >= 100.0) and bool(self.st_t[0] >= 75.0):
                self.st_mode.fill_(0.0)
                self.since_exit.zero_()
                self.c_up.zero_()
        low_speed_walk = (self.low_max > 0.0) and (abs(vx_u) >= 0.15) and (abs(vx_u) <= self.low_max) \
            and (abs(vy_u) <= 0.15) and (not strafe)
        if abs(vx_u) > self.fast_v:
            self.since_fast.zero_()
        else:
            self.since_fast.add_(1.0)
        if abs(vx_u) <= self.low_max:
            self.walk_t.add_(1.0)
        else:
            self.walk_t.zero_()
        if self.fast_recent_n > 0.0 and bool(self.since_fast[0] < self.fast_recent_n + self.walk_t[0]) \
                and bool(self.w_st[0] < 0.05):
            settled = bool(self.walk_t[0] >= self.fast_settle_n) and (v_est < self.settle_v_est)
            low_speed_walk = low_speed_walk and settled
        s8_target = torch.ones(1) if (bool(self.st_mode[0] > 0.5) or low_speed_walk) else torch.zeros(1)
        self.w_st.copy_(torch.clamp(self.w_st + torch.clamp(s8_target - self.w_st, -0.2, 0.2), 0.0, 1.0))

        self.dbg[0:16] = torch.stack((torch.tensor(v_est), torch.tensor(v_med), torch.tensor(0.086 * float(dq.reshape(4, 4)[:, 3].abs().mean())),
                                    d_fr, d_lr, self.c_up[0], self.blk[0], self.head_bad[0], self.psi[0], self.st_mode[0],
                                    self.w_st[0], torch.tensor(1.0 if low_speed_walk else 0.0), tilt_cos,
                                    torch.tensor(0.0), torch.tensor(0.0), torch.tensor(0.0)))
        self.dbg[16:20] = self._foot_dx(q_rel + self.q0, dq)
        self.dbg[20:24] = 0.086 * dq.reshape(4, 4)[:, 3]
        self.dbg[24:28] = z
        self.dbg[28:32] = torch.stack((ang_w[0], ang_w[1], ang_w[2], g[0]))

        a_out = a_base
        run_stair = bool(s8_target[0] > 0.5) or bool(self.w_st[0] > 0.0)
        if run_stair:
            vx_hi = 1.2 if bool(self.st_mode[0] > 0.5) else 1.5
            scmd = torch.stack((torch.clamp(cmd[0], -0.6, vx_hi), torch.clamp(cmd[1], -0.3, 0.3),
                                torch.clamp(cmd[2], -0.8, 0.8)))
            a_stair = self.stair(obs, scmd).reshape(a_base.shape)
            a_out = (1.0 - self.w_st) * a_base + self.w_st * a_stair
        foreign = (self.w_st > 0.05).float()
        self.base_foreign.copy_(torch.cat((self.base_foreign[1:], foreign), dim=0))
        return a_out
