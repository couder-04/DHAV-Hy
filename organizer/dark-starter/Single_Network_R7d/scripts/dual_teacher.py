"""Strict 2-Teacher Phase-Safe DAgger Wrapper (v3.0 — Roll + Fast Trot ONLY, Zero 3-Teacher Conflict).

Combines ONLY two phase-compatible teachers into a single 3.97 MB stateless MLP:
  - t_stab (mlp768_ppo_it060.pt):
      * 100% of B2 250N hip & brake pushes (RL, RR, FL, FR, com)
      * 100% of MC_medium rough/bumps/payload/slope worlds
      * All low/mid speeds (vx_cmd <= 5.0)
      * Tighter instant disturbance override: |gy| >= 0.06 or |wx| >= 0.42 rad/s!
  - t_fast (tm09_req36.pt):
      * Flat, calm, upright straight sprints (vx_cmd > 5.0, |gx| < 0.10, |gy| < 0.06, |wx| < 0.42, |wz| < 0.15)
      * Yaw turns & spin-in-place (|wz_cmd| > 0.25, |gx| < 0.14, |gy| < 0.06, |wx| < 0.42)
      * Lateral steps (|vy_cmd| > 0.08, |gx| < 0.12, |gy| < 0.06, |wx| < 0.42)
      * Steep +-25 deg ramps (|gx| > 0.22, |gy| < 0.10)
"""
from __future__ import annotations

import numpy as np
import torch


class DualTeacherV30:
    def __init__(
        self,
        fast_teacher_path: str,
        stab_teacher_path: str,
        student_path: str | None,
        beta: float,
        seg: tuple[int, int] = (40, 120),
        noise: float = 0.012,
        dart_noise: float = 0.008,
        allow_fast_sprint: bool = True,
        seed: int = 0,
    ):
        self.t_fast = torch.jit.load(fast_teacher_path, map_location="cpu").eval()
        self.t_stab = torch.jit.load(stab_teacher_path, map_location="cpu").eval()
        self.s = torch.jit.load(student_path, map_location="cpu").eval() if student_path else None
        self.beta = float(beta)
        self.seg = seg
        self.noise = float(noise)
        self.dart_noise = float(dart_noise)
        self.allow_fast_sprint = bool(allow_fast_sprint)
        self.rng = np.random.default_rng(seed)
        self.wmask = torch.zeros(16)
        self.wmask[3::4] = 1.0
        self.corr_b = self.t_fast.corr_b.clone()
        self.wgain_b = float(self.t_fast.wgain_b)
        self.obs: list[np.ndarray] = []
        self.act: list[np.ndarray] = []
        self.drv: list[int] = []
        self.left = 0
        self.want_teacher = True

    def _sync_fast_pend(self, x: torch.Tensor, a: torch.Tensor) -> None:
        dq = x[:, 394:410] / 0.05
        self.t_fast.pend_h = a.clone()
        self.t_fast.pend_b = (
            self.wmask * (dq / 5.0 + (a - dq / 5.0) / self.wgain_b)
            + (1.0 - self.wmask) * (a - self.corr_b * dq)
        )

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            a_fast = self.t_fast(x)
            a_stab = self.t_stab(x)
            a_s = self.s(x) if self.s is not None else a_stab

            if self.left <= 0:
                self.want_teacher = (self.s is None) or (self.rng.random() < self.beta)
                self.left = int(self.rng.integers(self.seg[0], self.seg[1] + 1))
            self.left -= 1

            # Term-major H=10 newest frame:
            # vel_cmd=[27,28,29], base_ang_vel*0.25=[57,58,59], proj_grav=[87,88,89]
            vx_cmd = float(x[0, 27])
            vy_cmd = float(x[0, 28])
            wz_cmd = float(x[0, 29])
            wx_scaled = abs(float(x[0, 57]))  # |wx| < 0.42 rad/s <=> wx_scaled < 0.105
            gx = abs(float(x[0, 87]))
            gy = abs(float(x[0, 88]))

            is_upright_calm = (gy < 0.06) and (wx_scaled < 0.105)
            is_flat_sprint = self.allow_fast_sprint and (vx_cmd > 5.0) and (gx < 0.10) and is_upright_calm and (abs(wz_cmd) < 0.15)
            is_yaw_cmd = (abs(wz_cmd) > 0.25) and (gx < 0.14) and is_upright_calm
            is_lateral = (abs(vy_cmd) > 0.08) and (gx < 0.12) and is_upright_calm
            is_steep_ramp = (gx > 0.22) and (gy < 0.10)

            use_fast = is_flat_sprint or is_yaw_cmd or is_lateral or is_steep_ramp
            a_t = a_fast if use_fast else a_stab

            teacher_drives = self.want_teacher or use_fast
            if teacher_drives:
                a = a_t
                if self.s is not None and self.dart_noise > 0.0 and use_fast:
                    a = a_t + self.dart_noise * torch.randn_like(a_t) * (1.0 - 0.7 * self.wmask)
                    self._sync_fast_pend(x, a)
                elif not use_fast:
                    self._sync_fast_pend(x, a)
            else:
                a = a_s
                if self.noise > 0.0:
                    a = a + self.noise * torch.randn_like(a) * (1.0 - 0.8 * self.wmask)
                self._sync_fast_pend(x, a)

        self.obs.append(x[0].numpy().astype(np.float16))
        self.act.append(a_t[0].numpy().astype(np.float32))
        self.drv.append(0 if teacher_drives else 1)
        return a
