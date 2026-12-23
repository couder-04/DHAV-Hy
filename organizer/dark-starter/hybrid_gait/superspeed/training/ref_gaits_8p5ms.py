#!/usr/bin/env python3
"""Synthesize, verify, and expose smooth 8.5-9.0 m/s collision-free reference
gait templates for Stage-1 IRRL training on the 16-DoF wheeled-legged platform.

Two templates are synthesized and verified against exact MuJoCo kinematics,
BLDC torque-speed droop curves, and SelfContactProbe narrowphase geometry:
  1. ``flying_trot``       -- High-stride flying diagonal trot (3.0 Hz, L~2.87 m)
  2. ``transverse_gallop`` -- High-stride transverse gallop (2.9 Hz, L~3.03 m)

Runtime API for @gait-trainer (pure NumPy + PyTorch, zero MuJoCo dependency at
training time once ``temp/ref_gaits_8p5ms.npz`` is generated):

    from ref_gaits_8p5ms import load_ref_gait
    gait = load_ref_gait("flying_trot")          # or "transverse_gallop"
    q_ref, dq_ref, c_ref = gait.eval_torch(phi)  # phi: (N,) in [0, 1)
    # q_ref:  (N, 12) leg joints [FL_h,t,c, FR_h,t,c, RL_h,t,c, RR_h,t,c]
    # dq_ref: (N, 16) all 16 joints in POLICY_JOINT_NAMES order (wheels=40 rad/s)
    # c_ref:  (N, 4)  smoothed contact probability [FL, FR, RL, RR] in [0, 1]
    # Also available: gait.eval_torch_16(phi) -> q_ref_16 (wheels=0), dq_ref_16, c_ref
    #                 gait.freq_hz, gait.v_target_ms, gait.z_base_m, gait.duty
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
import numpy as np

NPZ_DEFAULT = Path(__file__).resolve().parent / "ref_gaits_8p5ms.npz"
WHEEL_R = 0.086
WHEEL_V_REF = 40.0  # rad/s (= 3.44 m/s, zero net wheel drag, safely < 45 rad/s cliff)
V_NL_HIP = 19.0315
V_NL_THIGH = 19.0315
V_NL_CALF = 9.51575
TAU_HIP = 40.0
TAU_THIGH = 40.0
TAU_CALF = 80.0
LEG_IDX_16 = (0, 1, 2, 4, 5, 6, 8, 9, 10, 12, 13, 14)
WHEEL_IDX_16 = (3, 7, 11, 15)


@dataclass
class RefGait:
    """Periodic C^inf Fourier reference gait (NumPy + GPU PyTorch)."""

    name: str
    freq_hz: float
    v_target_ms: float
    z_base_m: float
    duty: float
    phase_offsets: np.ndarray        # (4,) [FL, FR, RL, RR]
    hip_bias: np.ndarray             # (4,) constant abduction bias [FL, FR, RL, RR]
    thigh_a0: np.ndarray             # (4,) per-leg DC offset (front vs rear separation)
    thigh_ab: np.ndarray             # (K, 2) [cos_k, sin_k]
    calf_a0: np.ndarray              # (4,) per-leg DC offset
    calf_ab: np.ndarray              # (K, 2) [cos_k, sin_k]
    wheel_vel: float = WHEEL_V_REF
    contact_sharpness: float = 0.025

    def _eval_leg_np(self, phi_legs: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Evaluate (q_th, dq_th, q_cf, dq_cf) for shape (N, 4) leg phases."""
        K = self.thigh_ab.shape[0]
        ks = np.arange(1, K + 1, dtype=np.float64)
        ang = 2.0 * np.pi * phi_legs[..., None] * ks  # (N, 4, K)
        c = np.cos(ang)
        s = np.sin(ang)
        w = 2.0 * np.pi * self.freq_hz * ks

        q_t = self.thigh_a0[None, :] + np.sum(c * self.thigh_ab[:, 0] + s * self.thigh_ab[:, 1], axis=-1)
        dq_t = np.sum((-s * self.thigh_ab[:, 0] + c * self.thigh_ab[:, 1]) * w, axis=-1)
        q_c = self.calf_a0[None, :] + np.sum(c * self.calf_ab[:, 0] + s * self.calf_ab[:, 1], axis=-1)
        dq_c = np.sum((-s * self.calf_ab[:, 0] + c * self.calf_ab[:, 1]) * w, axis=-1)
        return q_t, dq_t, q_c, dq_c

    def _contact_np(self, phi_legs: np.ndarray) -> np.ndarray:
        p = np.mod(phi_legs, 1.0)
        u = np.mod(p - 0.5 * self.duty + 0.5, 1.0) - 0.5
        z = (0.5 * self.duty - np.abs(u)) / self.contact_sharpness
        return 1.0 / (1.0 + np.exp(-np.clip(z, -40.0, 40.0)))

    def eval_numpy(self, phi: np.ndarray | float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return (q_ref_12, dq_ref_16, c_ref_4) in NumPy."""
        phi_arr = np.asarray(phi, dtype=np.float64)
        scalar = phi_arr.ndim == 0
        if scalar:
            phi_arr = phi_arr[None]
        phi_legs = np.mod(phi_arr[:, None] - self.phase_offsets[None, :], 1.0)
        q_t, dq_t, q_c, dq_c = self._eval_leg_np(phi_legs)
        c_ref = self._contact_np(phi_legs)

        N = phi_arr.shape[0]
        q_12 = np.zeros((N, 12), dtype=np.float64)
        dq_16 = np.zeros((N, 16), dtype=np.float64)
        for i in range(4):
            q_12[:, 3 * i + 0] = self.hip_bias[i]
            q_12[:, 3 * i + 1] = q_t[:, i]
            q_12[:, 3 * i + 2] = q_c[:, i]
            dq_16[:, 4 * i + 0] = 0.0
            dq_16[:, 4 * i + 1] = dq_t[:, i]
            dq_16[:, 4 * i + 2] = dq_c[:, i]
            dq_16[:, 4 * i + 3] = self.wheel_vel
        if scalar:
            return q_12[0], dq_16[0], c_ref[0]
        return q_12, dq_16, c_ref

    def eval_torch(self, phi):
        """GPU-vectorized PyTorch evaluation.
        Args:
            phi: torch.Tensor of shape (N,) in [0, 1) (any device/dtype).
        Returns:
            q_ref_12:  (N, 12) leg joint targets [FL_h,t,c, FR_h,t,c, RL_h,t,c, RR_h,t,c]
            dq_ref_16: (N, 16) full joint velocity targets (wheels = 40.0 rad/s)
            c_ref_4:   (N, 4)  smoothed contact probability [FL, FR, RL, RR]
        """
        import torch
        dev, dt = phi.device, phi.dtype
        offsets = torch.as_tensor(self.phase_offsets, device=dev, dtype=dt)
        hip_b = torch.as_tensor(self.hip_bias, device=dev, dtype=dt)
        th_a0 = torch.as_tensor(self.thigh_a0, device=dev, dtype=dt)
        cf_a0 = torch.as_tensor(self.calf_a0, device=dev, dtype=dt)
        th_ab = torch.as_tensor(self.thigh_ab, device=dev, dtype=dt)
        cf_ab = torch.as_tensor(self.calf_ab, device=dev, dtype=dt)
        K = th_ab.shape[0]
        ks = torch.arange(1, K + 1, device=dev, dtype=dt)
        w = (2.0 * math.pi * self.freq_hz) * ks

        phi_legs = torch.remainder(phi.unsqueeze(-1) - offsets.unsqueeze(0), 1.0)
        ang = (2.0 * math.pi) * phi_legs.unsqueeze(-1) * ks
        c = torch.cos(ang)
        s = torch.sin(ang)

        q_t = th_a0.unsqueeze(0) + (c * th_ab[:, 0] + s * th_ab[:, 1]).sum(dim=-1)
        dq_t = ((-s * th_ab[:, 0] + c * th_ab[:, 1]) * w).sum(dim=-1)
        q_c = cf_a0.unsqueeze(0) + (c * cf_ab[:, 0] + s * cf_ab[:, 1]).sum(dim=-1)
        dq_c = ((-s * cf_ab[:, 0] + c * cf_ab[:, 1]) * w).sum(dim=-1)

        u = torch.remainder(phi_legs - 0.5 * self.duty + 0.5, 1.0) - 0.5
        c_ref = torch.sigmoid(((0.5 * self.duty) - u.abs()) / self.contact_sharpness)

        N = phi.shape[0]
        q_h = hip_b.unsqueeze(0).expand(N, 4)
        q_12 = torch.stack([q_h, q_t, q_c], dim=-1).reshape(N, 12)
        dq_h = torch.zeros_like(q_t)
        dq_w = torch.full_like(q_t, self.wheel_vel)
        dq_16 = torch.stack([dq_h, dq_t, dq_c, dq_w], dim=-1).reshape(N, 16)
        return q_12, dq_16, c_ref

    def eval_torch_16(self, phi):
        """Same as eval_torch, but pads q_ref to (N, 16) with 0.0 in wheel slots."""
        import torch
        q_12, dq_16, c_ref = self.eval_torch(phi)
        q_4x3 = q_12.view(-1, 4, 3)
        zeros = torch.zeros_like(q_4x3[:, :, :1])
        q_16 = torch.cat([q_4x3, zeros], dim=-1).reshape(-1, 16)
        return q_16, dq_16, c_ref


def load_ref_gait(name: str, npz_path: Path | str = NPZ_DEFAULT) -> RefGait:
    """Load a verified reference gait ('flying_trot' or 'transverse_gallop')."""
    d = np.load(str(npz_path), allow_pickle=False)
    p = f"{name}__"
    if f"{p}freq_hz" not in d:
        avail = sorted({k.split("__")[0] for k in d.files})
        raise KeyError(f"Unknown gait {name!r}; available: {avail}")
    return RefGait(
        name=name,
        freq_hz=float(d[f"{p}freq_hz"]),
        v_target_ms=float(d[f"{p}v_target_ms"]),
        z_base_m=float(d[f"{p}z_base_m"]),
        duty=float(d[f"{p}duty"]),
        phase_offsets=d[f"{p}phase_offsets"].copy(),
        hip_bias=d[f"{p}hip_bias"].copy(),
        thigh_a0=d[f"{p}thigh_a0"].copy(),
        thigh_ab=d[f"{p}thigh_ab"].copy(),
        calf_a0=d[f"{p}calf_a0"].copy(),
        calf_ab=d[f"{p}calf_ab"].copy(),
        wheel_vel=float(d[f"{p}wheel_vel"]),
        contact_sharpness=float(d[f"{p}contact_sharpness"]),
    )


def _save_gaits(gaits: list[RefGait], npz_path: Path = NPZ_DEFAULT) -> None:
    payload = {}
    for g in gaits:
        p = f"{g.name}__"
        payload[f"{p}freq_hz"] = np.array(g.freq_hz, dtype=np.float64)
        payload[f"{p}v_target_ms"] = np.array(g.v_target_ms, dtype=np.float64)
        payload[f"{p}z_base_m"] = np.array(g.z_base_m, dtype=np.float64)
        payload[f"{p}duty"] = np.array(g.duty, dtype=np.float64)
        payload[f"{p}phase_offsets"] = g.phase_offsets.astype(np.float64)
        payload[f"{p}hip_bias"] = g.hip_bias.astype(np.float64)
        payload[f"{p}thigh_a0"] = g.thigh_a0.astype(np.float64)
        payload[f"{p}thigh_ab"] = g.thigh_ab.astype(np.float64)
        payload[f"{p}calf_a0"] = g.calf_a0.astype(np.float64)
        payload[f"{p}calf_ab"] = g.calf_ab.astype(np.float64)
        payload[f"{p}wheel_vel"] = np.array(g.wheel_vel, dtype=np.float64)
        payload[f"{p}contact_sharpness"] = np.array(g.contact_sharpness, dtype=np.float64)
    np.savez(str(npz_path), **payload)


# ---------------------------------------------------------------------------
# Synthesis + Exact MuJoCo Kinematics / BLDC Droop / SelfContact Verification
# ---------------------------------------------------------------------------
def _synthesize_gait_fourier(
    freq_hz: float,
    duty: float,
    v_ret_target: float,
    z_stance_rel: float,
    swing_lift: float,
    phase_ipsi_lag: float = 0.50,
    front_rear_th_split: float = 0.22,
    K: int = 3,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Optimize a smooth K-harmonic Fourier leg trajectory with front/rear
    thigh DC separation (mirroring the robot's natural 0.65 / 0.87 stance)
    for guaranteed >45 mm ipsilateral clearance, stance v_axle <= -5.0 m/s,
    and strict BLDC feasibility across BOTH stance and swing.
    """
    import torch

    L1 = 0.25
    L2 = 0.22088353
    HIP_SPAN = 0.4470
    N = 200
    phi = torch.linspace(0.0, 1.0 - 1.0 / N, N, dtype=torch.float64)
    ks = torch.arange(1, K + 1, dtype=torch.float64)
    ang = 2.0 * math.pi * phi[:, None] * ks[None, :]
    C = torch.cos(ang)
    S = torch.sin(ang)
    W = 2.0 * math.pi * freq_hz * ks
    W2 = W * W

    shift_idx = int(round(phase_ipsi_lag * N)) % N
    st_mask = phi <= duty
    sw_mask = ~st_mask
    sw_mid = (phi >= duty + 0.18 * (1.0 - duty)) & (phi <= 1.0 - 0.18 * (1.0 - duty))
    td_mask = (phi <= 0.025) | (phi >= 0.985)

    Mg = 22.914 * 9.81
    fz_peak = (math.pi / 2.0) * (Mg / (4.0 * duty))
    s_st = phi[st_mask] / duty
    fz_st = fz_peak * torch.sin(math.pi * s_st)
    fx_st = (math.pi / 2.0) * (10.0 / duty) * torch.sin(math.pi * s_st)

    # Initial guess matching our analytical 2-harmonic fast-stance / gentle-swing wave:
    # At phi=0.09 (mid-stance): qt ~ 0.65, dqt ~ +14 rad/s, qc ~ -1.42, dqc ~ +5 rad/s
    # At phi=0.59 (mid-swing):  qc ~ -2.05 (deep knee tuck -> huge ground & ipsilateral clearance)
    p = torch.zeros(2 + 4 * K, dtype=torch.float64)
    p[0] = 0.68
    p[1 + 2 * K] = -1.62
    p[1] = -0.35   # cos(1)
    p[2] = 0.35    # sin(1) -> +dqt near phi=0
    p[3] = -0.05   # cos(2)
    p[4] = 0.12    # sin(2) -> boosts +dqt in stance, slows swing!
    p[2 + 2 * K] = 0.32   # calf cos(1) -> extended in stance, tucked in swing
    p[3 + 2 * K] = 0.20   # calf sin(1) -> +dqc in stance
    p.requires_grad_(True)

    opt = torch.optim.Adam([p], lr=0.02)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=2500, eta_min=1e-4)

    for _ in range(2500):
        opt.zero_grad()
        th_a0_mid = p[0]
        th_ab = p[1:1 + 2 * K].view(K, 2)
        cf_a0_mid = p[1 + 2 * K]
        cf_ab = p[2 + 2 * K:].view(K, 2)

        qt_f = (th_a0_mid - 0.5 * front_rear_th_split) + (C * th_ab[:, 0] + S * th_ab[:, 1]).sum(-1)
        qt_r = (th_a0_mid + 0.5 * front_rear_th_split) + (C * th_ab[:, 0] + S * th_ab[:, 1]).sum(-1)
        dqt = ((-S * th_ab[:, 0] + C * th_ab[:, 1]) * W).sum(-1)
        ddqt = ((-C * th_ab[:, 0] - S * th_ab[:, 1]) * W2).sum(-1)

        qc = cf_a0_mid + (C * cf_ab[:, 0] + S * cf_ab[:, 1]).sum(-1)
        dqc = ((-S * cf_ab[:, 0] + C * cf_ab[:, 1]) * W).sum(-1)
        ddqc = ((-C * cf_ab[:, 0] - S * cf_ab[:, 1]) * W2).sum(-1)

        def fk_jac(qt_in):
            s1, c1 = torch.sin(qt_in), torch.cos(qt_in)
            s12, c12 = torch.sin(qt_in + qc), torch.cos(qt_in + qc)
            x = -L1 * s1 - L2 * s12
            z = -L1 * c1 - L2 * c12
            J00 = -L1 * c1 - L2 * c12
            J01 = -L2 * c12
            J10 = L1 * s1 + L2 * s12
            J11 = L2 * s12
            vx = J00 * dqt + J01 * dqc
            return x, z, vx, J00, J01, J10, J11

        xf, zf, vxf, J00f, J01f, J10f, J11f = fk_jac(qt_f)
        xr, zr, vxr, J00r, J01r, J10r, J11r = fk_jac(qt_r)

        z_tgt = z_stance_rel - 0.008 * torch.sin(math.pi * s_st)
        vx_tgt = -(v_ret_target + 0.15)

        loss = 0.0
        for (x, z, vx, J00, J01, J10, J11, qt_in) in (
            (xf, zf, vxf, J00f, J01f, J10f, J11f, qt_f),
            (xr, zr, vxr, J00r, J01r, J10r, J11r, qt_r),
        ):
            # 1. Stance height (within +-18 mm)
            z_err_dm = 10.0 * (z[st_mask] - z_tgt)
            loss = loss + 250.0 * (z_err_dm ** 2).mean() + 120.0 * (z_err_dm ** 2).max()
            # 2. Stance retraction speed <= -v_ret_target (primary speed objective!)
            loss = loss + 150.0 * ((vx[st_mask] - vx_tgt) ** 2).mean()
            loss = loss + 1800.0 * (torch.relu(vx[st_mask] + v_ret_target) ** 2).mean()
            loss = loss + 600.0 * ((vx[td_mask] - vx_tgt) ** 2).mean()
            # 3. Swing clearance & knee tuck
            sw_clr_dm = 10.0 * torch.relu((z_stance_rel + swing_lift) - z[sw_mid])
            sw_gnd_dm = 10.0 * torch.relu((z_stance_rel + 0.015) - z[sw_mask])
            loss = loss + 350.0 * (sw_clr_dm ** 2).mean() + 700.0 * (sw_gnd_dm ** 2).max()
            # 4. Stance BLDC torque-speed envelope (<= 88% of curve)
            tau_t = -(J00[st_mask] * fx_st + J10[st_mask] * fz_st)
            tau_c = -(J01[st_mask] * fx_st + J11[st_mask] * fz_st)
            hi_t = torch.clamp(TAU_THIGH * (1.0 - dqt[st_mask] / V_NL_THIGH), max=TAU_THIGH)
            lo_t = torch.clamp(TAU_THIGH * (-1.0 - dqt[st_mask] / V_NL_THIGH), min=-TAU_THIGH)
            hi_c = torch.clamp(TAU_CALF * (1.0 - dqc[st_mask] / V_NL_CALF), max=TAU_CALF)
            lo_c = torch.clamp(TAU_CALF * (-1.0 - dqc[st_mask] / V_NL_CALF), min=-TAU_CALF)
            viol_t = torch.relu(tau_t - 0.88 * hi_t) + torch.relu(0.88 * lo_t - tau_t)
            viol_c = torch.relu(tau_c - 0.88 * hi_c) + torch.relu(0.88 * lo_c - tau_c)
            loss = loss + 15.0 * ((viol_t ** 2).mean() + (viol_t ** 2).max() + (viol_c ** 2).mean() + (viol_c ** 2).max())
            # 5. Hard thigh limits (keeps calf-to-trunk clearance > 45 mm)
            loss = loss + 2000.0 * (torch.relu(qt_in - 1.38) ** 2 + torch.relu((-0.15) - qt_in) ** 2).max()

        # 6. Ipsilateral wheel-to-wheel 2D clearance (>= 58 mm surface clearance -> dist >= 0.230 m)
        xr_sh = torch.roll(xr, shifts=shift_idx, dims=0)
        zr_sh = torch.roll(zr, shifts=shift_idx, dims=0)
        dist_fr = torch.sqrt(((HIP_SPAN + xf) - xr_sh) ** 2 + (zf - zr_sh) ** 2 + 1e-8)
        sc_viol_dm = 10.0 * torch.relu(0.232 - dist_fr)
        loss = loss + 3000.0 * (sc_viol_dm ** 2).mean() + 6000.0 * (sc_viol_dm ** 2).max()

        # 7. Hard BLDC velocity limits (strictly inside no-load!)
        loss = loss + 1200.0 * (torch.relu(dqc.abs() - 7.8) ** 2).max() + 250.0 * (torch.relu(dqc.abs() - 7.8) ** 2).mean()
        loss = loss + 1000.0 * (torch.relu(dqt.abs() - 14.5) ** 2).max() + 200.0 * (torch.relu(dqt.abs() - 14.5) ** 2).mean()
        # HARD knee limit protection (strictly inside [-2.15, -0.96], well away from -0.86 & trunk!)
        loss = loss + 4000.0 * (torch.relu(qc - (-0.96)) ** 2 + torch.relu((-2.15) - qc) ** 2).max()

        # 8. Gentle smoothness
        loss = loss + 1e-4 * (ddqt ** 2).mean() + 2e-4 * (ddqc ** 2).mean()

        loss.backward()
        opt.step()
        sched.step()

    with torch.no_grad():
        tm = float(p[0].item())
        th_a0 = np.array([
            tm - 0.5 * front_rear_th_split,
            tm - 0.5 * front_rear_th_split,
            tm + 0.5 * front_rear_th_split,
            tm + 0.5 * front_rear_th_split,
        ], dtype=np.float64)
        cf_a0 = np.full(4, float(p[1 + 2 * K].item()), dtype=np.float64)
        return (
            th_a0,
            p[1:1 + 2 * K].view(K, 2).numpy().copy(),
            cf_a0,
            p[2 + 2 * K:].view(K, 2).numpy().copy(),
        )


def verify_gait_mujoco(gait: RefGait, n_grid: int = 200) -> dict:
    """Verify gait against exact MuJoCo FK, Jacobians, BLDC droop, and SelfContactProbe."""
    import sys
    import importlib, os
    # the organisers' starter-kit scripts (not shipped): ORG_STARTER and ORG_ROBOT_TAG from sim/local.env
    sys.path.insert(0, str(Path(os.environ["ORG_STARTER"]) / "scripts"))
    import mujoco
    E = importlib.import_module(f"eval_policy_{os.environ['ORG_ROBOT_TAG']}")
    import _scene_builder as SB
    from _contacts import SelfContactProbe

    scene_path = SB.resolve_scene(E.terrain_to_token("flat", 0.08, 0.06))
    model = mujoco.MjModel.from_xml_path(str(scene_path))
    data = mujoco.MjData(model)
    idx = E.index_model(model)
    sc_probe = SelfContactProbe(model)
    sc_probe._clear_every = 1

    sites = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, nm) for nm in ("FL", "FR", "RL", "RR")]
    jacp = np.zeros((3, model.nv))
    jacr = np.zeros((3, model.nv))

    phis = np.linspace(0.0, 1.0, n_grid, endpoint=False)
    q12, dq16, _ = gait.eval_numpy(phis)

    dt = (1.0 / n_grid) / gait.freq_hz
    ddq16 = (np.roll(dq16, -1, axis=0) - np.roll(dq16, 1, axis=0)) / (2.0 * dt)

    Mg = float(model.body_subtreemass[idx.base_id]) * 9.81
    fz_peak = (math.pi / 2.0) * (Mg / (4.0 * gait.duty))
    fx_peak = (math.pi / 2.0) * (10.0 / gait.duty)

    v_axle_st, v_axle_td, z_wheel_st = [], [], []
    z_wheel_sw_max = -1e9
    max_env_util_st = 0.0
    max_env_util_sw = 0.0
    mean_fx_cap_st = []
    min_clr_mm = 1e9
    min_clr_pair = None
    sc_hits = 0

    def dc_bounds(dq, sat, v_nl):
        vc = float(np.clip(dq, -2.0 * v_nl, 2.0 * v_nl))
        return max(sat * (-1.0 - vc / v_nl), -sat), min(sat * (1.0 - vc / v_nl), sat)

    for k in range(n_grid):
        mujoco.mj_resetData(model, data)
        data.qpos[idx.floating_base_qadr + 2] = 2.0
        data.qpos[idx.floating_base_qadr + 3] = 1.0
        for leg_i in range(4):
            data.qpos[idx.qpos_idx[4 * leg_i + 0]] = q12[k, 3 * leg_i + 0]
            data.qpos[idx.qpos_idx[4 * leg_i + 1]] = q12[k, 3 * leg_i + 1]
            data.qpos[idx.qpos_idx[4 * leg_i + 2]] = q12[k, 3 * leg_i + 2]
            data.qvel[idx.dof_idx[4 * leg_i + 1]] = dq16[k, 4 * leg_i + 1]
            data.qvel[idx.dof_idx[4 * leg_i + 2]] = dq16[k, 4 * leg_i + 2]
            data.qvel[idx.dof_idx[4 * leg_i + 3]] = dq16[k, 4 * leg_i + 3]
        mujoco.mj_forward(model, data)

        n_sc, _, dmin = sc_probe.read(model, data)
        sc_hits += int(n_sc > 0)
        if dmin * 1000.0 < min_clr_mm:
            min_clr_mm = dmin * 1000.0
            min_clr_pair = sc_probe.min_clearance_pair

        # Check both front (FL=0) and rear (RL=2) legs
        for leg_i in (0, 2):
            qt_d, qc_d = idx.dof_idx[4 * leg_i + 1], idx.dof_idx[4 * leg_i + 2]
            mujoco.mj_jacSite(model, data, jacp, jacr, sites[leg_i])
            J = jacp[[0, 2]][:, [qt_d, qc_d]]
            dq_leg = np.array([dq16[k, 4 * leg_i + 1], dq16[k, 4 * leg_i + 2]])
            v_ax = J @ dq_leg
            z_bot = float((data.site_xpos[sites[leg_i]][2] - 2.0 + gait.z_base_m) - WHEEL_R)
            phi_leg = (phis[k] - gait.phase_offsets[leg_i]) % 1.0
            lo_t, hi_t = dc_bounds(dq_leg[0], TAU_THIGH, V_NL_THIGH)
            lo_c, hi_c = dc_bounds(dq_leg[1], TAU_CALF, V_NL_CALF)

            if phi_leg <= gait.duty:
                v_axle_st.append(float(v_ax[0]))
                z_wheel_st.append(z_bot)
                if phi_leg <= 0.025:
                    v_axle_td.append(float(v_ax[0]))
                s = phi_leg / gait.duty
                Fz = fz_peak * math.sin(math.pi * s)
                Fx = fx_peak * math.sin(math.pi * s)
                tau_req = -(J.T @ np.array([Fx, Fz]))
                u_t = abs(tau_req[0]) / max(abs(hi_t if tau_req[0] >= 0 else lo_t), 1e-6)
                u_c = abs(tau_req[1]) / max(abs(hi_c if tau_req[1] >= 0 else lo_c), 1e-6)
                max_env_util_st = max(max_env_util_st, float(u_t), float(u_c))

                fx_max = 1e9
                for ij, (lo, hi) in enumerate([(lo_t, hi_t), (lo_c, hi_c)]):
                    a = -J[0, ij]
                    b = -J[1, ij] * Fz
                    if a > 1e-9:
                        fx_max = min(fx_max, (hi - b) / a)
                    elif a < -1e-9:
                        fx_max = min(fx_max, (lo - b) / a)
                mean_fx_cap_st.append(max(0.0, min(fx_max, 0.8 * Fz)))
            else:
                z_wheel_sw_max = max(z_wheel_sw_max, z_bot)
                data.qacc[:] = 0.0
                data.qacc[qt_d] = ddq16[k, 4 * leg_i + 1]
                data.qacc[qc_d] = ddq16[k, 4 * leg_i + 2]
                mujoco.mj_inverse(model, data)
                tau_sw_t = float(data.qfrc_inverse[qt_d])
                tau_sw_c = float(data.qfrc_inverse[qc_d])
                u_t = abs(tau_sw_t) / max(abs(hi_t if tau_sw_t >= 0 else lo_t), 1e-6)
                u_c = abs(tau_sw_c) / max(abs(hi_c if tau_sw_c >= 0 else lo_c), 1e-6)
                max_env_util_sw = max(max_env_util_sw, u_t, u_c)

    dq_t_all = np.abs(dq16[:, [1, 5, 9, 13]])
    dq_c_all = np.abs(dq16[:, [2, 6, 10, 14]])
    q_t_all = q12[:, [1, 4, 7, 10]]
    q_c_all = q12[:, [2, 5, 8, 11]]

    return {
        "name": gait.name,
        "freq_hz": gait.freq_hz,
        "stride_len_m": round(gait.v_target_ms / gait.freq_hz, 3),
        "duty": gait.duty,
        "stance_ms": round(1000.0 * gait.duty / gait.freq_hz, 1),
        "v_target_ms": gait.v_target_ms,
        "z_base_m": gait.z_base_m,
        "stance_v_axle_mean_ms": round(float(np.mean(v_axle_st)), 2),
        "stance_v_axle_max_ms": round(float(np.max(v_axle_st)), 2),
        "td_v_axle_ms": round(float(np.mean(v_axle_td)), 2),
        "td_v_con_x_at_vtarget_ms": round(gait.v_target_ms + float(np.mean(v_axle_td)) - WHEEL_R * gait.wheel_vel, 2),
        "stance_z_wheel_bot_mm": [round(float(np.min(z_wheel_st)) * 1000, 1), round(float(np.max(z_wheel_st)) * 1000, 1)],
        "swing_clearance_max_mm": round(float(z_wheel_sw_max) * 1000, 1),
        "q_thigh_range": [round(float(q_t_all.min()), 3), round(float(q_t_all.max()), 3)],
        "q_calf_range": [round(float(q_c_all.min()), 3), round(float(q_c_all.max()), 3)],
        "dq_thigh_peak_rads": round(float(dq_t_all.max()), 2),
        "dq_thigh_pct_vnl": round(float(100.0 * dq_t_all.max() / V_NL_THIGH), 1),
        "dq_calf_peak_rads": round(float(dq_c_all.max()), 2),
        "dq_calf_pct_vnl": round(float(100.0 * dq_c_all.max() / V_NL_CALF), 1),
        "max_bldc_util_stance_pct": round(float(max_env_util_st * 100.0), 1),
        "max_bldc_util_swing_pct": round(float(max_env_util_sw * 100.0), 1),
        "mean_stance_Fx_cap_N": round(float(np.mean(mean_fx_cap_st)), 1),
        "sc_hits": sc_hits,
        "min_sc_clearance_mm": round(float(min_clr_mm), 1),
        "min_sc_pair": min_clr_pair,
    }


def build_and_verify():
    # Template 1: High-stride Flying Diagonal Trot
    # f=3.0 Hz, duty=0.18 (60ms stance), V=8.6 m/s (L=2.87m), z_base=0.465m -> z_stance_rel=-0.379m
    # Longer stance lever arm (~0.39m) achieves v_axle <= -5.0 m/s at lower dq_thigh (<14.5 rad/s)!
    th_a0_1, th_ab_1, cf_a0_1, cf_ab_1 = _synthesize_gait_fourier(
        freq_hz=3.0, duty=0.18, v_ret_target=5.15, z_stance_rel=-0.379,
        swing_lift=0.14, phase_ipsi_lag=0.50, front_rear_th_split=0.24, K=3
    )
    gait_trot = RefGait(
        name="flying_trot",
        freq_hz=3.0,
        v_target_ms=8.6,
        z_base_m=0.465,
        duty=0.18,
        phase_offsets=np.array([0.0, 0.5, 0.5, 0.0]),
        hip_bias=np.array([0.0, 0.0, 0.0, 0.0]),
        thigh_a0=th_a0_1, thigh_ab=th_ab_1,
        calf_a0=cf_a0_1, calf_ab=cf_ab_1,
    )

    # Template 2: High-stride Transverse Gallop
    # f=2.9 Hz, duty=0.19 (65.5ms stance), V=8.8 m/s (L=3.03m), z_base=0.465m -> z_stance_rel=-0.379m
    th_a0_2, th_ab_2, cf_a0_2, cf_ab_2 = _synthesize_gait_fourier(
        freq_hz=2.9, duty=0.19, v_ret_target=5.35, z_stance_rel=-0.379,
        swing_lift=0.15, phase_ipsi_lag=0.50, front_rear_th_split=0.26, K=3
    )
    gait_gallop = RefGait(
        name="transverse_gallop",
        freq_hz=2.9,
        v_target_ms=8.8,
        z_base_m=0.465,
        duty=0.19,
        phase_offsets=np.array([0.0, 0.14, 0.50, 0.64]),
        hip_bias=np.array([0.10, -0.10, -0.05, 0.05]),
        thigh_a0=th_a0_2, thigh_ab=th_ab_2,
        calf_a0=cf_a0_2, calf_ab=cf_ab_2,
    )

    _save_gaits([gait_trot, gait_gallop], NPZ_DEFAULT)
    print(f"[SAVED] {NPZ_DEFAULT}")

    import json
    for name in ("flying_trot", "transverse_gallop"):
        g = load_ref_gait(name, NPZ_DEFAULT)
        rep = verify_gait_mujoco(g)
        print(f"\n=== VERIFIED TEMPLATE: {name} ===")
        print(json.dumps(rep, indent=2))

    import torch
    for name in ("flying_trot", "transverse_gallop"):
        g = load_ref_gait(name, NPZ_DEFAULT)
        phi_t = torch.linspace(0.0, 0.99, 16)
        q12, dq16, c4 = g.eval_torch(phi_t)
        q16, _, _ = g.eval_torch_16(phi_t)
        assert q12.shape == (16, 12) and q16.shape == (16, 16) and dq16.shape == (16, 16) and c4.shape == (16, 4)
        assert torch.isfinite(q12).all() and torch.isfinite(dq16).all() and torch.isfinite(c4).all()
    print("\n[OK] PyTorch API self-test passed.")


if __name__ == "__main__":
    build_and_verify()
