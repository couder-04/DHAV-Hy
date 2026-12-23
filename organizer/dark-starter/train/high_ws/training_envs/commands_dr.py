"""Stratified multi-regime command sampler, running EMA proprioception tracker, and curriculum-gated DR.

All helpers are GPU-vectorized, compatible with mjlab's FusedActuatorGroup, and strictly
neutral (no proprietary names/identifiers).
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import math
from typing import TYPE_CHECKING

import torch

from estimator import CAL_DIM, EMA_ALPHAS, EMA_DIM, POLICY_DT, PROPRIO_DIM

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv

TRUNK_MASS_KG: float = 7.312


def mass_delta_to_alpha(delta_kg: float) -> float:
    ratio = max((TRUNK_MASS_KG + float(delta_kg)) / TRUNK_MASS_KG, 0.25)
    return 0.5 * math.log(ratio)


def _dr_scale(env: "ManagerBasedRlEnv") -> float:
    return float(getattr(env, "_up50_dr_level", 1.0))


def _lerp_band(nominal: float, lo: float, hi: float, level: float) -> tuple[float, float]:
    s = max(0.0, min(1.0, float(level)))
    return (nominal + s * (lo - nominal), nominal + s * (hi - nominal))


# ---------------------------------------------------------------------------
# 1. Stratified Multi-Regime Command Sampler (Stand / Roll / Strafe / Mid / Sprint)
# ---------------------------------------------------------------------------
def build_stratified_command_cfg(
    xmax: float = 11.0,
    p_stand: float = 0.10,
    p_low: float = 0.25,
    p_strafe: float = 0.10,
    p_mid: float = 0.20,
    p_high: float = 0.35,
    stop_prob: float = 0.20,
):
    """Build a CommandTermCfg placed AFTER ``twist`` and ``launch`` that enforces stratified multi-regime coverage.

    Regimes:
      0 (10%): stand still (vx=vy=wz=0)
      1 (25%): low wheel-rolling (vx in [0.5, 3.4], vy=0, wz in [-0.8, 0.8])
      2 (10%): strafe & turn-in-place (vx in [-0.5, 1.5], |vy| in [0.2, 0.8], wz in [-1.0, 1.0])
      3 (20%): mid transition (vx in [3.4, 6.5], vy=0, wz in [-0.5, 0.5])
      4 (35%): high-speed sprint (vx in [6.5, xmax], vy=0, wz in [-0.25, 0.25], with stop_prob mid-episode stops)
    """
    from mjlab.managers.command_manager import CommandTerm, CommandTermCfg

    class StratifiedUnifiedCommand(CommandTerm):
        def __init__(self, cfg, env):
            super().__init__(cfg, env)
            n, dev = self.num_envs, self.device
            self.regime = torch.zeros(n, dtype=torch.long, device=dev)
            self.target_cmd = torch.zeros((n, 3), dtype=torch.float32, device=dev)
            self.stop_time = torch.full((n,), 1e9, dtype=torch.float32, device=dev)
            self._twist = None
            self.metrics["regime_mean"] = torch.zeros(n, device=dev)

        @property
        def command(self) -> torch.Tensor:
            return self.target_cmd

        @property
        def twist(self):
            if self._twist is None:
                self._twist = self._env.command_manager.get_term("twist")
            return self._twist

        def _resample_command(self, env_ids: torch.Tensor) -> None:
            if len(env_ids) == 0:
                return
            n = len(env_ids)
            dev = self.device
            probs = torch.tensor(
                [self.cfg.p_stand, self.cfg.p_low, self.cfg.p_strafe, self.cfg.p_mid, self.cfg.p_high],
                device=dev,
                dtype=torch.float32,
            )
            probs = probs / probs.sum()
            reg = torch.multinomial(probs, n, replacement=True)
            self.regime[env_ids] = reg

            cmd = torch.zeros((n, 3), device=dev, dtype=torch.float32)
            stop_t = torch.full((n,), 1e9, device=dev, dtype=torch.float32)

            # Regime 0: 50% pure stand, 50% turn-in-place (vx=0, vy=0, |wz| in [0.3, 1.0])
            m0 = reg == 0
            if m0.any():
                k = int(m0.sum().item())
                do_turn = torch.rand(k, device=dev) < 0.55
                s_wz = torch.where(torch.rand(k, device=dev) < 0.5, -1.0, 1.0) * (
                    0.30 + torch.rand(k, device=dev) * 0.70
                )
                cmd[m0, 2] = torch.where(do_turn, s_wz, torch.zeros(k, device=dev))

            # Regime 1: low wheel-rolling (0.5 - 3.4 m/s)
            m1 = reg == 1
            if m1.any():
                k = int(m1.sum().item())
                cmd[m1, 0] = 0.5 + torch.rand(k, device=dev) * 2.9
                cmd[m1, 2] = (torch.rand(k, device=dev) * 2.0 - 1.0) * 0.8 * (torch.rand(k, device=dev) < 0.5).float()

            # Regime 2: pure & low-speed strafe (vx in [0.0, 0.8], |vy| in [0.25, 0.8], wz=0)
            m2 = reg == 2
            if m2.any():
                k = int(m2.sum().item())
                cmd[m2, 0] = torch.where(
                    torch.rand(k, device=dev) < 0.6, torch.zeros(k, device=dev), torch.rand(k, device=dev) * 0.8
                )
                cmd[m2, 1] = torch.where(torch.rand(k, device=dev) < 0.5, -1.0, 1.0) * (
                    0.25 + torch.rand(k, device=dev) * 0.55
                )

            # Regime 3: mid transition (3.4 - 6.5 m/s) with active steering
            m3 = reg == 3
            if m3.any():
                k = int(m3.sum().item())
                cmd[m3, 0] = 3.4 + torch.rand(k, device=dev) * 3.1
                cmd[m3, 2] = (torch.rand(k, device=dev) * 2.0 - 1.0) * 0.65 * (torch.rand(k, device=dev) < 0.60).float()

            # Regime 4: high-speed sprint (6.5 - xmax) with active lane steering & optional stops
            m4 = reg == 4
            if m4.any():
                k = int(m4.sum().item())
                hi = max(float(self.cfg.xmax), 6.6)
                at_cap = torch.rand(k, device=dev) < 0.5
                vx_uni = 6.5 + torch.rand(k, device=dev) * (hi - 6.5)
                cmd[m4, 0] = torch.where(at_cap, torch.full((k,), hi, device=dev), vx_uni)
                cmd[m4, 2] = (torch.rand(k, device=dev) * 2.0 - 1.0) * 0.45 * (torch.rand(k, device=dev) < 0.50).float()
                do_stop = torch.rand(k, device=dev) < float(self.cfg.stop_prob)
                stop_t[m4] = torch.where(do_stop, 5.0 + torch.rand(k, device=dev) * 7.0, stop_t[m4])

            self.target_cmd[env_ids] = cmd
            self.stop_time[env_ids] = stop_t

        def _update_command(self) -> None:
            ep_t = self._env.episode_length_buf.float() * float(self._env.step_dt)
            stopping = ep_t >= self.stop_time
            eff = torch.where(stopping.unsqueeze(1), torch.zeros_like(self.target_cmd), self.target_cmd)
            self.twist.vel_command_b[:] = eff
            self.metrics["regime_mean"] = self.regime.float()

        def _update_metrics(self) -> None:
            pass

    @dataclass(kw_only=True)
    class StratifiedUnifiedCommandCfg(CommandTermCfg):
        resampling_time_range: tuple[float, float] = (5.0, 9.0)
        xmax: float = 11.0
        p_stand: float = 0.10
        p_low: float = 0.25
        p_strafe: float = 0.10
        p_mid: float = 0.20
        p_high: float = 0.35
        stop_prob: float = 0.20

        def build(self, env):
            return StratifiedUnifiedCommand(self, env)

    return StratifiedUnifiedCommandCfg(
        xmax=float(xmax),
        p_stand=float(p_stand),
        p_low=float(p_low),
        p_strafe=float(p_strafe),
        p_mid=float(p_mid),
        p_high=float(p_high),
        stop_prob=float(stop_prob),
    )


# ---------------------------------------------------------------------------
# 2. Running 3-Timescale EMA Proprioception Buffer (Matches TorchScript Policy)
# ---------------------------------------------------------------------------
def _read_sensed_proprio_54(
    env: "ManagerBasedRlEnv",
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Read newest scaled 54-d proprio components matching the actor obs (with S2R faults if active)."""
    actor_terms = env.cfg.observations["actor"].terms
    t_av = actor_terms.get("base_ang_vel")
    if t_av is not None and not t_av.params:
        ang_vel = t_av.func(env) * 0.25
    else:
        ang_vel = builtin_sensor(env) * 0.25

    t_gr = actor_terms.get("projected_gravity")
    if t_gr is not None and not t_gr.params:
        grav = t_gr.func(env)
    else:
        grav = projected_gravity(env)

    robot = env.scene["robot"]
    t_qp = actor_terms.get("joint_pos")
    if t_qp is not None and not t_qp.params:
        q_rel = t_qp.func(env)
    else:
        q_rel = (robot.data.joint_pos - robot.data.default_joint_pos).clone()
        q_rel[:, 3::4] = 0.0

    t_qv = actor_terms.get("joint_vel")
    if t_qv is not None and not t_qv.params:
        dq = t_qv.func(env) * 0.05
    else:
        dq = robot.data.joint_vel * 0.05

    last_act = env.action_manager.action
    return ang_vel, grav, q_rel, dq, last_act


def build_est_ema_obs(env: "ManagerBasedRlEnv", unreset_prob: float = 0.0) -> torch.Tensor:
    """Maintain per-env 3-timescale EMA (tau=0.5, 2.0, 8.0 s) of the newest 54-d proprioception frame."""
    dev = env.device
    B = env.num_envs
    buf = getattr(env, "_up50_ema_buf", None)
    if buf is None or buf.shape[0] != B:
        buf = torch.zeros((B, 3, PROPRIO_DIM), device=dev, dtype=torch.float32)
        env._up50_ema_buf = buf
        env._up50_ema_init = torch.zeros(B, dtype=torch.bool, device=dev)

    # During ObservationManager._prepare_terms(), observation_manager/episode_length_buf may not be bound yet
    if not hasattr(env, "observation_manager"):
        return buf.reshape(B, EMA_DIM)

    ang_vel, grav, q_rel, dq, last_act = _read_sensed_proprio_54(env)
    frame = torch.cat((ang_vel, grav, q_rel, dq, last_act), dim=1)  # (B, 54)

    ep_len = getattr(env, "episode_length_buf", None)
    if ep_len is None:
        fresh = ~env._up50_ema_init
    else:
        fresh = (~env._up50_ema_init) | ((ep_len <= 1) & (torch.rand(B, device=dev) >= unreset_prob))
    if fresh.any():
        buf[fresh] = frame[fresh].unsqueeze(1).expand(-1, 3, -1)
        env._up50_ema_init[fresh] = True
    cont = ~fresh
    if cont.any():
        for i, a in enumerate(EMA_ALPHAS):
            buf[cont, i] = (1.0 - a) * buf[cont, i] + a * frame[cont]

    return buf.reshape(B, EMA_DIM)


def build_est_cal_obs(env: "ManagerBasedRlEnv") -> torch.Tensor:
    """Maintain per-env standstill gyro-bias and straight-heading integrator matching UnifiedP50Policy."""
    dev = env.device
    B = env.num_envs
    st_steps = getattr(env, "_up50_cal_steps", None)
    if st_steps is None or st_steps.shape[0] != B:
        env._up50_cal_steps = torch.zeros(B, device=dev, dtype=torch.float32)
        env._up50_cal_bsum = torch.zeros((B, 3), device=dev, dtype=torch.float32)
        env._up50_cal_bias = torch.zeros((B, 3), device=dev, dtype=torch.float32)
        env._up50_cal_primed = torch.zeros(B, device=dev, dtype=torch.bool)
        env._up50_cal_psi = torch.zeros(B, device=dev, dtype=torch.float32)

    if not hasattr(env, "observation_manager"):
        return torch.zeros((B, CAL_DIM), device=dev, dtype=torch.float32)

    ep_len = getattr(env, "episode_length_buf", None)
    if ep_len is not None:
        rst = ep_len <= 1
        if rst.any():
            env._up50_cal_steps[rst] = 0.0
            env._up50_cal_bsum[rst] = 0.0
            env._up50_cal_bias[rst] = 0.0
            env._up50_cal_primed[rst] = False
            env._up50_cal_psi[rst] = 0.0

    ang_vel_s, grav, _, dq_s, _ = _read_sensed_proprio_54(env)
    cmd = env.command_manager.get_command("twist")

    gyro = ang_vel_s / 0.25
    dq_legs = (dq_s / 0.05).reshape(B, 4, 4)[:, :, :3]
    still = (
        (cmd.abs().max(dim=-1).values < 0.02)
        & (dq_legs.abs().mean(dim=(1, 2)) < 0.35)
        & (gyro.abs().max(dim=-1).values < 0.30)
    )

    not_still = ~still
    if not_still.any():
        env._up50_cal_steps[not_still] = 0.0
        env._up50_cal_bsum[not_still] = 0.0
    if still.any():
        env._up50_cal_steps[still] += 1.0
        acc_m = still & (env._up50_cal_steps > 10.0) & (env._up50_cal_steps <= 60.0)
        if acc_m.any():
            env._up50_cal_bsum[acc_m] += gyro[acc_m]
        done_m = still & (env._up50_cal_steps >= 60.0)
        if done_m.any():
            first_m = done_m & (~env._up50_cal_primed)
            ref_m = done_m & env._up50_cal_primed
            if first_m.any():
                env._up50_cal_bias[first_m] = env._up50_cal_bsum[first_m] / 50.0
                env._up50_cal_primed[first_m] = True
            if ref_m.any():
                env._up50_cal_bias[ref_m] = 0.98 * env._up50_cal_bias[ref_m] + 0.02 * gyro[ref_m]

    bias_ok = env._up50_cal_primed
    w_cal = torch.where(bias_ok.unsqueeze(1), gyro - env._up50_cal_bias, gyro)
    moving_straight = (cmd[:, 2].abs() < 0.02) & ((cmd[:, 0].abs() > 0.30) | (cmd[:, 1].abs() > 0.15))
    denom = torch.clamp(grav[:, 1] * grav[:, 1] + grav[:, 2] * grav[:, 2], min=0.25)
    yaw_rate = -(w_cal[:, 1] * grav[:, 1] + w_cal[:, 2] * grav[:, 2]) / denom
    lk = torch.where(bias_ok, torch.ones(B, device=dev), torch.full((B,), 0.99, device=dev))
    psi_next = torch.clamp(env._up50_cal_psi * lk + yaw_rate * POLICY_DT, -1.5, 1.5)
    env._up50_cal_psi = torch.where(moving_straight, psi_next, torch.zeros_like(psi_next))

    cal_valid = bias_ok.float()
    bz_s = torch.where(bias_ok, env._up50_cal_bias[:, 2] / 0.05, torch.zeros(B, device=dev))
    return torch.stack((cal_valid, bz_s, env._up50_cal_psi, w_cal[:, 2] / 4.0), dim=1)


# ---------------------------------------------------------------------------
# 3. Domain Randomization Helpers (Motor Strength, PD Gains, IMU Faults)
# ---------------------------------------------------------------------------
def _ensure_actuator_defaults(env: "ManagerBasedRlEnv") -> None:
    if getattr(env, "_up50_act_defaults_cached", False):
        return
    for act in env.scene["robot"].actuators:
        if getattr(act, "saturation_effort", None) is not None and not hasattr(act, "_up50_default_sat_effort"):
            act._up50_default_sat_effort = act.saturation_effort.detach().clone()
    env._up50_act_defaults_cached = True


def randomize_motor_strength(
    env: "ManagerBasedRlEnv",
    env_ids: torch.Tensor | None,
    lo: float = 0.85,
    hi: float = 1.10,
) -> None:
    _ensure_actuator_defaults(env)
    s_lo, s_hi = _lerp_band(1.0, lo, hi, _dr_scale(env))
    if abs(s_lo - 1.0) < 1e-6 and abs(s_hi - 1.0) < 1e-6:
        return
    env_ids = (
        torch.arange(env.num_envs, device=env.device, dtype=torch.long)
        if env_ids is None
        else env_ids.to(env.device, dtype=torch.long)
    )
    n = env_ids.numel()
    if n == 0:
        return
    if not hasattr(env, "_up50_motor_scale") or env._up50_motor_scale.shape[0] != env.num_envs:
        env._up50_motor_scale = torch.ones((env.num_envs, 1), device=env.device, dtype=torch.float32)
    n_nom = int(getattr(env, "_up50_n_nom_envs", 0))
    nom_mask = (env_ids < n_nom).unsqueeze(1) if n_nom > 0 else None
    acc_sum = torch.zeros((n, 1), device=env.device, dtype=torch.float32)
    acc_cnt = 0
    for act in env.scene["robot"].actuators:
        if getattr(act, "force_limit", None) is None or getattr(act, "default_force_limit", None) is None:
            continue
        nj = act.force_limit.shape[1]
        scale = s_lo + torch.rand((n, nj), device=env.device) * (s_hi - s_lo)
        if nom_mask is not None:
            scale = torch.where(nom_mask, torch.ones_like(scale), scale)
        act.force_limit[env_ids] = act.default_force_limit[env_ids] * scale
        if getattr(act, "saturation_effort", None) is not None and hasattr(act, "_up50_default_sat_effort"):
            act.saturation_effort[env_ids] = act._up50_default_sat_effort[env_ids] * scale
        acc_sum = acc_sum + scale.sum(dim=1, keepdim=True)
        acc_cnt += nj
    if acc_cnt > 0:
        env._up50_motor_scale[env_ids] = acc_sum / float(acc_cnt)


def randomize_pd_gains(
    env: "ManagerBasedRlEnv",
    env_ids: torch.Tensor | None,
    kp_lo: float = 0.85,
    kp_hi: float = 1.15,
    kd_lo: float = 0.85,
    kd_hi: float = 1.15,
) -> None:
    lvl = _dr_scale(env)
    kp0, kp1 = _lerp_band(1.0, kp_lo, kp_hi, lvl)
    kd0, kd1 = _lerp_band(1.0, kd_lo, kd_hi, lvl)
    if abs(kp0 - 1.0) < 1e-6 and abs(kp1 - 1.0) < 1e-6 and abs(kd0 - 1.0) < 1e-6 and abs(kd1 - 1.0) < 1e-6:
        return
    env_ids = (
        torch.arange(env.num_envs, device=env.device, dtype=torch.long)
        if env_ids is None
        else env_ids.to(env.device, dtype=torch.long)
    )
    n = env_ids.numel()
    if n == 0:
        return
    n_nom = int(getattr(env, "_up50_n_nom_envs", 0))
    nom_mask = (env_ids < n_nom).unsqueeze(1) if n_nom > 0 else None
    for act in env.scene["robot"].actuators:
        if getattr(act, "stiffness", None) is None or getattr(act, "damping", None) is None:
            continue
        nj = act.stiffness.shape[1]
        kp_s = kp0 + torch.rand((n, nj), device=env.device) * (kp1 - kp0)
        kd_s = kd0 + torch.rand((n, nj), device=env.device) * (kd1 - kd0)
        if nom_mask is not None:
            kp_s = torch.where(nom_mask, torch.ones_like(kp_s), kp_s)
            kd_s = torch.where(nom_mask, torch.ones_like(kd_s), kd_s)
        act.stiffness[env_ids] = act.default_stiffness[env_ids] * kp_s
        act.damping[env_ids] = act.default_damping[env_ids] * kd_s


def _ensure_imu_buffers(env: "ManagerBasedRlEnv") -> tuple[torch.Tensor, torch.Tensor]:
    rm_t = getattr(env, "_up50_imu_RmT", None)
    gb = getattr(env, "_up50_gyro_bias", None)
    if rm_t is None or rm_t.shape[0] != env.num_envs:
        eye = torch.eye(3, device=env.device, dtype=torch.float32)
        rm_t = eye.unsqueeze(0).expand(env.num_envs, 3, 3).clone()
        gb = torch.zeros((env.num_envs, 3), device=env.device, dtype=torch.float32)
        env._up50_imu_RmT = rm_t
        env._up50_gyro_bias = gb
    return rm_t, gb


def sample_imu_faults(
    env: "ManagerBasedRlEnv",
    env_ids: torch.Tensor | None,
    tilt_deg: float = 2.5,
    gyro_bias: float = 0.01,
) -> None:
    rm_t, gb = _ensure_imu_buffers(env)
    env_ids = (
        torch.arange(env.num_envs, device=env.device, dtype=torch.long)
        if env_ids is None
        else env_ids.to(env.device, dtype=torch.long)
    )
    n = env_ids.numel()
    if n == 0:
        return
    lvl = _dr_scale(env)
    max_tilt = math.radians(float(tilt_deg) * lvl)
    max_gb = float(gyro_bias) * lvl
    if not hasattr(env, "_up50_imu_tilt_rad") or env._up50_imu_tilt_rad.shape[0] != env.num_envs:
        env._up50_imu_tilt_rad = torch.zeros((env.num_envs, 2), device=env.device, dtype=torch.float32)

    if max_tilt > 1e-7:
        p = (torch.rand(n, device=env.device) * 2.0 - 1.0) * max_tilt
        r = (torch.rand(n, device=env.device) * 2.0 - 1.0) * max_tilt
        env._up50_imu_tilt_rad[env_ids, 0] = p
        env._up50_imu_tilt_rad[env_ids, 1] = r
        cp, sp = torch.cos(p), torch.sin(p)
        cr, sr = torch.cos(r), torch.sin(r)
        R = torch.zeros((n, 3, 3), device=env.device, dtype=torch.float32)
        R[:, 0, 0] = cp
        R[:, 0, 1] = sp * sr
        R[:, 0, 2] = sp * cr
        R[:, 1, 1] = cr
        R[:, 1, 2] = -sr
        R[:, 2, 0] = -sp
        R[:, 2, 1] = cp * sr
        R[:, 2, 2] = cp * cr
        rm_t[env_ids] = R.transpose(1, 2)
    else:
        env._up50_imu_tilt_rad[env_ids] = 0.0
        rm_t[env_ids] = torch.eye(3, device=env.device, dtype=torch.float32).unsqueeze(0)

    gb[env_ids] = (torch.rand((n, 3), device=env.device) * 2.0 - 1.0) * max_gb if max_gb > 1e-7 else 0.0

    n_nom = int(getattr(env, "_up50_n_nom_envs", 0))
    if n_nom > 0:
        nom_ids = env_ids[env_ids < n_nom]
        if nom_ids.numel() > 0:
            rm_t[nom_ids] = torch.eye(3, device=env.device, dtype=torch.float32).unsqueeze(0)
            gb[nom_ids] = 0.0
            env._up50_imu_tilt_rad[nom_ids] = 0.0


def projected_gravity(env: "ManagerBasedRlEnv") -> torch.Tensor:
    from mjlab.tasks.velocity import mdp as mjlab_mdp

    g = mjlab_mdp.projected_gravity(env)
    rm_t = getattr(env, "_up50_imu_RmT", None)
    return g if rm_t is None else torch.bmm(rm_t, g.unsqueeze(-1)).squeeze(-1)


def builtin_sensor(env: "ManagerBasedRlEnv", sensor_name: str = "robot/imu_ang_vel") -> torch.Tensor:
    from mjlab.tasks.velocity import mdp as mjlab_mdp

    w = mjlab_mdp.builtin_sensor(env, sensor_name=sensor_name)
    rm_t = getattr(env, "_up50_imu_RmT", None)
    gb = getattr(env, "_up50_gyro_bias", None)
    if rm_t is not None:
        w = torch.bmm(rm_t, w.unsqueeze(-1)).squeeze(-1)
    if gb is not None:
        w = w + gb
    return w


# ---------------------------------------------------------------------------
# 4. Performance-Gated DR Curriculum (Gated by Flat Nominal Speed & Fall Rate)
# ---------------------------------------------------------------------------
def apply_dr_level(env: "ManagerBasedRlEnv", level: float, spec: dict) -> None:
    level = max(0.0, min(1.0, float(level)))
    env._up50_dr_level = level

    d_max = int(spec.get("delay_max_steps", 0))
    if d_max > 0:
        cur_max = int(round(d_max * level))
        seen = set()
        for act in env.scene["robot"].actuators:
            buf = getattr(act, "_delay_buffer", None)
            if buf is not None and id(buf) not in seen:
                seen.add(id(buf))
                cap = max(0, int(getattr(buf._buffer, "max_length", getattr(buf._buffer, "_max_len", 1))) - 1)
                buf.min_lag = 0
                buf.max_lag = max(0, min(cur_max, cap))

    if "foot_friction" in env.cfg.events:
        ff = env.cfg.events["foot_friction"].params
        ff["axes"] = [0, 1, 2]
        ff["ranges"] = {
            0: _lerp_band(0.8, spec["mu_lo"], spec["mu_hi"], level),
            1: _lerp_band(0.02, spec["torsion_lo"], spec["torsion_hi"], level),
            2: _lerp_band(0.01, spec["rollres_lo"], spec["rollres_hi"], level),
        }

    if "base_inertia" in env.cfg.events:
        bi = env.cfg.events["base_inertia"].params
        bi["alpha_range"] = _lerp_band(0.0, spec["alpha_lo"], spec["alpha_hi"], level)
        cxy = float(spec["com_xy"]) * level
        bi["t1_range"] = (-cxy, cxy)
        bi["t2_range"] = (-cxy, cxy)
        bi["t3_range"] = (float(spec["com_z_lo"]) * level, float(spec["com_z_hi"]) * level)

    if "push_robot" in env.cfg.events and spec.get("push_vel_xy", 0.0) > 0.0:
        pv = float(spec["push_vel_xy"]) * level
        pr = env.cfg.events["push_robot"]
        pr.params["velocity_range"] = {**pr.params["velocity_range"], "x": (-pv, pv), "y": (-pv, pv)}


def dr_curriculum_step(
    env: "ManagerBasedRlEnv",
    env_ids: torch.Tensor,
    spec: dict,
    init_level: float = 0.15,
    step: float = 0.10,
    cooldown_iters: int = 40,
    min_vx: float = 7.6,
    max_fall_rate: float = 0.05,
    window_iters: int = 20,
    steps_per_iter: int = 24,
) -> dict[str, torch.Tensor]:
    """Promote DR level [0 -> 1] only when high-speed flat velocity >= min_vx and real fall rate <= max_fall_rate."""
    win_steps = max(1, int(window_iters) * int(steps_per_iter))
    if not hasattr(env, "_up50_curr_init"):
        env._up50_curr_init = True
        env._up50_dr_level = float(init_level)
        env._up50_curr_last_iter = 0.0
        env._up50_win_vx = deque(maxlen=win_steps)
        env._up50_win_res = deque(maxlen=win_steps)
        apply_dr_level(env, env._up50_dr_level, spec)

    cmd_vx = env.command_manager.get_command("twist")[:, 0]
    ep_t = env.episode_length_buf.float() * float(env.step_dt)
    hi = (cmd_vx >= 0.75 * float(spec.get("xmax", 11.0))) & (ep_t >= 3.0)
    if hi.any():
        vx = env.scene["robot"].data.root_link_lin_vel_b[hi, 0]
        env._up50_win_vx.append((float(vx.sum().item()), int(hi.sum().item())))

    if env_ids is not None and len(env_ids) > 0:
        tm = env.termination_manager
        early = tm.terminated[env_ids] & (~tm.time_outs[env_ids])
        env._up50_win_res.append((int(len(env_ids)), int(early.sum().item())))

    vx_mean = sum(a for a, _ in env._up50_win_vx) / max(sum(b for _, b in env._up50_win_vx), 1)
    tot_res = sum(a for a, _ in env._up50_win_res)
    fall_rate = sum(b for _, b in env._up50_win_res) / max(tot_res, 1)
    cur_iter = float(getattr(env, "common_step_counter", 0)) / float(steps_per_iter)

    if (cur_iter - float(env._up50_curr_last_iter)) >= float(cooldown_iters) and tot_res >= 100:
        vx_ok = (float(min_vx) <= 0.0) or (vx_mean >= float(min_vx))
        if vx_ok and fall_rate <= float(max_fall_rate) and env._up50_dr_level < 1.0 - 1e-6:
            new_lvl = min(1.0, env._up50_dr_level + float(step))
            apply_dr_level(env, new_lvl, spec)
            env._up50_curr_last_iter = cur_iter
            env._up50_win_res.clear()
            print(
                f"[UP50-CURR] iter={cur_iter:.0f} PROMOTE dr_level -> {new_lvl:.2f} "
                f"(vx_hi={vx_mean:.2f}, fall={fall_rate:.3f}, n={tot_res})",
                flush=True,
            )

    return {
        "dr_level": torch.tensor(float(env._up50_dr_level), device=env.device),
        "win_vx_high": torch.tensor(float(vx_mean), device=env.device),
        "win_fall_rate": torch.tensor(float(fall_rate), device=env.device),
    }
