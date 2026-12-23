#!/usr/bin/env python3
"""Superfast trainer wrapping unified_p50/train_rt10.py (which wraps train_smooth9.py).

All new features default to OFF so default behaviour equals train_rt10:
  1. --s2r_dr [--s2r_anchor 0.2] [--s2r_scale 1.0]:
       Per-episode domain randomisation matching sf28/bench/s2r.py RANGES['nominal']
       (gyro bias + white noise + random walk, mount tilt bias on gravity & gyro,
       encoder bias/noise/quantisation, kp/kd scale, motor strength scale, leg action
       delay + jitter, sub-step observation delay + dropout, battery sag over the
       episode, leg/wheel damping & frictionloss, wheel sliding/torsional/rolling
       friction, base mass & COM offset), keeping --s2r_anchor envs nominal and
       scaling all ranges by --s2r_scale.
  2. --heading_drift_w W [--heading_drift_k K]:
       On straight commands (|vx|>0.3, |vy|<0.05, |wz|<0.05), integrates true world
       yaw rate psi_dot per env (reset on command change / episode reset) and
       penalises min(K*|psi|, 1) + 0.5*|wz_true| with weight -W.
  3. --lat_acc_max A:
       Clamps sampled & closed-loop turn commands so |wz_cmd| <= A / max(|vx_cmd|, 0.5).
  4. --roll_band V [--roll_band_w W] [--contact4_w W2]:
       Replaces the linear leg-still gate with sigmoid((V - |vx_cmd|) / 0.2) and
       optionally rewards all-four-wheels ground contact under the same gate.
  5. --cmd_switch_p P:
       Fraction of episodes whose forward command jumps mid-episode across speeds.
  6. --launch_acc A:
       Ramps the forward-tracking reward reference min(vx_cmd, v_at_step + A*(t - t_step))
       after a command increase while the policy still observes the raw command.
  7. --priv_critic:
       Appends normalised per-env S2R parameters (17-d, ~[-1,1]) to the critic obs only,
       preserving warm starts by copying matching critic weights and zero-initing new cols.
  8. --kl_anchor W [--kl_anchor_end W2]:
       Adds W(t) * MSE(mu_cur, mu_warm) over anchor envs (env_id < n_anchor), annealing
       linearly from W to W2 over the run inside the PPO update hook.
  9. --caps_t W:
       Adds CAPS temporal smoothness W * mean ||mu(s_t) - mu(s_{t-1})||^2 over consecutive
       non-reset steps in the rollout buffer.
 10. --s2r_curriculum "a0,a1,...":
       Performance-gated S2R curriculum starting at a0 with runtime env._sf_s2r_scale,
       evaluating every 20 iterations (promote at >=85% max ep len & <5% strike rate;
       step back at <60% max ep len) with ring buffers sized for max(levels).

Actor (360-d, 6 frames) stays unchanged for strict warm-start compatibility; critic
(416-d default) extends to 433-d only when --priv_critic is enabled.
"""
from __future__ import annotations

import argparse
import copy
import dataclasses
import importlib
import json
import math
import os
import sys
from pathlib import Path

import torch

SF_TRAIN_DIR = Path(__file__).resolve().parent
WORK_DIR = SF_TRAIN_DIR.parent.parent
UP50_DIR = WORK_DIR / "unified_p50"
if str(UP50_DIR) not in sys.path:
    sys.path.insert(0, str(UP50_DIR))

ap = argparse.ArgumentParser(add_help=False)
ap.add_argument("--s2r_dr", action="store_true")
ap.add_argument("--s2r_anchor", type=float, default=0.2)
ap.add_argument("--s2r_scale", type=float, default=1.0)
ap.add_argument("--heading_drift_w", type=float, default=0.0)
ap.add_argument("--heading_drift_k", type=float, default=10.0)
ap.add_argument("--lat_acc_max", type=float, default=0.0)
ap.add_argument("--roll_band", type=float, default=0.0)
ap.add_argument("--roll_band_w", type=float, default=-1.0)
ap.add_argument("--contact4_w", type=float, default=0.0)
ap.add_argument("--cmd_switch_p", type=float, default=0.0)
ap.add_argument("--launch_acc", type=float, default=0.0)
ap.add_argument("--priv_critic", action="store_true")
ap.add_argument("--kl_anchor", type=float, default=0.0)
ap.add_argument("--kl_anchor_end", type=float, default=None)
ap.add_argument("--caps_t", type=float, default=0.0)
ap.add_argument("--s2r_curriculum", type=str, default="")
ap.add_argument("--slope_align_w", type=float, default=0.0)
SF, REST = ap.parse_known_args()
sys.argv = [sys.argv[0]] + REST

import train_rt10 as RT10  # noqa: E402
import std_sched as _STDS  # noqa: E402  (opt-in SF_STD_SCHED action-noise schedule)
_STDS.install()
import train_unified as TU  # noqa: E402
import commands_dr as CDR  # noqa: E402
import rewards as REW  # noqa: E402


# Nominal S2R range table (mirrors sf28/bench/s2r.py RANGES['nominal']).
S2R_NOMINAL = {
    "act_delay_ms": tuple(float(v) for v in os.environ.get("SF_ACT_DELAY", "0,20").split(",")),   # ms range
    # 30 Nov timing effects (all default to the old behaviour): SF_ACT_JITTER per-step command jitter (ms),
    # SF_OBS_JITTER per-step observation-age jitter (ms), SF_DROP_BURST frame-drop burst length 1..N, SF_DROP_P drop
    # probability, SF_LOOP_JITTER loop-period jitter (ms) approximated as extra per-step jitter on BOTH the command and the
    # observation timing (a fixed-decimation batched env cannot vary the policy period itself).
    "act_jitter_ms": float(os.environ.get("SF_ACT_JITTER", "2.0")) + float(os.environ.get("SF_LOOP_JITTER", "0")),
    "obs_jitter_ms": float(os.environ.get("SF_OBS_JITTER", "0")) + float(os.environ.get("SF_LOOP_JITTER", "0")),
    "drop_burst": int(os.environ.get("SF_DROP_BURST", "1")),
    "obs_delay_ms": tuple(float(v) for v in os.environ.get("SF_OBS_DELAY", "0.0,10.0").split(",")),   # ms range
    "gyro_noise": 0.01,
    "gyro_bias": 0.02,
    "gyro_walk": float(os.environ.get("SF_GYRO_WALK", "0.0005")),   # test bench nominal/realistic: 2e-5
    "tilt_bias_deg": 2.0,
    "encoder_bias": 0.015,
    "jpos_noise": 0.001,
    "jpos_quant": 0.0005,
    "jvel_noise": 0.05,
    "obs_dropout": float(os.environ.get("SF_DROP_P", "0.01")),
    "motor_strength": tuple(float(v) for v in os.environ.get("SF_MOTOR_STRENGTH", "0.85,1.05").split(",")),
    "kp_scale": (0.90, 1.10),
    "kd_scale": (0.90, 1.10),
    "leg_damping": (0.0, 0.3),
    "leg_friction": (0.0, 0.3),
    "wheel_damping": (0.0, 0.05),
    "wheel_friction": (0.0, 0.1),
    "friction_scale": (0.85, 1.10),
    # 30 Nov: SF_ROLLING_SCALE overrides the range. Bench ablation: low rolling resistance (scale ~0.78) is the single
    # factor that keeps the mid nets in the ~2.6 m/s rolling mode instead of breaking into a run.
    "rolling_scale": tuple(float(v) for v in os.environ.get("SF_ROLLING_SCALE", "0.5,1.5").split(",")),
    "battery_drop": (0.0, 0.10),
    "battery_ramp_s": 60.0,
    "mass_kg": (-1.5, 1.5),
    "com_cm": tuple(float(v) for v in os.environ.get("SF_COM_CM", "-2.0,2.0").split(",")),
}
for _k in [x for x in os.environ.get("SF_S2R_ZERO", "").split(",") if x]:   # zero these s2r terms (calibrated in the deploy file)
    _v = S2R_NOMINAL[_k]
    S2R_NOMINAL[_k] = (0.0, 0.0) if isinstance(_v, tuple) else 0.0


def _s2r_scale() -> float:
    return max(0.0, min(1.0, float(SF.s2r_scale)))


def _parse_s2r_curriculum(spec: str) -> list[float]:
    vals = [max(0.0, min(1.0, float(x.strip()))) for x in spec.split(",") if x.strip()]
    return vals


def _runtime_s2r_scale(env, fallback: float = 1.0) -> float:
    return max(0.0, min(1.0, float(getattr(env, "_sf_s2r_scale", fallback))))


def _anchor_count(num_envs: int) -> int:
    frac = max(0.0, min(1.0, float(SF.s2r_anchor)))
    return int(round(num_envs * frac))


def _split_anchor_ids(env, env_ids: torch.Tensor | None) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if env_ids is None:
        ids = torch.arange(env.num_envs, device=env.device, dtype=torch.long)
    else:
        ids = env_ids.to(env.device, dtype=torch.long)
    n_anchor = _anchor_count(env.num_envs)
    if n_anchor <= 0:
        empty = ids[:0]
        return ids, empty, ids
    mask = ids < n_anchor
    return ids, ids[mask], ids[~mask]


# ---------------------------------------------------------------------------
# 1. S2R Domain Randomization (RANGES['nominal'] + anchor + curriculum scale)
# ---------------------------------------------------------------------------
def _install_s2r_substep_and_delay_hooks(env, max_obs_steps: int, s: float) -> None:
    """Attach per-episode leg action delay (+ jitter) and sub-step obs buffer."""
    if getattr(env, "_sf_s2r_hooks_installed", False):
        return
    env._sf_s2r_hooks_installed = True

    n_anchor = _anchor_count(env.num_envs)
    dt = float(env.physics_dt)
    decimation = int(env.cfg.decimation)
    env._up50_n_nom_envs = n_anchor
    if not hasattr(env, "_sf_s2r_scale"):
        env._sf_s2r_scale = max(0.0, min(1.0, float(s)))
    env._up50_dr_level = float(env._sf_s2r_scale)

    # Patch shared leg DelayBuffer(s) so delay is sampled per-episode + per-policy-step jitter.
    seen_bufs = set()
    leg_bufs = []
    for act in env.scene["robot"].actuators:
        buf = getattr(act, "_delay_buffer", None)
        if buf is None or id(buf) in seen_bufs:
            continue
        seen_bufs.add(id(buf))
        leg_bufs.append(buf)
        buf._sf_base_steps = torch.zeros(buf.batch_size, device=buf.device, dtype=torch.float32)
        buf._sf_env = env
        buf._sf_dt = dt
        buf._sf_decimation = decimation
        buf._sf_n_anchor = n_anchor

        def _sf_update_lags(self=buf) -> None:
            # Refresh once per policy step (every decimation physics substeps).
            tick = (self._step_count % max(self._sf_decimation, 1)) == 0
            if tick.any():
                s_cur = _runtime_s2r_scale(self._sf_env, 1.0)
                jit_steps = float(S2R_NOMINAL["act_jitter_ms"]) * s_cur * 1e-3 / self._sf_dt
                if jit_steps > 0.0:
                    jit = (torch.rand(self.batch_size, device=self.device) * 2.0 - 1.0) * jit_steps
                else:
                    jit = 0.0
                cand = torch.round(self._sf_base_steps + jit).long().clamp(0, self.max_lag)
                if self._sf_n_anchor > 0:
                    cand[: self._sf_n_anchor] = 0
                self._current_lags = torch.where(tick, cand, self._current_lags)
            self._step_count += 1

        buf._update_lags = _sf_update_lags
    env._sf_leg_delay_bufs = leg_bufs
    print(f"[sf] action delay buffers: {len(leg_bufs)} (actuator groups {len(env.scene['robot'].actuators)})", flush=True)

    # Cache actuator defaults & per-episode base limits for battery sag.
    CDR._ensure_actuator_defaults(env)
    for act in env.scene["robot"].actuators:
        if getattr(act, "force_limit", None) is not None:
            act._sf_ep_force_limit = act.default_force_limit.detach().clone()
        if getattr(act, "saturation_effort", None) is not None and hasattr(act, "_up50_default_sat_effort"):
            act._sf_ep_sat_effort = act._up50_default_sat_effort.detach().clone()

    env._sf_battery_drop = torch.zeros(env.num_envs, device=env.device, dtype=torch.float32)
    env._sf_act_delay_ms = torch.zeros(env.num_envs, device=env.device, dtype=torch.float32)
    env._sf_obs_delay_ms = torch.zeros(env.num_envs, device=env.device, dtype=torch.float32)
    env._sf_obs_delay_steps = torch.zeros(env.num_envs, device=env.device, dtype=torch.long)
    env._sf_motor_mean = torch.ones(env.num_envs, device=env.device, dtype=torch.float32)
    env._sf_motor_min = torch.ones(env.num_envs, device=env.device, dtype=torch.float32)
    env._sf_kp_mean = torch.ones(env.num_envs, device=env.device, dtype=torch.float32)
    env._sf_kd_mean = torch.ones(env.num_envs, device=env.device, dtype=torch.float32)
    env._sf_gyro_walk = torch.zeros((env.num_envs, 3), device=env.device, dtype=torch.float32)
    env._sf_last_sensed = None
    env._sf_last_sensed_valid = torch.zeros(env.num_envs, device=env.device, dtype=torch.bool)
    env._sf_sensed_cache_key = None
    env._sf_sensed_cache_val = None

    # Sub-step sensor snapshot buffer for obs_delay_ms (0..10 ms -> 0..max_obs_steps physics ticks).
    if max_obs_steps > 0:
        num_slots = max_obs_steps + 1
        robot = env.scene["robot"]
        nj = robot.num_joints
        env._sf_sub_max = max_obs_steps
        env._sf_sub_idx = 0
        env._sf_sub_q = torch.zeros((num_slots, env.num_envs, nj), device=env.device, dtype=torch.float32)
        env._sf_sub_dq = torch.zeros((num_slots, env.num_envs, nj), device=env.device, dtype=torch.float32)
        env._sf_sub_g = torch.zeros((num_slots, env.num_envs, 3), device=env.device, dtype=torch.float32)
        env._sf_sub_w = torch.zeros((num_slots, env.num_envs, 3), device=env.device, dtype=torch.float32)

        orig_substep = env.metrics_manager.compute_substep

        def _sf_compute_substep() -> None:
            k = env._sf_sub_idx
            start_k = decimation - num_slots
            if k >= start_k:
                slot = k - start_k
                if 0 <= slot < num_slots:
                    env._sf_sub_q[slot] = robot.data.joint_pos
                    env._sf_sub_dq[slot] = robot.data.joint_vel
                    env._sf_sub_g[slot] = robot.data.projected_gravity_b
                    env._sf_sub_w[slot] = env.sim.data.qvel[:, 3:6]
            env._sf_sub_idx = (k + 1) % max(decimation, 1)
            orig_substep()

        env.metrics_manager.compute_substep = _sf_compute_substep


def _sf_s2r_startup(env, env_ids, max_obs_steps: int, s: float) -> None:
    del env_ids
    _install_s2r_substep_and_delay_hooks(env, max_obs_steps=max_obs_steps, s=s)


def _sf_s2r_reset_io_and_act(env, env_ids: torch.Tensor | None, max_obs_steps: int, s: float) -> None:
    _install_s2r_substep_and_delay_hooks(env, max_obs_steps=max_obs_steps, s=s)
    ids, anchor_ids, non_anchor_ids = _split_anchor_ids(env, env_ids)
    if ids.numel() == 0:
        return

    n_anchor = _anchor_count(env.num_envs)
    s_cur = _runtime_s2r_scale(env, s)
    env._up50_n_nom_envs = n_anchor
    env._up50_dr_level = s_cur

    # Tilt misalignment + gyro bias (uses env._up50_dr_level and env._up50_n_nom_envs).
    CDR.sample_imu_faults(
        env, ids,
        tilt_deg=float(S2R_NOMINAL["tilt_bias_deg"]),
        gyro_bias=float(S2R_NOMINAL["gyro_bias"]),
    )

    # PD gain scale (kp_scale, kd_scale) and motor strength scale (anchor envs stay at 1.0).
    kp_lo, kp_hi = S2R_NOMINAL["kp_scale"]
    kd_lo, kd_hi = S2R_NOMINAL["kd_scale"]
    ms_lo, ms_hi = S2R_NOMINAL["motor_strength"]
    if s_cur <= 1e-6:
        # CDR helpers return early when scale==0; restore nominal defaults explicitly.
        for act in env.scene["robot"].actuators:
            if getattr(act, "force_limit", None) is not None and getattr(act, "default_force_limit", None) is not None:
                act.force_limit[ids] = act.default_force_limit[ids]
            if getattr(act, "saturation_effort", None) is not None and hasattr(act, "_up50_default_sat_effort"):
                act.saturation_effort[ids] = act._up50_default_sat_effort[ids]
            if getattr(act, "stiffness", None) is not None and getattr(act, "default_stiffness", None) is not None:
                act.stiffness[ids] = act.default_stiffness[ids]
            if getattr(act, "damping", None) is not None and getattr(act, "default_damping", None) is not None:
                act.damping[ids] = act.default_damping[ids]
        if hasattr(env, "_up50_motor_scale") and env._up50_motor_scale.shape[0] == env.num_envs:
            env._up50_motor_scale[ids] = 1.0
    else:
        CDR.randomize_pd_gains(env, ids, kp_lo=kp_lo, kp_hi=kp_hi, kd_lo=kd_lo, kd_hi=kd_hi)
        CDR.randomize_motor_strength(env, ids, lo=ms_lo, hi=ms_hi)

    # Snapshot episode-baseline torque limits for battery sag & record per-env stats for critic.
    m_ratios, kp_ratios, kd_ratios = [], [], []
    for act in env.scene["robot"].actuators:
        if getattr(act, "force_limit", None) is not None and hasattr(act, "_sf_ep_force_limit"):
            if anchor_ids.numel() > 0:
                act.force_limit[anchor_ids] = act.default_force_limit[anchor_ids]
            act._sf_ep_force_limit[ids] = act.force_limit[ids]
            if getattr(act, "default_force_limit", None) is not None:
                valid_f = act.default_force_limit[0] > 1e-6
                if valid_f.any():
                    m_ratios.append(act._sf_ep_force_limit[ids][:, valid_f] / act.default_force_limit[ids][:, valid_f])
        if getattr(act, "saturation_effort", None) is not None and hasattr(act, "_sf_ep_sat_effort"):
            if anchor_ids.numel() > 0 and hasattr(act, "_up50_default_sat_effort"):
                act.saturation_effort[anchor_ids] = act._up50_default_sat_effort[anchor_ids]
            act._sf_ep_sat_effort[ids] = act.saturation_effort[ids]
        if getattr(act, "stiffness", None) is not None and getattr(act, "default_stiffness", None) is not None:
            valid_kp = act.default_stiffness[0] > 1e-6
            if valid_kp.any():
                kp_ratios.append(act.stiffness[ids][:, valid_kp] / act.default_stiffness[ids][:, valid_kp])
        if getattr(act, "damping", None) is not None and getattr(act, "default_damping", None) is not None:
            valid_kd = act.default_damping[0] > 1e-6
            if valid_kd.any():
                kd_ratios.append(act.damping[ids][:, valid_kd] / act.default_damping[ids][:, valid_kd])
    if m_ratios:
        mr = torch.cat(m_ratios, dim=1)
        env._sf_motor_mean[ids] = mr.mean(dim=1)
        env._sf_motor_min[ids] = mr.min(dim=1).values
    if kp_ratios:
        env._sf_kp_mean[ids] = torch.cat(kp_ratios, dim=1).mean(dim=1)
    if kd_ratios:
        env._sf_kd_mean[ids] = torch.cat(kd_ratios, dim=1).mean(dim=1)

    # Battery sag drop [0, 0.10] * s_cur.
    drop_lo, drop_hi = S2R_NOMINAL["battery_drop"]
    if non_anchor_ids.numel() > 0:
        env._sf_battery_drop[non_anchor_ids] = (
            drop_lo + torch.rand(non_anchor_ids.numel(), device=env.device) * (drop_hi - drop_lo)
        ) * s_cur
    if anchor_ids.numel() > 0:
        env._sf_battery_drop[anchor_ids] = 0.0

    # Reset gyro random walk & last sensed dropout state.
    env._sf_gyro_walk[ids] = 0.0
    env._sf_last_sensed_valid[ids] = False
    env._sf_sensed_cache_key = None

    # Leg action delay base [0, 20] ms * s_cur.
    dt = float(env.physics_dt)
    ad_lo, ad_hi = S2R_NOMINAL["act_delay_ms"]
    if non_anchor_ids.numel() > 0:
        ad_ms = (ad_lo + torch.rand(non_anchor_ids.numel(), device=env.device) * (ad_hi - ad_lo)) * s_cur
        env._sf_act_delay_ms[non_anchor_ids] = ad_ms
    if anchor_ids.numel() > 0:
        env._sf_act_delay_ms[anchor_ids] = 0.0
    for buf in getattr(env, "_sf_leg_delay_bufs", ()):
        buf._sf_base_steps[ids] = env._sf_act_delay_ms[ids] * 1e-3 / dt

    # Observation delay [0, 10] ms * s_cur (in physics substeps).
    od_lo, od_hi = S2R_NOMINAL["obs_delay_ms"]
    if non_anchor_ids.numel() > 0:
        od_ms = (od_lo + torch.rand(non_anchor_ids.numel(), device=env.device) * (od_hi - od_lo)) * s_cur
        env._sf_obs_delay_ms[non_anchor_ids] = od_ms
    if anchor_ids.numel() > 0:
        env._sf_obs_delay_ms[anchor_ids] = 0.0
    if max_obs_steps > 0:
        env._sf_obs_delay_steps[ids] = torch.round(env._sf_obs_delay_ms[ids] * 1e-3 / dt).long().clamp(0, max_obs_steps)


def _sf_s2r_battery_sag_step(env, env_ids) -> None:
    del env_ids
    drop = getattr(env, "_sf_battery_drop", None)
    if drop is None:
        return
    t = env.episode_length_buf.float() * float(env.step_dt)
    ramp_s = max(float(S2R_NOMINAL["battery_ramp_s"]), 1e-6)
    sag = 1.0 - drop * torch.clamp(t / ramp_s, 0.0, 1.0)
    sag_col = sag.unsqueeze(1)
    for act in env.scene["robot"].actuators:
        if getattr(act, "force_limit", None) is not None and hasattr(act, "_sf_ep_force_limit"):
            act.force_limit[:] = act._sf_ep_force_limit * sag_col
        if getattr(act, "saturation_effort", None) is not None and hasattr(act, "_sf_ep_sat_effort"):
            act.saturation_effort[:] = act._sf_ep_sat_effort * sag_col


def _make_s2r_physics_events(env_cfg, s: float, mu_min: float) -> None:
    from mjlab.envs.mdp import dr as mj_dr
    from mjlab.managers.event_manager import EventTermCfg, RecomputeLevel, requires_model_fields
    from mjlab.managers.scene_entity_config import SceneEntityCfg

    @requires_model_fields("dof_damping")
    def sf_dof_damping(env, env_ids, leg_cfg: SceneEntityCfg, wheel_cfg: SceneEntityCfg, scale: float):
        cur_s = _runtime_s2r_scale(env, scale)
        _, anchor_ids, non_anchor_ids = _split_anchor_ids(env, env_ids)
        ld_lo, ld_hi = S2R_NOMINAL["leg_damping"]
        wd_lo, wd_hi = S2R_NOMINAL["wheel_damping"]
        if non_anchor_ids.numel() > 0:
            mj_dr.joint_damping(env, non_anchor_ids, ranges=(ld_lo * cur_s, ld_hi * cur_s),
                                operation="add", asset_cfg=leg_cfg)
            mj_dr.joint_damping(env, non_anchor_ids, ranges=(wd_lo * cur_s, wd_hi * cur_s),
                                operation="add", asset_cfg=wheel_cfg)
        if anchor_ids.numel() > 0:
            mj_dr.joint_damping(env, anchor_ids, ranges=(0.0, 0.0), operation="add", asset_cfg=leg_cfg)
            mj_dr.joint_damping(env, anchor_ids, ranges=(0.0, 0.0), operation="add", asset_cfg=wheel_cfg)

    @requires_model_fields("dof_frictionloss")
    def sf_dof_friction(env, env_ids, leg_cfg: SceneEntityCfg, wheel_cfg: SceneEntityCfg, scale: float):
        cur_s = _runtime_s2r_scale(env, scale)
        _, anchor_ids, non_anchor_ids = _split_anchor_ids(env, env_ids)
        lf_lo, lf_hi = S2R_NOMINAL["leg_friction"]
        wf_lo, wf_hi = S2R_NOMINAL["wheel_friction"]
        if non_anchor_ids.numel() > 0:
            mj_dr.joint_friction(env, non_anchor_ids, ranges=(lf_lo * cur_s, lf_hi * cur_s),
                                 operation="add", asset_cfg=leg_cfg)
            mj_dr.joint_friction(env, non_anchor_ids, ranges=(wf_lo * cur_s, wf_hi * cur_s),
                                 operation="add", asset_cfg=wheel_cfg)
        if anchor_ids.numel() > 0:
            mj_dr.joint_friction(env, anchor_ids, ranges=(0.0, 0.0), operation="add", asset_cfg=leg_cfg)
            mj_dr.joint_friction(env, anchor_ids, ranges=(0.0, 0.0), operation="add", asset_cfg=wheel_cfg)

    @requires_model_fields("geom_friction")
    def sf_foot_friction(env, env_ids, asset_cfg: SceneEntityCfg, scale: float, mu_floor: float):
        cur_s = _runtime_s2r_scale(env, scale)
        _, anchor_ids, non_anchor_ids = _split_anchor_ids(env, env_ids)
        fs_lo, fs_hi = S2R_NOMINAL["friction_scale"]
        rs_lo, rs_hi = S2R_NOMINAL["rolling_scale"]
        mu_r = CDR._lerp_band(0.8, min(mu_floor, 0.8 * fs_lo), max(1.0, 0.8 * fs_hi), cur_s)
        tor_r = CDR._lerp_band(0.02, 0.008, 0.03, cur_s)
        rol_r = CDR._lerp_band(0.01, 0.01 * rs_lo, 0.01 * rs_hi, cur_s)
        if non_anchor_ids.numel() > 0:
            mj_dr.geom_friction(
                env, non_anchor_ids,
                ranges={0: mu_r, 1: tor_r, 2: rol_r},
                operation="abs", axes=[0, 1, 2], shared_random=True, asset_cfg=asset_cfg,
            )
        if anchor_ids.numel() > 0:
            mj_dr.geom_friction(
                env, anchor_ids,
                ranges={0: (0.8, 0.8), 1: (0.02, 0.02), 2: (0.01, 0.01)},
                operation="abs", axes=[0, 1, 2], shared_random=True, asset_cfg=asset_cfg,
            )

    @requires_model_fields("body_mass", "body_ipos", "body_inertia", "body_iquat", recompute=RecomputeLevel.set_const)
    def sf_base_inertia(env, env_ids, asset_cfg: SceneEntityCfg, scale: float):
        cur_s = _runtime_s2r_scale(env, scale)
        _, anchor_ids, non_anchor_ids = _split_anchor_ids(env, env_ids)
        m_lo, m_hi = S2R_NOMINAL["mass_kg"]
        c_lo, c_hi = S2R_NOMINAL["com_cm"]
        a_lo = CDR.mass_delta_to_alpha(m_lo * cur_s)
        a_hi = CDR.mass_delta_to_alpha(m_hi * cur_s)
        com_r = (c_lo * 0.01 * cur_s, c_hi * 0.01 * cur_s)
        if non_anchor_ids.numel() > 0:
            mj_dr.pseudo_inertia(
                env, non_anchor_ids,
                alpha_range=(a_lo, a_hi), t1_range=com_r, t2_range=com_r, t3_range=com_r,
                asset_cfg=asset_cfg,
            )
        if anchor_ids.numel() > 0:
            mj_dr.pseudo_inertia(
                env, anchor_ids,
                alpha_range=(0.0, 0.0), t1_range=(0.0, 0.0), t2_range=(0.0, 0.0), t3_range=(0.0, 0.0),
                asset_cfg=asset_cfg,
            )

    def sf_encoder_bias(env, env_ids, asset_cfg: SceneEntityCfg, scale: float):
        cur_s = _runtime_s2r_scale(env, scale)
        _, anchor_ids, non_anchor_ids = _split_anchor_ids(env, env_ids)
        eb = float(S2R_NOMINAL["encoder_bias"]) * cur_s
        if non_anchor_ids.numel() > 0:
            mj_dr.encoder_bias(env, non_anchor_ids, bias_range=(-eb, eb), asset_cfg=asset_cfg)
        if anchor_ids.numel() > 0:
            env.scene[asset_cfg.name].data.encoder_bias[anchor_ids] = 0.0

    leg_cfg = SceneEntityCfg("robot", joint_names=(".*_hip_joint", ".*_thigh_joint", ".*_calf_joint"))
    wheel_cfg = SceneEntityCfg("robot", joint_names=(".*_wheel_joint",))
    wheel_geom_cfg = SceneEntityCfg("robot", geom_names=("FL_wheel_collision", "FR_wheel_collision",
                                                         "RL_wheel_collision", "RR_wheel_collision"))
    base_cfg = SceneEntityCfg("robot", body_names=("base",))
    all_j_cfg = SceneEntityCfg("robot")

    env_cfg.events["sf_dof_damping"] = EventTermCfg(
        func=sf_dof_damping, mode="reset",
        params={"leg_cfg": leg_cfg, "wheel_cfg": wheel_cfg, "scale": s},
    )
    env_cfg.events["sf_dof_friction"] = EventTermCfg(
        func=sf_dof_friction, mode="reset",
        params={"leg_cfg": leg_cfg, "wheel_cfg": wheel_cfg, "scale": s},
    )
    env_cfg.events["foot_friction"] = EventTermCfg(
        func=sf_foot_friction, mode="reset",
        params={"asset_cfg": wheel_geom_cfg, "scale": s, "mu_floor": float(mu_min)},
    )
    env_cfg.events["base_inertia"] = EventTermCfg(
        func=sf_base_inertia, mode="reset",
        params={"asset_cfg": base_cfg, "scale": s},
    )
    env_cfg.events["encoder_bias"] = EventTermCfg(
        func=sf_encoder_bias, mode="reset",
        params={"asset_cfg": all_j_cfg, "scale": s},
    )

    solref_raw = os.environ.get("SF_SOLREF_RANGE", "").strip()
    if solref_raw:
        sr_lo, sr_hi = _parse_env_range("SF_SOLREF_RANGE", "0.01,0.03")
        from mjlab.envs.mdp.dr._core import _get_entity_indices, _select_default_values

        @requires_model_fields("geom_solref")
        def sf_wheel_solref(env, env_ids, asset_cfg: SceneEntityCfg, scale: float, lo: float, hi: float):
            cur_s = _runtime_s2r_scale(env, scale)
            _, anchor_ids, non_anchor_ids = _split_anchor_ids(env, env_ids)
            asset = env.scene[asset_cfg.name]
            gids = _get_entity_indices(asset.indexing, asset_cfg, "geom", False).to(env.device, dtype=torch.long)
            if non_anchor_ids.numel() > 0:
                sr_r = CDR._lerp_band(0.02, lo, hi, cur_s)
                vals = sr_r[0] + torch.rand((non_anchor_ids.numel(), 1), device=env.device, dtype=torch.float32) * (sr_r[1] - sr_r[0])
                eg, gg = torch.meshgrid(non_anchor_ids, gids, indexing="ij")
                env.sim.model.geom_solref[eg, gg, 0] = vals.expand(-1, gids.numel())
            if anchor_ids.numel() > 0:
                eg_a, gg_a = torch.meshgrid(anchor_ids, gids, indexing="ij")
                def_sr = _select_default_values(env, "geom_solref", anchor_ids.to(torch.int), gids.to(torch.int))
                env.sim.model.geom_solref[eg_a, gg_a, 0] = def_sr[..., 0]

        env_cfg.events["sf_wheel_solref"] = EventTermCfg(
            func=sf_wheel_solref, mode="reset",
            params={"asset_cfg": wheel_geom_cfg, "scale": s, "lo": float(sr_lo), "hi": float(sr_hi)},
        )
        print(f"[sf] wheel_solref ON: range=({sr_lo:.3f}, {sr_hi:.3f})", flush=True)


def _sf_sensed_frame(env, s: float) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute (base_ang_vel, projected_gravity, joint_pos_rel_no_wheel, joint_vel_rel) with S2R faults."""
    from mjlab.tasks.velocity import mdp as mjlab_mdp

    robot = env.scene["robot"]
    w_live = mjlab_mdp.builtin_sensor(env, sensor_name="robot/imu_ang_vel")
    g_live = mjlab_mdp.projected_gravity(env)
    q_live = robot.data.joint_pos
    dq_live = robot.data.joint_vel

    # Before ObservationManager finishes _prepare_terms(), return clean uncached shapes.
    if not hasattr(env, "observation_manager") or not getattr(env, "_sf_s2r_hooks_installed", False):
        q_rel = q_live - robot.data.default_joint_pos
        return w_live, g_live, q_rel, dq_live - robot.data.default_joint_vel

    # Cache per step + reset state so the 4 actor obs terms share one consistent sensor snapshot.
    ep_len = env.episode_length_buf
    key = (int(env.common_step_counter), int(env._sim_step_counter), int((ep_len == 0).sum().item()))
    if env._sf_sensed_cache_key == key and env._sf_sensed_cache_val is not None:
        return env._sf_sensed_cache_val

    s_cur = _runtime_s2r_scale(env, s)
    w, g, q, dq = w_live, g_live, q_live, dq_live

    # Observation delay (0..10 ms) from sub-step ring buffer for envs past step 0.
    max_obs = int(getattr(env, "_sf_sub_max", 0))
    if max_obs > 0 and hasattr(env, "_sf_obs_delay_steps"):
        d = env._sf_obs_delay_steps
        oj = float(S2R_NOMINAL["obs_jitter_ms"]) * s_cur * 1e-3 / float(env.physics_dt)
        if oj >= 0.5:                                   # per-step observation-age jitter (non-anchor envs)
            j = torch.randint(-int(round(oj)), int(round(oj)) + 1, (env.num_envs,), device=env.device)
            if getattr(env, "_up50_n_nom_envs", 0) > 0:
                j[: env._up50_n_nom_envs] = 0
            d = (d + j).clamp(0, max_obs)
        use_del = (d > 0) & (ep_len > 0)
        if use_del.any():
            slot = (max_obs - d).clamp(0, max_obs)
            idx = torch.arange(env.num_envs, device=env.device)
            w_del = env._sf_sub_w[slot, idx]
            g_del = env._sf_sub_g[slot, idx]
            q_del = env._sf_sub_q[slot, idx]
            dq_del = env._sf_sub_dq[slot, idx]
            m3 = use_del.unsqueeze(1)
            w = torch.where(m3, w_del, w)
            g = torch.where(m3, g_del, g)
            q = torch.where(m3, q_del, q)
            dq = torch.where(m3, dq_del, dq)

    # Mount misalignment (rotates gyro & projected gravity identically).
    rm_t = getattr(env, "_up50_imu_RmT", None)
    if rm_t is not None:
        w = torch.bmm(rm_t, w.unsqueeze(-1)).squeeze(-1)
        g = torch.bmm(rm_t, g.unsqueeze(-1)).squeeze(-1)

    n_anchor = int(getattr(env, "_up50_n_nom_envs", 0))
    non_anchor = torch.arange(env.num_envs, device=env.device) >= n_anchor

    # Gyro bias + walk + white noise (anchor envs kept exact 0).
    gb = getattr(env, "_up50_gyro_bias", None)
    if gb is not None:
        w = w + gb
    walk_std = float(S2R_NOMINAL["gyro_walk"]) * s_cur
    if walk_std > 0.0:
        step_w = torch.randn_like(w) * walk_std
        step_w = torch.where(non_anchor.unsqueeze(1), step_w, torch.zeros_like(step_w))
        env._sf_gyro_walk = env._sf_gyro_walk + step_w
        w = w + env._sf_gyro_walk
    g_std = float(S2R_NOMINAL["gyro_noise"]) * s_cur
    if g_std > 0.0:
        gn = torch.randn_like(w) * g_std
        w = w + torch.where(non_anchor.unsqueeze(1), gn, torch.zeros_like(gn))

    # Joint encoder bias + white noise + quantisation (wheels remain zeroed).
    eb = getattr(robot.data, "encoder_bias", None)
    if eb is not None:
        q = q + eb
    jp_std = float(S2R_NOMINAL["jpos_noise"]) * s_cur
    if jp_std > 0.0:
        jn = torch.randn_like(q) * jp_std
        q = q + torch.where(non_anchor.unsqueeze(1), jn, torch.zeros_like(jn))
    jp_q = float(S2R_NOMINAL["jpos_quant"]) * s_cur
    if jp_q > 0.0:
        q_quant = torch.round(q / jp_q) * jp_q
        q = torch.where(non_anchor.unsqueeze(1), q_quant, q)

    q_rel = (q - robot.data.default_joint_pos).clone()
    wcols = getattr(env, "_sf_wheel_cols", None)
    if wcols is None:
        import re
        pat = re.compile(r".*_wheel_joint")
        wcols = [i for i, nm in enumerate(robot.joint_names) if pat.fullmatch(nm)]
        env._sf_wheel_cols = wcols
    if wcols:
        q_rel[:, wcols] = 0.0

    # Joint velocity relative + white noise.
    dq_rel = dq - robot.data.default_joint_vel
    jv_std = float(S2R_NOMINAL["jvel_noise"]) * s_cur
    if jv_std > 0.0:
        vn = torch.randn_like(dq_rel) * jv_std
        dq_rel = dq_rel + torch.where(non_anchor.unsqueeze(1), vn, torch.zeros_like(vn))

    # Sensor frame dropout (repeat last sensed frame with prob obs_dropout * s_cur).
    p_drop = float(S2R_NOMINAL["obs_dropout"]) * s_cur
    if p_drop > 0.0 and env._sf_last_sensed is not None:
        drop_mask = (torch.rand(env.num_envs, device=env.device) < p_drop) & non_anchor & (ep_len > 0) & env._sf_last_sensed_valid
        nb = int(S2R_NOMINAL["drop_burst"])
        if nb > 1:                                      # bursts: a started drop repeats for 0..nb-1 more steps
            left = getattr(env, "_sf_drop_left", None)
            if left is None or left.shape[0] != env.num_envs:
                left = torch.zeros(env.num_envs, device=env.device, dtype=torch.long); env._sf_drop_left = left
            left[ep_len == 0] = 0
            cont = (left > 0) & env._sf_last_sensed_valid
            new = drop_mask & ~cont
            left[cont] -= 1
            left[new] = torch.randint(0, nb, (int(new.sum().item()),), device=env.device)
            drop_mask = drop_mask | cont
        if drop_mask.any():
            m = drop_mask.unsqueeze(1)
            lw, lg, lq, ldq = env._sf_last_sensed
            w = torch.where(m, lw, w)
            g = torch.where(m, lg, g)
            q_rel = torch.where(m, lq, q_rel)
            dq_rel = torch.where(m, ldq, dq_rel)

    env._sf_last_sensed = (w.detach().clone(), g.detach().clone(), q_rel.detach().clone(), dq_rel.detach().clone())
    env._sf_last_sensed_valid[:] = True
    env._sf_sensed_cache_key = key
    env._sf_sensed_cache_val = (w, g, q_rel, dq_rel)
    return env._sf_sensed_cache_val


def _install_s2r_dr(env_cfg, s: float, mu_min: float, s_max: float | None = None) -> None:
    from mjlab.managers.event_manager import EventTermCfg

    s_buf = max(s, s_max) if s_max is not None else s
    dt = float(env_cfg.sim.mujoco.timestep)
    need_act_steps = int(math.ceil((float(S2R_NOMINAL["act_delay_ms"][1]) + float(S2R_NOMINAL["act_jitter_ms"])) * s_buf * 1e-3 / dt))
    for act_cfg in env_cfg.scene.entities["robot"].articulation.actuators:
        # wheels share the command bus with the legs on real hardware; the test bench delays all 16 targets
        if any("wheel" in p for p in act_cfg.target_names_expr) and os.environ.get("SF_WHEEL_DELAY", "0") != "1":
            continue
        if act_cfg.delay_max_lag < need_act_steps:
            act_cfg.delay_max_lag = need_act_steps

    max_obs_steps = int(round((float(S2R_NOMINAL["obs_delay_ms"][1]) + float(S2R_NOMINAL["obs_jitter_ms"])) * s_buf * 1e-3 / dt))
    dec_ = int(env_cfg.decimation)
    if max_obs_steps > dec_ - 1:                    # the sub-step ring only covers the current policy period
        print(f"[sf] WARNING obs delay + jitter needs {max_obs_steps} substeps > {dec_ - 1}: clamped (delays >= one policy period are not supported)", flush=True)
        max_obs_steps = dec_ - 1

    env_cfg.events["sf_s2r_startup"] = EventTermCfg(
        func=_sf_s2r_startup, mode="startup",
        params={"max_obs_steps": max_obs_steps, "s": s},
    )
    env_cfg.events["sf_s2r_reset_io_act"] = EventTermCfg(
        func=_sf_s2r_reset_io_and_act, mode="reset",
        params={"max_obs_steps": max_obs_steps, "s": s},
    )
    env_cfg.events["sf_s2r_battery_sag"] = EventTermCfg(
        func=_sf_s2r_battery_sag_step, mode="step",
        params={},
    )
    _make_s2r_physics_events(env_cfg, s=s, mu_min=mu_min)

    # Wire actor sensor terms through _sf_sensed_frame (keep 360-d layout and critic untouched).
    actor_terms = env_cfg.observations["actor"].terms
    if "base_ang_vel" in actor_terms:
        def sf_base_ang_vel(env) -> torch.Tensor:
            return _sf_sensed_frame(env, s)[0]
        actor_terms["base_ang_vel"].func = sf_base_ang_vel
        actor_terms["base_ang_vel"].params = {}
        actor_terms["base_ang_vel"].noise = None
    if "projected_gravity" in actor_terms:
        def sf_projected_gravity(env) -> torch.Tensor:
            return _sf_sensed_frame(env, s)[1]
        actor_terms["projected_gravity"].func = sf_projected_gravity
        actor_terms["projected_gravity"].params = {}
    if "joint_pos" in actor_terms:
        def sf_joint_pos(env) -> torch.Tensor:
            return _sf_sensed_frame(env, s)[2]
        actor_terms["joint_pos"].func = sf_joint_pos
        actor_terms["joint_pos"].params = {}
        actor_terms["joint_pos"].noise = None
    if "joint_vel" in actor_terms:
        def sf_joint_vel(env) -> torch.Tensor:
            return _sf_sensed_frame(env, s)[3]
        actor_terms["joint_vel"].func = sf_joint_vel
        actor_terms["joint_vel"].params = {}
        actor_terms["joint_vel"].noise = None

    print(f"[sf] s2r_dr ON: scale={s:.2f} (buf_scale={s_buf:.2f}), anchor={float(SF.s2r_anchor):.2f}, "
          f"act_delay_steps={need_act_steps}, obs_delay_steps={max_obs_steps}", flush=True)


# ---------------------------------------------------------------------------
# 1b. Episode Payload Randomisation (SF_PAYLOAD_P/KG/DZ/DX/ANCHOR)
# ---------------------------------------------------------------------------
def _parse_env_range(name: str, default: str) -> tuple[float, float]:
    raw = os.environ.get(name, default).strip()
    if "," in raw:
        a, b = raw.split(",", 1)
        lo, hi = float(a.strip()), float(b.strip())
    else:
        lo = hi = float(raw)
    return (min(lo, hi), max(lo, hi))


def _read_payload_cfg() -> dict:
    p = max(0.0, min(1.0, float(os.environ.get("SF_PAYLOAD_P", "0") or 0)))
    kg_lo, kg_hi = _parse_env_range("SF_PAYLOAD_KG", "3,10")
    kg_lo = max(0.0, kg_lo)
    kg_hi = max(kg_lo, kg_hi)
    dz_lo, dz_hi = _parse_env_range("SF_PAYLOAD_DZ", "0.07")
    dx_lo, dx_hi = _parse_env_range("SF_PAYLOAD_DX", "-0.05,0.05")
    dy_lo, dy_hi = _parse_env_range("SF_PAYLOAD_DY", "0.0,0.0")
    inertia_k = max(0.0, float(os.environ.get("SF_PAYLOAD_INERTIA", "0.0") or 0.0))
    anch_raw = os.environ.get("SF_PAYLOAD_ANCHOR", "0").strip().lower()
    allow_anchor = anch_raw in ("1", "true", "yes") or (anch_raw.isdigit() and int(anch_raw) != 0)
    return {
        "p": p,
        "kg_range": (kg_lo, kg_hi),
        "dz_range": (dz_lo, dz_hi),
        "dx_range": (dx_lo, dx_hi),
        "dy_range": (dy_lo, dy_hi),
        "inertia_k": inertia_k,
        "allow_anchor": allow_anchor,
    }


def _install_payload_dr(env_cfg, pay_cfg: dict) -> None:
    """Add per-episode base payload randomisation composing on top of base_inertia."""
    from mjlab.envs.mdp.dr._core import _get_entity_indices, _select_default_values
    from mjlab.envs.mdp.dr.body import _decompose_pseudo_inertia_J, _reconstruct_pseudo_inertia_J
    from mjlab.managers.event_manager import EventTermCfg, RecomputeLevel, requires_model_fields
    from mjlab.managers.scene_entity_config import SceneEntityCfg

    # Drop disabled interval base_inertia (zero_frac=1.0) so it does not wipe payload mid-episode.
    if "base_inertia" in env_cfg.events and env_cfg.events["base_inertia"].mode == "interval":
        zf = float(env_cfg.events["base_inertia"].params.get("zero_frac", 0.0))
        if zf >= 1.0:
            env_cfg.events.pop("base_inertia", None)

    has_reset_base_inertia = (
        "base_inertia" in env_cfg.events and env_cfg.events["base_inertia"].mode == "reset"
    )

    @requires_model_fields("body_mass", "body_ipos", "body_inertia", "body_iquat", recompute=RecomputeLevel.set_const)
    def sf_payload(
        env,
        env_ids: torch.Tensor | None,
        asset_cfg: SceneEntityCfg,
        p: float,
        kg_range: tuple[float, float],
        dz_range: tuple[float, float],
        dx_range: tuple[float, float],
        dy_range: tuple[float, float],
        inertia_k: float,
        allow_anchor: bool,
        reset_to_default: bool,
    ) -> None:
        if env_ids is None:
            ids = torch.arange(env.num_envs, device=env.device, dtype=torch.long)
        else:
            ids = env_ids.to(env.device, dtype=torch.long)
        if ids.numel() == 0:
            return

        if not hasattr(env, "_sf_payload_kg") or env._sf_payload_kg.shape[0] != env.num_envs:
            env._sf_payload_kg = torch.zeros(env.num_envs, device=env.device, dtype=torch.float32)
            env._sf_payload_dx = torch.zeros(env.num_envs, device=env.device, dtype=torch.float32)
            env._sf_payload_dy = torch.zeros(env.num_envs, device=env.device, dtype=torch.float32)
            env._sf_payload_dz = torch.zeros(env.num_envs, device=env.device, dtype=torch.float32)
        env._sf_payload_kg[ids] = 0.0
        env._sf_payload_dx[ids] = 0.0
        env._sf_payload_dy[ids] = 0.0
        env._sf_payload_dz[ids] = 0.0

        asset = env.scene[asset_cfg.name]
        body_ids = _get_entity_indices(asset.indexing, asset_cfg, "body", False).to(env.device, dtype=torch.long)

        if reset_to_default:
            id_int = ids.to(dtype=torch.int)
            b_int = body_ids.to(dtype=torch.int)
            eg_all, bg_all = torch.meshgrid(ids, body_ids, indexing="ij")
            env.sim.model.body_mass[eg_all, bg_all] = _select_default_values(env, "body_mass", id_int, b_int)
            env.sim.model.body_ipos[eg_all, bg_all] = _select_default_values(env, "body_ipos", id_int, b_int)
            env.sim.model.body_inertia[eg_all, bg_all] = _select_default_values(env, "body_inertia", id_int, b_int)
            env.sim.model.body_iquat[eg_all, bg_all] = _select_default_values(env, "body_iquat", id_int, b_int)

        elig = ids if allow_anchor else _split_anchor_ids(env, ids)[2]
        if elig.numel() == 0:
            return

        pay_ids = elig[torch.rand(elig.numel(), device=env.device) < float(p)]
        k = pay_ids.numel()
        if k == 0:
            return

        kg_lo, kg_hi = float(kg_range[0]), float(kg_range[1])
        dx_lo, dx_hi = float(dx_range[0]), float(dx_range[1])
        dy_lo, dy_hi = float(dy_range[0]), float(dy_range[1])
        dz_lo, dz_hi = float(dz_range[0]), float(dz_range[1])
        m = kg_lo + torch.rand(k, device=env.device, dtype=torch.float32) * (kg_hi - kg_lo)
        dx = dx_lo + torch.rand(k, device=env.device, dtype=torch.float32) * (dx_hi - dx_lo)
        dy = dy_lo + torch.rand(k, device=env.device, dtype=torch.float32) * (dy_hi - dy_lo)
        dz_t = dz_lo + torch.rand(k, device=env.device, dtype=torch.float32) * (dz_hi - dz_lo)

        env._sf_payload_kg[pay_ids] = m
        env._sf_payload_dx[pay_ids] = dx
        env._sf_payload_dy[pay_ids] = dy
        env._sf_payload_dz[pay_ids] = dz_t

        eg, bg = torch.meshgrid(pay_ids, body_ids, indexing="ij")
        cur_mass = env.sim.model.body_mass[eg, bg]
        cur_ipos = env.sim.model.body_ipos[eg, bg]
        cur_inertia = env.sim.model.body_inertia[eg, bg]
        cur_iquat = env.sim.model.body_iquat[eg, bg]

        # Payload centre rp = cur_ipos + (dx, dy, dz) in base body frame; add rigid-body pseudo-inertia.
        dr = torch.stack((dx, dy, dz_t), dim=-1).unsqueeze(1)
        rp = cur_ipos + dr.to(dtype=cur_ipos.dtype)
        J_base = _reconstruct_pseudo_inertia_J(cur_mass, cur_ipos, cur_inertia, cur_iquat)
        v = torch.cat((rp, torch.ones((k, rp.shape[1], 1), device=env.device, dtype=rp.dtype)), dim=-1)
        J_pay = m.view(k, 1, 1, 1).to(dtype=J_base.dtype) * (v.unsqueeze(-1) * v.unsqueeze(-2))
        if float(inertia_k) > 0.0:
            # Isotropic CoM inertia I_c = (m * inertia_k) * I_3 -> adds 0.5 * m * inertia_k to Sigma diagonal
            diag_add = 0.5 * m.view(k, 1).to(dtype=J_base.dtype) * float(inertia_k)
            J_pay[..., 0, 0] = J_pay[..., 0, 0] + diag_add
            J_pay[..., 1, 1] = J_pay[..., 1, 1] + diag_add
            J_pay[..., 2, 2] = J_pay[..., 2, 2] + diag_add
        mass_new, ipos_new, inertia_new, iquat_new = _decompose_pseudo_inertia_J(J_base + J_pay)

        env.sim.model.body_mass[eg, bg] = mass_new
        env.sim.model.body_ipos[eg, bg] = ipos_new
        env.sim.model.body_inertia[eg, bg] = inertia_new
        env.sim.model.body_iquat[eg, bg] = iquat_new

    base_cfg = SceneEntityCfg("robot", body_names=("base",))
    env_cfg.events["sf_payload"] = EventTermCfg(
        func=sf_payload,
        mode="reset",
        params={
            "asset_cfg": base_cfg,
            "p": float(pay_cfg["p"]),
            "kg_range": pay_cfg["kg_range"],
            "dz_range": pay_cfg["dz_range"],
            "dx_range": pay_cfg["dx_range"],
            "dy_range": pay_cfg["dy_range"],
            "inertia_k": float(pay_cfg["inertia_k"]),
            "allow_anchor": bool(pay_cfg["allow_anchor"]),
            "reset_to_default": not has_reset_base_inertia,
        },
    )
    kg_lo, kg_hi = pay_cfg["kg_range"]
    dx_lo, dx_hi = pay_cfg["dx_range"]
    dy_lo, dy_hi = pay_cfg["dy_range"]
    dz_lo, dz_hi = pay_cfg["dz_range"]
    print(
        f"[sf] payload ON: p={pay_cfg['p']:.2f}, kg={kg_lo:g}-{kg_hi:g}, "
        f"dx={dx_lo:g}..{dx_hi:g} m, dy={dy_lo:g}..{dy_hi:g} m, dz={dz_lo:g}..{dz_hi:g} m, "
        f"inertia_k={pay_cfg['inertia_k']:g}, anchor={pay_cfg['allow_anchor']}, compose_s2r={has_reset_base_inertia}",
        flush=True,
    )


# ---------------------------------------------------------------------------
# 7. Privileged Critic S2R Parameters (17-d, normalised to ~[-1, 1])
# ---------------------------------------------------------------------------
def make_priv_s2r_obs(mu_min: float):
    """Build critic-only 17-d observation of per-env sampled S2R parameters in ~[-1, 1]."""
    ad_hi = max(float(S2R_NOMINAL["act_delay_ms"][1]), 1e-6)
    od_hi = max(float(S2R_NOMINAL["obs_delay_ms"][1]), 1e-6)
    gb_max = max(float(S2R_NOMINAL["gyro_bias"]), 1e-6)
    tilt_max = max(math.radians(float(S2R_NOMINAL["tilt_bias_deg"])), 1e-6)
    ms_lo, ms_hi = S2R_NOMINAL["motor_strength"]
    ms_mid, ms_half = 0.5 * (ms_lo + ms_hi), max(0.5 * (ms_hi - ms_lo), 1e-6)
    kp_lo, kp_hi = S2R_NOMINAL["kp_scale"]
    kp_mid, kp_half = 0.5 * (kp_lo + kp_hi), max(0.5 * (kp_hi - kp_lo), 1e-6)
    kd_lo, kd_hi = S2R_NOMINAL["kd_scale"]
    kd_mid, kd_half = 0.5 * (kd_lo + kd_hi), max(0.5 * (kd_hi - kd_lo), 1e-6)
    drop_hi = max(float(S2R_NOMINAL["battery_drop"][1]), 1e-6)
    mass_max = max(abs(float(S2R_NOMINAL["mass_kg"][0])), abs(float(S2R_NOMINAL["mass_kg"][1])), 1e-6)
    com_max = max(abs(float(S2R_NOMINAL["com_cm"][0])), abs(float(S2R_NOMINAL["com_cm"][1])), 1e-6) * 0.01
    fs_lo, fs_hi = S2R_NOMINAL["friction_scale"]
    mu_lo = min(float(mu_min), 0.8 * float(fs_lo))
    mu_hi = max(1.0, 0.8 * float(fs_hi))
    mu_span = max(mu_hi - mu_lo, 1e-6)

    def sf_priv_s2r(env) -> torch.Tensor:
        B = env.num_envs
        dev = env.device
        robot = env.scene["robot"]

        act_del = getattr(env, "_sf_act_delay_ms", None)
        if act_del is None or act_del.shape[0] != B:
            act_del_n = torch.full((B, 1), -1.0, device=dev, dtype=torch.float32)
        else:
            act_del_n = (2.0 * (act_del / ad_hi) - 1.0).unsqueeze(1)

        obs_del = getattr(env, "_sf_obs_delay_ms", None)
        if obs_del is None or obs_del.shape[0] != B:
            obs_del_n = torch.full((B, 1), -1.0, device=dev, dtype=torch.float32)
        else:
            obs_del_n = (2.0 * (obs_del / od_hi) - 1.0).unsqueeze(1)

        gb = getattr(env, "_up50_gyro_bias", None)
        gb_n = torch.zeros((B, 3), device=dev, dtype=torch.float32) if (gb is None or gb.shape[0] != B) else (gb / gb_max)

        tilt = getattr(env, "_up50_imu_tilt_rad", None)
        tilt_n = torch.zeros((B, 2), device=dev, dtype=torch.float32) if (tilt is None or tilt.shape[0] != B) else (tilt / tilt_max)

        m_mean = getattr(env, "_sf_motor_mean", None)
        m_min = getattr(env, "_sf_motor_min", None)
        if m_mean is None or m_mean.shape[0] != B:
            m_mean_n = torch.full((B, 1), (1.0 - ms_mid) / ms_half, device=dev, dtype=torch.float32)
            m_min_n = m_mean_n
        else:
            m_mean_n = ((m_mean - ms_mid) / ms_half).unsqueeze(1)
            m_min_n = ((m_min - ms_mid) / ms_half).unsqueeze(1)

        kp_m = getattr(env, "_sf_kp_mean", None)
        kp_n = torch.zeros((B, 1), device=dev, dtype=torch.float32) if (kp_m is None or kp_m.shape[0] != B) else ((kp_m - kp_mid) / kp_half).unsqueeze(1)

        kd_m = getattr(env, "_sf_kd_mean", None)
        kd_n = torch.zeros((B, 1), device=dev, dtype=torch.float32) if (kd_m is None or kd_m.shape[0] != B) else ((kd_m - kd_mid) / kd_half).unsqueeze(1)

        bdrop = getattr(env, "_sf_battery_drop", None)
        bdrop_n = torch.full((B, 1), -1.0, device=dev, dtype=torch.float32) if (bdrop is None or bdrop.shape[0] != B) else (2.0 * (bdrop / drop_hi) - 1.0).unsqueeze(1)

        base_row = getattr(env, "_sf_base_row", None)
        if base_row is None:
            local_idx = list(robot.body_names).index("base")
            base_row = int(robot.indexing.body_ids[local_idx])
            env._sf_base_row = base_row
        def_mass = env.sim.get_default_field("body_mass")
        def_ipos = env.sim.get_default_field("body_ipos")
        mass_n = ((env.sim.model.body_mass[:, base_row] - def_mass[base_row]) / mass_max).unsqueeze(1)
        com_n = (env.sim.model.body_ipos[:, base_row, :] - def_ipos[base_row, :]) / com_max

        wgids = getattr(env, "_sf_wheel_gids", None)
        if wgids is None:
            gnames = ("FL_wheel_collision", "FR_wheel_collision", "RL_wheel_collision", "RR_wheel_collision")
            wgids = robot.indexing.geom_ids[robot.find_geoms(gnames, preserve_order=True)[0]]
            env._sf_wheel_gids = wgids
        mu = env.sim.model.geom_friction[:, wgids, 0].mean(dim=1)
        mu_n = (2.0 * (mu - mu_lo) / mu_span - 1.0).unsqueeze(1)

        pay_dx = getattr(env, "_sf_payload_dx", None)
        pay_dy = getattr(env, "_sf_payload_dy", None)
        pay_dz = getattr(env, "_sf_payload_dz", None)
        pay_kg = getattr(env, "_sf_payload_kg", None)
        pay_dx_n = torch.zeros((B, 1), device=dev, dtype=torch.float32) if (pay_dx is None or pay_dx.shape[0] != B) else (pay_dx / 0.10).unsqueeze(1)
        pay_dy_n = torch.zeros((B, 1), device=dev, dtype=torch.float32) if (pay_dy is None or pay_dy.shape[0] != B) else (pay_dy / 0.10).unsqueeze(1)
        pay_dz_n = torch.zeros((B, 1), device=dev, dtype=torch.float32) if (pay_dz is None or pay_dz.shape[0] != B) else (pay_dz / 0.20).unsqueeze(1)
        pay_kg_n = torch.zeros((B, 1), device=dev, dtype=torch.float32) if (pay_kg is None or pay_kg.shape[0] != B) else (pay_kg / 12.0).unsqueeze(1)

        return torch.cat(
            (
                act_del_n, obs_del_n, gb_n, tilt_n, m_mean_n, m_min_n, kp_n, kd_n, bdrop_n,
                mass_n, com_n, mu_n, pay_dx_n, pay_dy_n, pay_dz_n, pay_kg_n,
            ),
            dim=1,
        )

    return sf_priv_s2r


# ---------------------------------------------------------------------------
# 2. Heading Drift Penalty on True World Yaw Rate
# ---------------------------------------------------------------------------

def yaw_ema_track(env, tau: float = 0.3, std: float = 0.15, vmin: float = 4.0, command_name: str = "twist") -> torch.Tensor:
    """Stride-averaged yaw tracking: exp(-((EMA of true heading rate) - wz_cmd)^2 / std^2), only for vx_cmd >= vmin.
    The instantaneous yaw rate of a bound oscillates +-1.5-2 rad/s per stride, which makes the usual instantaneous
    yaw-tracking reward flat at speed (no gradient toward steering); the EMA removes the stride oscillation."""
    drift_mod = importlib.import_module(f"{TU.TEACHER_PKG}.mjlab.tasks.velocity.mdp.drift")
    wz = drift_mod.true_heading_rate(env.scene["robot"])
    cmd = env.command_manager.get_command(command_name)
    st = getattr(env, "_sf_yema", None)
    step = int(getattr(env, "common_step_counter", 0))
    if st is None or st["ema"].shape[0] != env.num_envs:
        st = {"ema": torch.zeros(env.num_envs, device=env.device), "step": -1}
        env._sf_yema = st
    if st["step"] != step:
        a = float(env.step_dt) / max(float(tau), 1e-3)
        fresh = env.episode_length_buf <= 1
        ema = torch.where(fresh, wz, st["ema"] + a * (wz - st["ema"]))
        st["ema"] = ema.detach(); st["step"] = step
    gate = (cmd[:, 0] >= vmin).float()
    return gate * torch.exp(-torch.square(st["ema"] - cmd[:, 2]) / (std * std))

def heading_drift_penalty(env, k: float = 10.0, command_name: str = "twist") -> torch.Tensor:
    """Integrate true world yaw rate psi_dot on straight commands; penalise min(K*|psi|,1)+0.5*|wz_true|."""
    drift_mod = importlib.import_module(f"{TU.TEACHER_PKG}.mjlab.tasks.velocity.mdp.drift")
    wz_true = drift_mod.true_heading_rate(env.scene["robot"])
    cmd = env.command_manager.get_command(command_name)
    straight = (cmd[:, 0].abs() > 0.3) & (cmd[:, 1].abs() < 0.05) & (cmd[:, 2].abs() < 0.05)

    step = int(getattr(env, "common_step_counter", 0))
    st = getattr(env, "_sf_hd_state", None)
    if st is None or st["psi"].shape[0] != env.num_envs:
        st = {
            "step": -1,
            "psi": torch.zeros(env.num_envs, device=env.device, dtype=torch.float32),
            "prev_cmd": cmd.detach().clone(),
        }
        env._sf_hd_state = st

    if st["step"] != step:
        fresh = (env.episode_length_buf <= 1) | ((cmd - st["prev_cmd"]).abs().max(dim=1).values > 1e-4) | (~straight)
        psi = torch.where(fresh, torch.zeros_like(st["psi"]), st["psi"])
        psi = torch.where(straight, psi + wz_true * float(env.step_dt), torch.zeros_like(psi))
        st["psi"] = psi.detach()
        st["prev_cmd"] = cmd.detach().clone()
        st["step"] = step

    psi_cur = st["psi"]
    pen = torch.clamp(float(k) * psi_cur.abs(), max=1.0) + 0.5 * wz_true.abs()
    return straight.float() * pen


# ---------------------------------------------------------------------------
# 2b. Force-Push Yield Tracking & Strafe-Timed Push Scheduling
# ---------------------------------------------------------------------------
def _sf_push_buffers(env) -> tuple[torch.Tensor, torch.Tensor]:
    """Return (push_dir_w (B, 2), push_active (B,)) stored on env."""
    d = getattr(env, "_sf_push_dir_w", None)
    if d is None or d.shape != (env.num_envs, 2):
        d = torch.zeros((env.num_envs, 2), device=env.device, dtype=torch.float32)
        env._sf_push_dir_w = d
    a = getattr(env, "_sf_push_active", None)
    if a is None or a.shape != (env.num_envs,):
        a = torch.zeros((env.num_envs,), device=env.device, dtype=torch.bool)
        env._sf_push_active = a
    return d, a


def _wrap_force_push_event(env_cfg, push_strafe_p: float) -> None:
    """Wrap RT10's LateralForcePush to store push world direction/active state and time strafe pushes."""
    if "rt_force_push" not in env_cfg.events:
        if push_strafe_p > 0.0:
            print(f"[sf] SF_PUSH_DURING_STRAFE={push_strafe_p} ignored (no rt_force_push event)", flush=True)
        return

    ev = env_cfg.events["rt_force_push"]
    orig_cls = ev.func
    p_strafe = max(0.0, min(1.0, float(push_strafe_p)))

    class SFLateralForcePush(orig_cls):
        """Records horizontal push unit direction on env and optionally times pushes during vy commands."""

        def __init__(self, cfg, env):
            super().__init__(cfg, env)
            self._sf_env = env
            self._sf_seen_vy = False
            self._sf_n_s = 0
            self._sf_n_ns = 0
            _sf_push_buffers(env)

        def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
            super().reset(env_ids)
            env = getattr(self, "_sf_env", None)
            if env is not None:
                d, a = _sf_push_buffers(env)
                age = RT10._push_age(env)
                idx = slice(None) if env_ids is None else env_ids
                d[idx] = 0.0
                a[idx] = False
                age[idx] = 1e3

        def __call__(self, env, env_ids, force_range, torque_range, duration_s, cooldown_s, asset_cfg,
                     body_point_offset=None):
            d, a = _sf_push_buffers(env)
            if hasattr(env, "episode_length_buf"):
                rst = env.episode_length_buf <= 1
                if rst.any():
                    d[rst] = 0.0
                    a[rst] = False

            dt = self._step_dt
            has_vy = None
            if p_strafe > 0.0:
                cmd_vy = env.command_manager.get_command("twist")[:, 1]
                has_vy = cmd_vy.abs() >= 0.08
                if not self._sf_seen_vy and bool(has_vy.any()):
                    self._sf_seen_vy = True
                if self._sf_seen_vy:
                    # Cooldown-ready envs that are not currently active (expired envs get cooldown > 0 in super).
                    elig = (~self._active) & ((self._interval_time_left - dt) <= 0.0)
                    if elig.any():
                        ids_s = (elig & has_vy).nonzero(as_tuple=False).squeeze(-1)
                        ids_ns = (elig & (~has_vy)).nonzero(as_tuple=False).squeeze(-1)
                        k_s, k_ns = len(ids_s), len(ids_ns)
                        held = []
                        if p_strafe >= 1.0:
                            if k_ns > 0:
                                held.append(ids_ns)
                        else:
                            n_tot = self._sf_n_s + self._sf_n_ns
                            fire_s = k_s
                            if n_tot >= 10 and k_s > 0 and (self._sf_n_s / float(n_tot)) > (p_strafe + 0.05):
                                allow_s = max(
                                    0,
                                    int(math.floor((self._sf_n_ns + k_ns) * p_strafe / (1.0 - p_strafe))) - self._sf_n_s,
                                )
                                if allow_s < k_s:
                                    perm_s = ids_s[torch.randperm(k_s, device=self._device)]
                                    held.append(perm_s[allow_s:])
                                    fire_s = allow_s
                            if k_ns > 0:
                                allow_ns = max(
                                    0,
                                    int(round((self._sf_n_s + fire_s) * (1.0 - p_strafe) / p_strafe)) - self._sf_n_ns,
                                )
                                if self._sf_n_s == 0 and fire_s == 0 and bool((self._interval_time_left[ids_ns] < -5.0).any()):
                                    allow_ns = max(allow_ns, 1)
                                if allow_ns < k_ns:
                                    perm_ns = ids_ns[torch.randperm(k_ns, device=self._device)]
                                    held.append(perm_ns[allow_ns:])
                        if held:
                            h_ids = torch.cat(held)
                            self._interval_time_left[h_ids] = dt + 1e-6

            was_active = self._active.clone()
            super().__call__(env, env_ids, force_range, torque_range, duration_s, cooldown_s, asset_cfg,
                             body_point_offset=body_point_offset)
            a.copy_(self._active)
            trig = (~was_active) & self._active
            if trig.any():
                t_ids = trig.nonzero(as_tuple=False).squeeze(-1)
                w_xy = self._asset.data.body_external_wrench[t_ids][:, self._body_ids, :2]
                f_xy = w_xy.mean(dim=1) if w_xy.ndim == 3 else w_xy
                d[t_ids] = f_xy / f_xy.norm(dim=-1, keepdim=True).clamp(min=1e-6)
                if p_strafe > 0.0 and has_vy is not None:
                    n_hit_s = int(has_vy[t_ids].sum().item())
                    self._sf_n_s += n_hit_s
                    self._sf_n_ns += len(t_ids) - n_hit_s

    SFLateralForcePush.__name__ = "SFLateralForcePush"
    ev.func = SFLateralForcePush


def sf_yield_track(
    env,
    v_target: float = 1.0,
    window_s: float = 1.0,
    roll_k: float = 0.05,
    command_name: str = "twist",
) -> torch.Tensor:
    """Reward lateral yielding with a push while upright, plus a small roll-rate penalty during the window."""
    dir_w = getattr(env, "_sf_push_dir_w", None)
    if dir_w is None or dir_w.shape != (env.num_envs, 2):
        return torch.zeros(env.num_envs, device=env.device)

    age = RT10._push_age(env)
    in_win = age < float(window_s)
    active = getattr(env, "_sf_push_active", None)
    if active is not None and active.shape == (env.num_envs,):
        in_win = in_win | active
    if hasattr(env, "episode_length_buf"):
        in_win = in_win & (env.episode_length_buf > 1)

    robot = env.scene["robot"]
    q = robot.data.root_link_quat_w  # (B, 4) w, x, y, z
    yaw = torch.atan2(
        2.0 * (q[:, 0] * q[:, 3] + q[:, 1] * q[:, 2]),
        1.0 - 2.0 * (q[:, 2] ** 2 + q[:, 3] ** 2),
    )
    lat_w = torch.stack((-torch.sin(yaw), torch.cos(yaw)), dim=-1)
    push_lat = (dir_w * lat_w).sum(dim=-1)
    is_lat_push = push_lat.abs() >= 0.3
    push_lat_sgn = torch.sign(push_lat)

    v_lat_w = (robot.data.root_link_lin_vel_w[:, :2] * lat_w).sum(dim=-1)
    cmd_vy = env.command_manager.get_command(command_name)[:, 1]
    v_lat_world_along_push = (v_lat_w - cmd_vy) * push_lat_sgn

    upright = (-robot.data.projected_gravity_b[:, 2] > 0.7).float()
    sig2 = float(os.environ.get("SF_YIELD_SIG", "0.5")) ** 2          # kernel width (m/s); 0.5 = original
    rew = torch.exp(-torch.square(v_lat_world_along_push - float(v_target)) / sig2) * upright
    if float(roll_k) > 0.0:
        rew = rew - float(roll_k) * torch.square(robot.data.root_link_ang_vel_b[:, 0])
    return (in_win & is_lat_push).float() * rew


# ---------------------------------------------------------------------------
# 3 & 5. Command Hooks: Lateral Acceleration Clamp + Mid-Episode Speed Jumps
# ---------------------------------------------------------------------------
def _install_command_hooks(env_cfg, lat_acc_max: float, cmd_switch_p: float) -> None:
    cmds_mod = importlib.import_module(f"{TU.TEACHER_PKG}.mjlab.tasks.velocity.mdp.commands")
    old = env_cfg.commands["twist"]
    VelCmdCfgBase = type(old)
    VelCmdBase = getattr(cmds_mod, VelCmdCfgBase.__name__[:-3])

    class SFVelocityCommand(VelCmdBase):
        def __init__(self, cfg, env):
            super().__init__(cfg, env)
            self.is_switch_ep = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
            self.switch_timer = torch.full((self.num_envs,), 1e9, dtype=torch.float32, device=self.device)
            # lane driver (env SF_LANE_DRIVER=p): in a fraction p of episodes the turn command is a closed-loop
            # steering law toward the start lane (same law as the test driver), so the policy learns to correct drift
            self.lane_p = float(os.environ.get("SF_LANE_DRIVER", "0"))
            self.lane_vmin = float(os.environ.get("SF_LANE_VMIN", "3.0"))
            self.is_lane_env = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
            self.lane_need = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
            self.lane_o = torch.zeros(self.num_envs, 3, dtype=torch.float32, device=self.device)   # x0, y0, psi0

        def _clamp_lat_acc(self, env_ids: torch.Tensor | None = None) -> None:
            amax = float(self.cfg.lat_acc_max)
            if amax <= 0.0:
                return
            if env_ids is None:
                wz_cap = amax / self.vel_command_b[:, 0].abs().clamp(min=0.5)
                self.vel_command_b[:, 2] = self.vel_command_b[:, 2].clamp(-wz_cap, wz_cap)
                self.vel_command_w[:, 2] = self.vel_command_b[:, 2]
            else:
                if env_ids.numel() == 0:
                    return
                wz_cap = amax / self.vel_command_b[env_ids, 0].abs().clamp(min=0.5)
                self.vel_command_b[env_ids, 2] = self.vel_command_b[env_ids, 2].clamp(-wz_cap, wz_cap)
                self.vel_command_w[env_ids, 2] = self.vel_command_b[env_ids, 2]

        def _sample_switch_targets(self, ids: torch.Tensor) -> None:
            n = ids.numel()
            if n == 0:
                return
            dev = self.device
            xmax = float(self.cfg.ranges.lin_vel_x[1])
            # Draw across rolling/mid/sprint/low regimes so large jumps occur (e.g. 1.5 -> 6 -> 9.5 -> 2).
            u_reg = torch.rand(n, device=dev)
            lo = torch.where(u_reg < 0.30, 0.5, torch.where(u_reg < 0.60, 2.5, 6.0))
            hi = torch.where(u_reg < 0.30, min(3.0, xmax), torch.where(u_reg < 0.60, min(6.5, xmax), xmax))
            hi = torch.maximum(hi, lo)
            vx_new = lo + torch.rand(n, device=dev) * (hi - lo)
            # stop / reverse targets (env SF_SW_STOP_P, SF_SW_REV_P, SF_REV_MAX): braking from any speed to 0 and
            # backing up were never in the switch episodes, and the deployed gearbox brakes through every gear
            p_stop = float(os.environ.get("SF_SW_STOP_P", "0")); p_rev = float(os.environ.get("SF_SW_REV_P", "0"))
            if p_stop > 0.0 or p_rev > 0.0:
                u2 = torch.rand(n, device=dev)
                rev_max = float(os.environ.get("SF_REV_MAX", "1.5"))
                vx_rev = -(0.3 + torch.rand(n, device=dev) * max(rev_max - 0.3, 0.0))
                vx_new = torch.where(u2 < p_stop, torch.zeros_like(vx_new), vx_new)
                vx_new = torch.where((u2 >= p_stop) & (u2 < p_stop + p_rev), vx_rev, vx_new)
            self.vel_command_b[ids, 0] = vx_new
            self.vel_command_b[ids, 1] = 0.0
            wz_hi = max(abs(float(self.cfg.ranges.ang_vel_z[0])), abs(float(self.cfg.ranges.ang_vel_z[1])))
            do_turn = torch.rand(n, device=dev) < 0.4
            wz_new = (torch.rand(n, device=dev) * 2.0 - 1.0) * wz_hi
            self.vel_command_b[ids, 2] = torch.where(do_turn, wz_new, torch.zeros_like(wz_new))
            self.vel_command_w[ids] = self.vel_command_b[ids]
            self.is_standing_env[ids] = False
            self.is_heading_env[ids] = False
            self._clamp_lat_acc(ids)
            self.switch_timer[ids] = 3.0 + torch.rand(n, device=dev) * 3.0

        def reset(self, env_ids: torch.Tensor | slice | None) -> dict[str, float]:
            p = float(self.cfg.cmd_switch_p)
            if p > 0.0 and isinstance(env_ids, torch.Tensor) and env_ids.numel() > 0:
                self.is_switch_ep[env_ids] = torch.rand(env_ids.numel(), device=self.device) < p
            else:
                if isinstance(env_ids, torch.Tensor):
                    self.is_switch_ep[env_ids] = False
            if self.lane_p > 0.0 and isinstance(env_ids, torch.Tensor) and env_ids.numel() > 0:
                self.is_lane_env[env_ids] = torch.rand(env_ids.numel(), device=self.device) < self.lane_p
                self.lane_need[env_ids] = True
            return super().reset(env_ids)

        def _resample_command(self, env_ids: torch.Tensor) -> None:
            super()._resample_command(env_ids)
            if env_ids.numel() == 0:
                return
            self._clamp_lat_acc(env_ids)
            if float(self.cfg.cmd_switch_p) > 0.0:
                sw = env_ids[self.is_switch_ep[env_ids]]
                if sw.numel() > 0:
                    self._sample_switch_targets(sw)
                    self.time_left[sw] = 1e9

        def compute(self, dt: float) -> None:
            if float(self.cfg.cmd_switch_p) > 0.0 and self.is_switch_ep.any():
                self.time_left[self.is_switch_ep] = 1e9
                self.switch_timer[self.is_switch_ep] -= dt
                due = (self.is_switch_ep & (self.switch_timer <= 0.0)).nonzero(as_tuple=False).flatten()
                if due.numel() > 0:
                    self._sample_switch_targets(due)
                    self.command_counter[due] += 1
            super().compute(dt)
            if self.lane_p > 0.0 and bool(self.is_lane_env.any()):
                d = self.robot.data
                pos = d.root_link_pos_w; q = d.root_link_quat_w                       # quaternion w, x, y, z
                yaw = torch.atan2(2.0 * (q[:, 0] * q[:, 3] + q[:, 1] * q[:, 2]), 1.0 - 2.0 * (q[:, 2] ** 2 + q[:, 3] ** 2))
                nd = self.lane_need
                if bool(nd.any()):
                    self.lane_o[nd, 0] = pos[nd, 0]; self.lane_o[nd, 1] = pos[nd, 1]; self.lane_o[nd, 2] = yaw[nd]
                    self.lane_need[nd] = False
                p0 = self.lane_o[:, 2]
                dpsi = torch.atan2(torch.sin(yaw - p0), torch.cos(yaw - p0))
                off = -torch.sin(p0) * (pos[:, 0] - self.lane_o[:, 0]) + torch.cos(p0) * (pos[:, 1] - self.lane_o[:, 1])
                vx = self.vel_command_b[:, 0]
                amax = float(self.cfg.lat_acc_max) if float(self.cfg.lat_acc_max) > 0.0 else 4.0
                wlim = torch.clamp(amax / vx.abs().clamp(min=0.5), max=0.5)
                wz = torch.maximum(torch.minimum(-1.5 * (dpsi + torch.atan2(off, torch.full_like(off, 3.0))), wlim), -wlim)
                m = self.is_lane_env & (vx >= self.lane_vmin)
                if bool(m.any()):
                    self.vel_command_b[m, 2] = wz[m]
                    self.vel_command_w[m, 2] = wz[m]
                    if hasattr(self, "is_heading_env"):
                        self.is_heading_env[m] = False

        def _update_command(self) -> None:
            super()._update_command()
            self._clamp_lat_acc(None)

    @dataclasses.dataclass(kw_only=True)
    class SFVelocityCommandCfg(VelCmdCfgBase):
        lat_acc_max: float = 0.0
        cmd_switch_p: float = 0.0

        def build(self, env):
            return SFVelocityCommand(self, env)

    fields_dict = {f.name: getattr(old, f.name) for f in dataclasses.fields(old)}
    env_cfg.commands["twist"] = SFVelocityCommandCfg(
        **fields_dict,
        lat_acc_max=float(lat_acc_max),
        cmd_switch_p=float(cmd_switch_p),
    )

    # Prevent LaunchCommand from overriding mid-episode switch episodes during the launch window.
    if cmd_switch_p > 0.0 and "launch" in env_cfg.commands:
        launch_mod = importlib.import_module(f"{TU.TEACHER_PKG}.mjlab.tasks.velocity.mdp.launch")
        LaunchCommand = launch_mod.LaunchCommand
        LaunchCommandCfg = launch_mod.LaunchCommandCfg

        class SFLaunchCommand(LaunchCommand):
            def _resample_command(self, env_ids: torch.Tensor) -> None:
                super()._resample_command(env_ids)
                sw = getattr(self.twist, "is_switch_ep", None)
                if sw is not None and env_ids.numel() > 0:
                    self.active[env_ids] = self.active[env_ids] & (~sw[env_ids])

        @dataclasses.dataclass(kw_only=True)
        class SFLaunchCommandCfg(LaunchCommandCfg):
            def build(self, env):
                return SFLaunchCommand(self, env)

        old_l = env_cfg.commands["launch"]
        l_fields = {f.name: getattr(old_l, f.name) for f in dataclasses.fields(old_l)}
        env_cfg.commands["launch"] = SFLaunchCommandCfg(**l_fields)

    print(f"[sf] command hooks: lat_acc_max={lat_acc_max}, cmd_switch_p={cmd_switch_p}", flush=True)


# ---------------------------------------------------------------------------
# 4. Sigmoid Roll Band + 4-Wheel Ground Contact Reward
# ---------------------------------------------------------------------------
def _roll_band_gate(env, v_band: float, use_sigmoid: bool = True) -> torch.Tensor:
    cmd = env.command_manager.get_command("twist")
    if use_sigmoid:
        g = torch.sigmoid((float(v_band) - cmd[:, 0].abs()) / 0.2)
    else:
        g = torch.clamp((float(v_band) - cmd[:, 0].abs()) / 1.0, 0.0, 1.0)
    return g * (cmd[:, 1].abs() < 0.10).float() * (cmd[:, 2].abs() < 0.30).float() * (1.0 - RT10.yield_gate(env))


def leg_still_sigmoid(env, v_band: float = 3.1, pose_k: float = 0.0, roll_k: float = 0.0) -> torch.Tensor:
    """Leg (hip/thigh/calf) joint speed squared under sigmoid((v_band - |vx_cmd|)/0.2) straight gate."""
    ids = REW._get_ids(env)
    a = env.scene["robot"].data
    jd = a.joint_vel
    leg = torch.cat([jd[:, ids[k]] for k in ("hip_jids", "thigh_jids", "calf_jids")], dim=1)
    g = _roll_band_gate(env, v_band, use_sigmoid=True)
    out = torch.square(leg).sum(dim=1)
    if pose_k > 0.0:
        jids = torch.cat([torch.as_tensor(ids[k], device=jd.device) for k in ("hip_jids", "thigh_jids", "calf_jids")])
        dqp = a.joint_pos[:, jids] - a.default_joint_pos[:, jids]
        out = out + pose_k * torch.square(dqp).sum(dim=1)
    if roll_k > 0.0:
        out = out + roll_k * torch.square(a.projected_gravity_b[:, 1])
    return g * out


def knee_guard(env, v_lim: float = 9.0, q_stop: float = -2.6, stop_k: float = 0.0) -> torch.Tensor:
    """30 Nov. Evaluator self-contacts = the knee folds in swing faster than its DC motor can brake (no-load 9.5 rad/s),
    coasts into the stop and the lower calf touches the hip. Penalise calf speed above V_LIM and, with STOP_K > 0,
    calf angle below Q_STOP (squared excess). Fast swings below the motor limit stay free."""
    ids = REW._get_ids(env)
    a = env.scene["robot"].data
    cj = ids["calf_jids"]
    over = torch.square(torch.clamp(a.joint_vel[:, cj].abs() - v_lim, min=0.0)).sum(dim=1)
    if stop_k > 0.0:
        over = over + stop_k * torch.square(torch.clamp(q_stop - a.joint_pos[:, cj], min=0.0)).sum(dim=1)
    return over


def speed_deficit(env, cmd_min: float = 4.5, frac: float = 0.8, v_cap: float = 3.8, pitch_max: float = 0.08) -> torch.Tensor:
    """30 Nov. Every fine-tune with robot self-collision on ended in the same exploit: rolling at ~2.7 m/s (just under
    the wheel no-load ceiling ~3.9 m/s) whatever the command. Penalise relu(min(frac*cmd, v_cap) - vx) when the forward
    command is >= CMD_MIN, the robot is not yielding to a push and the body is level (|g_x| < PITCH_MAX: off on stairs
    and slopes). It only bites below V_CAP, i.e. when stuck in the rolling band, not during normal acceleration."""
    cmd = env.command_manager.get_command("twist")[:, 0]
    a = env.scene["robot"].data
    vx = a.root_link_lin_vel_b[:, 0]
    tgt = torch.clamp(frac * cmd, max=v_cap)
    gate = (cmd >= cmd_min).float() * (a.projected_gravity_b[:, 0].abs() < pitch_max).float() * (1.0 - RT10.yield_gate(env))
    return gate * torch.clamp(tgt - vx, min=0.0)


def contact4_reward(env, v_band: float = 3.1, use_sigmoid: bool = True,
                    sensor_name: str = "wheels_ground_contact") -> torch.Tensor:
    """Reward 1.0 when all four wheels are in ground contact under the roll-band gate."""
    c4 = (env.scene[sensor_name].data.found > 0).all(dim=1).float()
    return _roll_band_gate(env, v_band, use_sigmoid=use_sigmoid) * c4


# ---------------------------------------------------------------------------
# 6. Launch Virtual Acceleration Reference in Forward Tracking Rewards
# ---------------------------------------------------------------------------
def _launch_forward_ref(env, cmd_x: torch.Tensor, acc: float) -> torch.Tensor:
    """Virtual ramp min(vx_cmd, v_at_step + A*(t - t_step)) after a command increase."""
    if acc <= 0.0:
        return cmd_x
    step = int(getattr(env, "common_step_counter", 0))
    cached = getattr(env, "_sf_la_cached", None)
    if cached is not None and cached[0] == step and cached[1].shape == cmd_x.shape:
        return cached[1]

    v_now = env.scene["robot"].data.root_link_lin_vel_b[:, 0]
    t_now = env.episode_length_buf.float() * float(env.step_dt)
    st = getattr(env, "_sf_la_state", None)
    if st is None or st["prev_cmd"].shape != cmd_x.shape:
        st = {
            "prev_cmd": cmd_x.detach().clone(),
            "v_at_step": v_now.detach().clone(),
            "t_step": t_now.detach().clone(),
            "active": (cmd_x > v_now + 0.05),
        }
        env._sf_la_state = st

    fresh = env.episode_length_buf <= 1
    inc = cmd_x > st["prev_cmd"] + 0.05
    dec = cmd_x < st["prev_cmd"] - 0.05

    start_ramp = (fresh & (cmd_x > v_now + 0.05)) | ((~fresh) & inc)
    stop_ramp = (fresh & (~(cmd_x > v_now + 0.05))) | ((~fresh) & dec)

    st["v_at_step"] = torch.where(start_ramp, v_now, st["v_at_step"])
    st["t_step"] = torch.where(start_ramp, t_now, st["t_step"])
    st["active"] = torch.where(start_ramp, torch.ones_like(st["active"]),
                               torch.where(stop_ramp, torch.zeros_like(st["active"]), st["active"]))
    st["prev_cmd"] = cmd_x.detach().clone()

    ramp = st["v_at_step"] + float(acc) * (t_now - st["t_step"]).clamp(min=0.0)
    ref = torch.where(st["active"], torch.minimum(cmd_x, ramp), cmd_x)
    env._sf_la_cached = (step, ref.detach())
    return ref


def _wrap_forward_ref(env_cfg, acc: float) -> None:
    brake_mod = importlib.import_module(f"{TU.TEACHER_PKG}.mjlab.tasks.velocity.mdp.brake")
    orig_forward_ref = brake_mod.forward_ref

    def sf_forward_ref(env, cmd_x: torch.Tensor) -> torch.Tensor:
        ref = orig_forward_ref(env, cmd_x)
        return _launch_forward_ref(env, ref, acc)

    brake_mod.forward_ref = sf_forward_ref

    class _CmdMgrProxy:
        def __init__(self, cm, env, acc_val: float):
            self._cm = cm
            self._env = env
            self._acc = acc_val

        def get_command(self, name: str):
            c = self._cm.get_command(name)
            if name == "twist":
                out = c.clone()
                out[:, 0] = _launch_forward_ref(self._env, c[:, 0], self._acc)
                return out
            return c

        def __getattr__(self, item):
            return getattr(self._cm, item)

    class _EnvProxy:
        def __init__(self, env, acc_val: float):
            self._env = env
            self.command_manager = _CmdMgrProxy(env.command_manager, env, acc_val)

        def __getattr__(self, item):
            return getattr(self._env, item)

    def wrap_term(func):
        def wrapped(env, **kw):
            return func(_EnvProxy(env, acc), **kw)
        wrapped.__name__ = f"launch_acc_{getattr(func, '__name__', 'term')}"
        return wrapped

    r = env_cfg.rewards
    for name in ("safe_com_vx_convex_bonus", "sm9_mid_track"):
        if name in r:
            r[name].func = wrap_term(r[name].func)

    print(f"[sf] launch_acc ON: A={acc} m/s^2", flush=True)


# ---------------------------------------------------------------------------
# 8, 9, 10. Runner / PPO Hooks: --priv_critic WS, --kl_anchor, --caps_t, --s2r_curriculum
# ---------------------------------------------------------------------------
def _install_runner_hooks(cfg, curr_levels: list[float], payload_active: bool = False) -> None:
    syms = TU._resolve_teacher_symbols()
    Runner = syms["runner_cls"]

    kl_w0 = float(SF.kl_anchor)
    kl_w1 = float(SF.kl_anchor_end) if SF.kl_anchor_end is not None else kl_w0
    kl_active = (kl_w0 > 0.0) or (kl_w1 > 0.0)
    caps_w = float(SF.caps_t)
    caps_active = caps_w > 0.0
    priv_critic = bool(SF.priv_critic)

    if not (priv_critic or kl_active or caps_active or curr_levels or payload_active):
        return

    lr = float(cfg.agent.algorithm.learning_rate)
    max_iter = int(cfg.agent.max_iterations)
    critic_warmup = int(os.environ.get("RLX_CRITIC_WARMUP", "0") or 0)

    if priv_critic:
        prev_ws = Runner.warm_start

        def ws_priv(self, path: str) -> None:
            ck = torch.load(path, map_location="cpu", weights_only=False)
            critic_sd = ck.get("critic_state_dict")
            if critic_sd is None and "model_state_dict" in ck:
                critic_sd = {
                    k.replace("critic.", "mlp."): v
                    for k, v in ck["model_state_dict"].items()
                    if k.startswith("critic.")
                }
            cur_sd = self.alg._raw_critic.state_dict()
            mismatch = (
                critic_sd is not None
                and "mlp.0.weight" in critic_sd
                and "mlp.0.weight" in cur_sd
                and critic_sd["mlp.0.weight"].shape != cur_sd["mlp.0.weight"].shape
            )
            if not mismatch:
                prev_ws(self, path)
                return
            prev_ao = os.environ.get("RLX_WARM_ACTOR_ONLY")
            os.environ["RLX_WARM_ACTOR_ONLY"] = "1"
            try:
                prev_ws(self, path)
            finally:
                if prev_ao is None:
                    os.environ.pop("RLX_WARM_ACTOR_ONLY", None)
                else:
                    os.environ["RLX_WARM_ACTOR_ONLY"] = prev_ao

            w_old = critic_sd["mlp.0.weight"]
            w_cur = cur_sd["mlp.0.weight"]
            if w_old.shape[0] == w_cur.shape[0] and w_old.shape[1] < w_cur.shape[1]:
                old_in = int(w_old.shape[1])
                new_sd = dict(cur_sd)
                new_w = torch.zeros_like(w_cur)
                new_w[:, :old_in].copy_(w_old.to(device=w_cur.device, dtype=w_cur.dtype))
                new_sd["mlp.0.weight"] = new_w
                for k, v in critic_sd.items():
                    if k != "mlp.0.weight" and k in new_sd and new_sd[k].shape == v.shape:
                        new_sd[k] = v.to(device=new_sd[k].device, dtype=new_sd[k].dtype)
                self.alg._raw_critic.load_state_dict(new_sd, strict=True)
                print(
                    f"[sf] priv_critic warm start: copied {old_in}-d critic weights, "
                    f"zero-init {int(w_cur.shape[1]) - old_in} new input cols",
                    flush=True,
                )
            else:
                print(
                    f"[sf] priv_critic warm start: critic shape {tuple(w_old.shape)} -> "
                    f"{tuple(w_cur.shape)} incompatible; keeping fresh critic",
                    flush=True,
                )

        Runner.warm_start = ws_priv

    if not (kl_active or caps_active or curr_levels or payload_active or SF.priv_critic):
        return

    prev_init = Runner.__init__

    def init_with_sf(self, env, train_cfg, log_dir=None, device="cpu", **kwargs):
        prev_init(self, env, train_cfg, log_dir=log_dir, device=device, **kwargs)
        uenv = getattr(self.env, "unwrapped", self.env)
        alg = self.alg
        if SF.priv_critic:
            cdim = getattr(uenv.observation_manager, "group_obs_dim", {}).get("critic", None)
            print(f"[sf] critic obs width: {cdim}", flush=True)

        curr_state = None
        if curr_levels:
            uenv._sf_s2r_scale = float(curr_levels[0])
            uenv._up50_dr_level = float(curr_levels[0])
            curr_state = {
                "idx": 0,
                "ep_len": torch.zeros(uenv.num_envs, device=device, dtype=torch.float32),
                "len_sum": 0.0,
                "ep_count": 0,
                "strike_count": 0,
            }
            print(f"[sf] s2r_curriculum ON: levels={curr_levels}, start={curr_levels[0]:.3f}", flush=True)

        if curr_levels or payload_active:
            orig_proc = alg.process_env_step

            def proc_with_sf(obs, rewards, dones, extras):
                target_log = extras["episode"] if isinstance(extras.get("episode"), dict) else extras.setdefault("log", {})
                if curr_levels and curr_state is not None:
                    curr_state["ep_len"] += 1.0
                    done_mask = (dones > 0).view(-1)
                    if done_mask.any():
                        n_done = int(done_mask.sum().item())
                        curr_state["len_sum"] += float(curr_state["ep_len"][done_mask].sum().item())
                        curr_state["ep_count"] += n_done
                        curr_state["ep_len"][done_mask] = 0.0
                        tm = getattr(uenv, "termination_manager", None)
                        if tm is not None and hasattr(tm, "_term_dones"):
                            strike = torch.zeros_like(done_mask)
                            for tname in ("fk_sagittal_strike", "self_strike"):
                                if tname in tm._term_dones:
                                    strike |= tm._term_dones[tname].to(strike.device)
                            curr_state["strike_count"] += int((strike & done_mask).sum().item())
                    target_log["Curriculum/s2r_scale"] = float(curr_levels[curr_state["idx"]])
                    target_log["Curriculum/s2r_level"] = float(curr_state["idx"])
                if payload_active:
                    pm = getattr(uenv, "_sf_payload_kg", None)
                    if pm is not None and pm.shape[0] == uenv.num_envs:
                        has_p = pm > 0.0
                        target_log["Payload/frac"] = float(has_p.float().mean().item())
                        target_log["Payload/mean_kg"] = float(pm.mean().item())
                        target_log["Payload/active_kg"] = float(pm[has_p].mean().item()) if bool(has_p.any()) else 0.0
                return orig_proc(obs, rewards, dones, extras)

            alg.process_env_step = proc_with_sf

        anchor_mlp = None
        if kl_active:
            anchor_mlp = copy.deepcopy(alg._raw_actor.mlp).to(device).eval()
            for p in anchor_mlp.parameters():
                p.requires_grad_(False)
            print(f"[sf] kl_anchor ON: w={kl_w0} -> {kl_w1}, n_anchor={_anchor_count(uenv.num_envs)}/{uenv.num_envs}", flush=True)

        aux_opt = None
        actor_params = None
        if kl_active or caps_active:
            actor_params = list(alg.actor.mlp.parameters())
            aux_opt = torch.optim.Adam(actor_params, lr=lr * 0.15)
            if caps_active:
                print(f"[sf] caps_t ON: w={caps_w}", flush=True)

        prev_upd = alg.update
        st = {"it": 0}
        n_anchor = _anchor_count(uenv.num_envs)

        def upd_with_sf():
            kl_val = 0.0
            caps_val = 0.0
            it = st["it"]
            if (kl_active or caps_active) and it >= critic_warmup and "actor" in alg.storage.observations:
                obs_a = alg.storage.observations["actor"]
                T, B, D = obs_a.shape
                aux_terms = []
                if kl_active and n_anchor > 0 and anchor_mlp is not None:
                    frac = min(1.0, float(it) / float(max(1, max_iter - 1)))
                    w_kl = kl_w0 + (kl_w1 - kl_w0) * frac
                    x_anc = obs_a[:, :n_anchor, :].reshape(-1, D)
                    if w_kl > 0.0 and x_anc.shape[0] > 0:
                        mu_cur = alg.actor.mlp(x_anc)
                        with torch.no_grad():
                            mu_ref = anchor_mlp(x_anc)
                        kl_term = w_kl * torch.nn.functional.mse_loss(mu_cur, mu_ref)
                        aux_terms.append(kl_term)
                        kl_val = float(kl_term.item())
                if caps_active and T > 1:
                    valid = alg.storage.dones[:-1, :, 0] == 0
                    if B > 1024:
                        eidx = torch.randperm(B, device=obs_a.device)[:1024]
                        obs_sub = obs_a[:, eidx, :]
                        valid_sub = valid[:, eidx]
                    else:
                        obs_sub = obs_a
                        valid_sub = valid
                    if valid_sub.any():
                        mu_seq = alg.actor.mlp(obs_sub.reshape(-1, D)).reshape(T, obs_sub.shape[1], -1)
                        diff_sq = (mu_seq[1:] - mu_seq[:-1]).pow(2).sum(dim=-1)
                        caps_term = caps_w * (diff_sq * valid_sub.float()).sum() / valid_sub.sum().float().clamp(min=1.0)
                        aux_terms.append(caps_term)
                        caps_val = float(caps_term.item())
                if aux_terms:
                    aux_loss = sum(aux_terms)
                    aux_opt.zero_grad(set_to_none=True)
                    aux_loss.backward()
                    torch.nn.utils.clip_grad_norm_(actor_params, 1.0)
                    aux_opt.step()

            out = prev_upd()
            st["it"] += 1

            if curr_levels and curr_state is not None and (st["it"] % 20 == 0):
                ep_n = curr_state["ep_count"]
                if ep_n > 0:
                    mean_ep = curr_state["len_sum"] / float(ep_n)
                    max_ep = float(getattr(uenv, "max_episode_length", 1250))
                    strike_rate = float(curr_state["strike_count"]) / float(ep_n)
                    old_idx = curr_state["idx"]
                    new_idx = old_idx
                    if mean_ep >= float(os.environ.get('SF_CURR_EP', '0.85')) * max_ep and strike_rate < float(os.environ.get('SF_CURR_STRIKE', '0.05')):
                        if old_idx + 1 < len(curr_levels):
                            new_idx = old_idx + 1
                    elif mean_ep < 0.60 * max_ep or strike_rate > float(os.environ.get('SF_CURR_BACK_STRIKE', '9')):
                        if old_idx > 0:
                            new_idx = old_idx - 1
                    curr_state["idx"] = new_idx
                    uenv._sf_s2r_scale = float(curr_levels[new_idx])
                    uenv._up50_dr_level = float(curr_levels[new_idx])
                    tag = "PROMOTE" if new_idx > old_idx else ("STEP_BACK" if new_idx < old_idx else "HOLD")
                    print(
                        f"[sf] s2r_curriculum it={st['it']} {tag}: level {old_idx}->{new_idx} "
                        f"scale={curr_levels[new_idx]:.3f} "
                        f"(mean_ep={mean_ep:.1f}/{max_ep:.0f}={mean_ep / max(max_ep, 1.0):.1%}, "
                        f"strike={strike_rate:.2%}, n={ep_n})",
                        flush=True,
                    )
                curr_state["len_sum"] = 0.0
                curr_state["ep_count"] = 0
                curr_state["strike_count"] = 0

            if isinstance(out, dict):
                if kl_active:
                    out["kl_anchor"] = kl_val
                if caps_active:
                    out["caps_t"] = caps_val
            return out

        alg.update = upd_with_sf

    Runner.__init__ = init_with_sf


# ---------------------------------------------------------------------------
# Hook into train_rt10 -> train_smooth9
# ---------------------------------------------------------------------------
def slope_crouch_base_height(
    env,
    command_name: str = "base_pose",
    sensor_name: str = "terrain_scan",
) -> torch.Tensor:
    """Slope-aware crouch base_height penalty: target = 0.44 - 0.25*sin(slope) + pose_cmd_z."""
    asset = env.scene["robot"]
    normal = None
    if sensor_name and sensor_name in env.scene.sensors:
        try:
            gmod = importlib.import_module(f"{TU.TEACHER_PKG}.mjlab.tasks.velocity.mdp.go2_parity_rewards")
            normal = gmod._ground_normal(env, (sensor_name,))
        except Exception:
            normal = None
    if normal is None:
        sin_slope = torch.zeros(env.num_envs, device=env.device, dtype=torch.float32)
    else:
        sin_slope = torch.sqrt(torch.clamp(1.0 - normal[:, 2] * normal[:, 2], min=0.0, max=1.0))
    cmd_z = env.command_manager.get_command(command_name)[:, 0] if command_name in env.command_manager.active_terms else 0.0
    target_height = (0.44 - 0.25 * sin_slope) + cmd_z
    if sensor_name and sensor_name in env.scene.sensors:
        height = RT10._clearance(env, sensor_name)
    else:
        height = asset.data.root_link_pos_w[:, 2]
    err = torch.clamp(height - target_height, -0.5, 0.5)
    upright = torch.clamp(-asset.data.projected_gravity_b[:, 2], 0.0, 0.7) / 0.7
    return torch.square(err) * upright


def _install_knee_safety(v_safe: float = 7.5) -> None:
    """Apply trained-in KneeSafety to calf action channels before PD & last_action storage."""
    if str(SF_TRAIN_DIR) not in sys.path:
        sys.path.insert(0, str(SF_TRAIN_DIR))
    from knee_safety import clamp_calf_actions
    from mjlab.managers.action_manager import ActionManager

    if getattr(ActionManager, "_sf_knee_safety_patched", False):
        return
    _orig_proc = ActionManager.process_action

    def _proc_with_knee_safety(self, action: torch.Tensor) -> None:
        info = getattr(self, "_sf_ks_info", None)
        if info is None:
            robot = self._env.scene["robot"]
            cols: list[int] = []
            cnames: list[str] = []
            scales: list[float] = []
            idx = 0
            for term in self._terms.values():
                tnames = getattr(term, "_target_names", None)
                if tnames is not None:
                    sc = getattr(term, "_scale", 0.25)
                    for j, nm in enumerate(tnames):
                        if str(nm).endswith("_calf_joint"):
                            cols.append(idx + j)
                            cnames.append(str(nm))
                            if isinstance(sc, torch.Tensor):
                                scales.append(float(sc[0, j] if sc.ndim == 2 else sc[j]))
                            else:
                                scales.append(float(sc))
                idx += term.action_dim
            if cols:
                jids = robot.find_joints(cnames, preserve_order=True)[0]
                jids_t = torch.as_tensor(jids, device=self.device, dtype=torch.long)
                cols_t = torch.as_tensor(cols, device=self.device, dtype=torch.long)
                q_def_t = robot.data.default_joint_pos[0, jids_t].to(device=self.device, dtype=torch.float32).view(1, -1)
                scale_v = float(scales[0]) if scales else 0.25
                info = (cols_t, jids_t, q_def_t, scale_v)
            else:
                info = ()
            self._sf_ks_info = info
        if info:
            cols_t, jids_t, q_def_t, scale_v = info
            robot = self._env.scene["robot"]
            pa = action.to(self.device).clone()
            pa[:, cols_t] = clamp_calf_actions(
                pa[:, cols_t],
                robot.data.joint_pos[:, jids_t],
                robot.data.joint_vel[:, jids_t],
                q_def_t,
                scale=scale_v,
                v_safe=v_safe,
            )
            action = pa
        return _orig_proc(self, action)

    ActionManager.process_action = _proc_with_knee_safety
    ActionManager._sf_knee_safety_patched = True


def _format_startup_cfg(env_cfg) -> str:
    """Format one-line startup summary of physics, terrains, gains, actuator, self-collision, knee safety."""
    robot = env_cfg.scene.entities["robot"]
    c0 = robot.collisions[0]
    w_key = "^[FR][LR]_wheel_collision$"
    w_cd = c0.condim.get(w_key, c0.condim) if isinstance(c0.condim, dict) else c0.condim
    w_fr = c0.friction.get(w_key, c0.friction) if isinstance(c0.friction, dict) else c0.friction
    w_si = c0.solimp.get(w_key, c0.solimp) if isinstance(c0.solimp, dict) else c0.solimp
    self_col = "ON" if any(getattr(c, "conaffinity", 0) != 0 for c in robot.collisions) else "OFF"
    gen = getattr(env_cfg.scene.terrain, "terrain_generator", None)
    if gen is not None and getattr(gen, "sub_terrains", None):
        terr = {k: round(float(v.proportion), 4) for k, v in gen.sub_terrains.items()}
    else:
        terr = {"plane": 1.0}
    gains = {}
    knee_model, knee_vnl = "unknown", 0.0
    for act in robot.articulation.actuators:
        expr = ",".join(act.target_names_expr)
        for jn in ("hip", "thigh", "calf", "wheel"):
            if jn in expr:
                gains[jn] = f"{float(act.stiffness):g}/{float(act.damping):g}"
        if "calf" in expr:
            knee_model = type(act).__name__
            knee_vnl = float(getattr(act, "velocity_limit", 0.0))
    ks_on = "ON" if os.environ.get("SF_KNEE_SAFETY", "0") == "1" else "OFF"
    return (
        f"[sf_cfg] wheel_condim={w_cd} friction={w_fr} solimp={w_si} "
        f"terrains={json.dumps(terr, separators=(',', ':'))} "
        f"kp/kd(hip={gains.get('hip')},thigh={gains.get('thigh')},calf={gains.get('calf')},wheel={gains.get('wheel')}) "
        f"knee=({knee_model},v_nl={knee_vnl:.4g}) self_col={self_col} knee_safety={ks_on}"
    )


def patched_run_train(orig):
    def run(task_id, cfg, log_dir):
        from mjlab.managers.observation_manager import ObservationTermCfg
        from mjlab.managers.reward_manager import RewardTermCfg

        env_cfg = cfg.env
        r = env_cfg.rewards
        any_sf = False
        if os.environ.get("SF_LR_SCHEDULE"):                       # e.g. "fixed": stop the adaptive LR from climbing
            cfg.agent.algorithm.schedule = os.environ["SF_LR_SCHEDULE"]
            print(f"[sf] lr schedule -> {cfg.agent.algorithm.schedule}", flush=True)

        curr_levels = _parse_s2r_curriculum(SF.s2r_curriculum) if SF.s2r_curriculum else []
        mu_min = 0.30
        if "foot_friction" in env_cfg.events:
            rng0 = env_cfg.events["foot_friction"].params.get("ranges", {})
            if isinstance(rng0, dict) and 0 in rng0:
                mu_min = float(rng0[0][0])

        if SF.s2r_dr or curr_levels:
            any_sf = True
            s_init = curr_levels[0] if curr_levels else _s2r_scale()
            s_max = max(curr_levels) if curr_levels else s_init
            _install_s2r_dr(env_cfg, s=s_init, mu_min=mu_min, s_max=s_max)

        # 30 Nov: the evaluator counts ANY robot-robot contact as a self-collision; SF_SELF_STRIKE_N lowers the
        # task's self-strike termination force (default 50 N) so light contacts also end the episode.
        # The asset ships contype=1 / conaffinity=0 on every robot geom: robot-robot contacts can never happen in training,
        # so the self-collision sensor / penalty / termination were dead (always 0). SF_SELF_COLLIDE=1 turns them on.
        if os.environ.get("SF_SELF_COLLIDE", "0") == "1":
            import dataclasses as _dc
            _ent = env_cfg.scene.entities["robot"]
            _ent.collisions = tuple(_dc.replace(c_, conaffinity=1) for c_ in _ent.collisions)
            print("[sf] robot self-collision ENABLED (conaffinity=1)", flush=True)
        try:   # 30 Nov: the evaluator wheel is condim 6 (rolling 0.01, torsional 0.02); condim 3 has no rolling resistance
            _c0 = env_cfg.scene.entities["robot"].collisions[0]
            print(f"[sf] wheel contact cfg: condim={_c0.condim} friction={_c0.friction} solimp={_c0.solimp}", flush=True)
            if os.environ.get("SF_ASSERT_CONTACT6", "0") == "1":
                _w_cd = _c0.condim.get("^[FR][LR]_wheel_collision$") if isinstance(_c0.condim, dict) else _c0.condim
                if _w_cd != 6:
                    raise RuntimeError(f"SF_ASSERT_CONTACT6=1: expected wheel condim=6, got {_w_cd!r}")
        except RuntimeError:
            raise
        except Exception as _e:
            print(f"[sf] wheel contact cfg: n/a ({_e})", flush=True)
            if os.environ.get("SF_ASSERT_CONTACT6", "0") == "1":
                raise RuntimeError(f"SF_ASSERT_CONTACT6=1: could not verify wheel condim=6 ({_e})") from _e
        _ssn = os.environ.get("SF_SELF_STRIKE_N", "").strip()
        if _ssn and "self_strike" in env_cfg.terminations:
            env_cfg.terminations["self_strike"].params["force"] = float(_ssn)
            print(f"[sf] self_strike termination force -> {float(_ssn):g} N", flush=True)

        # 30 Nov: SF_CALF_MIN (rad) floors every calf position target. Position actions are unclipped, so a large
        # negative calf action drives the knee into its soft stop and the lower calf touches its own hip (80% of the
        # evaluator self-contacts measured in the benchmark). Deploy with sf28/deploy2/knee_clamp.py at the same value.
        _cm = os.environ.get("SF_CALF_MIN", "").strip()
        if _cm:
            for _an, _ac in env_cfg.actions.items():
                if "Position" in type(_ac).__name__ and hasattr(_ac, "clip"):
                    _ac.clip = {**(_ac.clip or {}), ".*_calf_joint": (float(_cm), 10.0)}
                    print(f"[sf] action '{_an}': calf target floor {float(_cm):g} rad", flush=True)

        # 30 Nov: SF_CALF_FOLD_RATE (rad/s) limits how fast each calf TARGET may fold (extension free), per policy step.
        # Trace: the evaluator self-contacts happen in swing when the knee (DC motor, 9.5 rad/s no-load speed) is tucked
        # at ~16 rad/s, has zero braking torque and coasts into the stop/hip. Deploy with knee_clamp.py --fold-rate.
        _fr = os.environ.get("SF_CALF_FOLD_RATE", "").strip()
        if _fr:
            from mjlab.envs.mdp.actions.actions import JointPositionAction as _JPA
            _fold_step = float(_fr) * 0.02
            if not getattr(_JPA, "_sf_fold_patched", False):
                _orig_proc, _orig_reset = _JPA.process_actions, _JPA.reset

                def _proc_fold(self, actions):
                    _orig_proc(self, actions)
                    cols = getattr(self, "_sf_calf_cols", None)
                    if cols is None:
                        cols = [i for i, n in enumerate(self._target_names) if n.endswith("_calf_joint")]
                        self._sf_calf_cols = cols
                        self._sf_prev = None
                        self._sf_fresh = torch.ones(self._processed_actions.shape[0], dtype=torch.bool,
                                                    device=self._processed_actions.device)
                    if not cols:
                        return
                    pa = self._processed_actions.clone()
                    cur = pa[:, cols]
                    if self._sf_prev is not None:
                        lim = torch.maximum(cur, self._sf_prev - _fold_step)
                        cur = torch.where(self._sf_fresh.unsqueeze(1), cur, lim)
                    pa[:, cols] = cur
                    self._processed_actions = pa
                    self._sf_prev = cur.clone()
                    self._sf_fresh[:] = False

                def _reset_fold(self, env_ids=None):
                    _orig_reset(self, env_ids)
                    fr_ = getattr(self, "_sf_fresh", None)
                    if fr_ is not None:
                        if env_ids is None:
                            fr_[:] = True
                        else:
                            fr_[env_ids] = True

                _JPA.process_actions, _JPA.reset = _proc_fold, _reset_fold
                _JPA._sf_fold_patched = True
            print(f"[sf] calf target fold rate limit {float(_fr):g} rad/s ({_fold_step:.3f} rad/step)", flush=True)

        pay_cfg = _read_payload_cfg()
        payload_active = pay_cfg["p"] > 0.0
        if payload_active:
            any_sf = True
            _install_payload_dr(env_cfg, pay_cfg)

        if SF.priv_critic:
            any_sf = True
            critic_terms = env_cfg.observations["critic"].terms
            added_vel = False
            if "base_lin_vel" not in critic_terms:
                def sf_true_base_lin_vel(env) -> torch.Tensor:
                    return env.scene["robot"].data.root_link_lin_vel_b * 2.0
                critic_terms["base_lin_vel"] = ObservationTermCfg(func=sf_true_base_lin_vel, clip=(-100.0, 100.0))
                added_vel = True
            critic_terms["sf_priv_s2r"] = ObservationTermCfg(
                func=make_priv_s2r_obs(mu_min=mu_min),
                clip=(-100.0, 100.0),
            )
            vel_msg = "added base_lin_vel (3-d) + " if added_vel else "base_lin_vel already in critic, +"
            print(f"[sf] priv_critic ON: {vel_msg}21-d normalised S2R+payload params", flush=True)

        if float(SF.kl_anchor) > 0.0 or (SF.kl_anchor_end is not None and float(SF.kl_anchor_end) > 0.0):
            any_sf = True
        if float(SF.caps_t) > 0.0:
            any_sf = True

        if float(SF.heading_drift_w) > 0.0:
            any_sf = True
            r["sf_heading_drift"] = RewardTermCfg(
                func=heading_drift_penalty,
                weight=-float(SF.heading_drift_w),
                params={"k": float(SF.heading_drift_k)},
            )
            print(f"[sf] heading_drift: w=-{float(SF.heading_drift_w)}, k={float(SF.heading_drift_k)}", flush=True)

        if float(os.environ.get("SF_YAW_EMA_W", "0")) > 0.0:
            any_sf = True
            r["sf_yaw_ema"] = RewardTermCfg(func=yaw_ema_track, weight=float(os.environ["SF_YAW_EMA_W"]),
                                            params={"tau": float(os.environ.get("SF_YAW_EMA_TAU", "0.3")),
                                                    "std": float(os.environ.get("SF_YAW_EMA_STD", "0.15")),
                                                    "vmin": float(os.environ.get("SF_YAW_EMA_VMIN", "4.0"))})
            print(f"[sf] yaw_ema: w={os.environ['SF_YAW_EMA_W']}", flush=True)

        yield_w = float(os.environ.get("SF_YIELD_W", "0"))
        yield_v = float(os.environ.get("SF_YIELD_V", "1.0"))
        yield_s = float(os.environ.get("SF_YIELD_S", "1.0"))
        yield_roll_k = float(os.environ.get("SF_YIELD_ROLL_K", "0.05"))
        push_strafe_p = float(os.environ.get("SF_PUSH_DURING_STRAFE", "0"))
        if yield_w > 0.0 or push_strafe_p > 0.0:
            any_sf = True
            _wrap_force_push_event(env_cfg, push_strafe_p=push_strafe_p)
            if push_strafe_p > 0.0 and "rt_force_push" in env_cfg.events:
                print(f"[sf] push_during_strafe: p={push_strafe_p}", flush=True)
            if yield_w > 0.0:
                r["sf_yield_track"] = RewardTermCfg(
                    func=sf_yield_track,
                    weight=yield_w,
                    params={"v_target": yield_v, "window_s": yield_s, "roll_k": yield_roll_k},
                )
                print(
                    f"[sf] yield_track: w={yield_w}, v={yield_v}, s={yield_s}, roll_k={yield_roll_k}",
                    flush=True,
                )

        if float(SF.lat_acc_max) > 0.0 or float(SF.cmd_switch_p) > 0.0:
            any_sf = True
            _install_command_hooks(env_cfg, lat_acc_max=float(SF.lat_acc_max), cmd_switch_p=float(SF.cmd_switch_p))

        if float(SF.roll_band) > 0.0:
            any_sf = True
            w_still = float(SF.roll_band_w) if float(SF.roll_band_w) >= 0.0 else float(RT10.RT.still_w)
            if w_still > 0.0:
                r["rt_leg_still"] = RewardTermCfg(
                    func=leg_still_sigmoid,
                    weight=-w_still,
                    params={
                        "v_band": float(SF.roll_band),
                        "pose_k": float(RT10.RT.still_pose),
                        "roll_k": float(RT10.RT.still_roll),
                    },
                )
            else:
                r.pop("rt_leg_still", None)
            print(f"[sf] roll_band sigmoid V={float(SF.roll_band)} w=-{w_still}", flush=True)

        if float(SF.contact4_w) > 0.0:
            any_sf = True
            use_sig = float(SF.roll_band) > 0.0
            v_gate = float(SF.roll_band) if use_sig else (
                float(RT10.RT.still_v) + 1.0 if float(RT10.RT.still_v) > 0.0 else 3.1
            )
            r["sf_contact4"] = RewardTermCfg(
                func=contact4_reward,
                weight=float(SF.contact4_w),
                params={"v_band": v_gate, "use_sigmoid": use_sig},
            )
            print(f"[sf] contact4_w={float(SF.contact4_w)} (gate V={v_gate}, sigmoid={use_sig})", flush=True)

        _kgw = float(os.environ.get("SF_KNEE_GUARD_W", "0") or 0.0)
        if _kgw > 0.0:
            any_sf = True
            _kg_p = {"v_lim": float(os.environ.get("SF_KNEE_VLIM", "9.0")), "q_stop": float(os.environ.get("SF_KNEE_STOP_Q", "-2.6")),
                     "stop_k": float(os.environ.get("SF_KNEE_STOP_K", "0"))}
            r["sf_knee_guard"] = RewardTermCfg(func=knee_guard, weight=-_kgw, params=_kg_p)
            print(f"[sf] knee guard w=-{_kgw:g} {_kg_p}", flush=True)

        _sdw = float(os.environ.get("SF_DEFICIT_W", "0") or 0.0)
        if _sdw > 0.0:
            any_sf = True
            r["sf_speed_deficit"] = RewardTermCfg(func=speed_deficit, weight=-_sdw,
                                                  params={"cmd_min": float(os.environ.get("SF_DEFICIT_CMD", "4.5"))})
            print(f"[sf] speed deficit (rolling-trap) penalty w=-{_sdw:g}", flush=True)

        if float(SF.launch_acc) > 0.0:
            any_sf = True
            _wrap_forward_ref(env_cfg, acc=float(SF.launch_acc))

        if os.environ.get("SF_KNEE_SAFETY", "0") == "1":
            any_sf = True
            _v_safe = float(os.environ.get("SF_KNEE_VSAFE", "7.5") or 7.5)
            _install_knee_safety(v_safe=_v_safe)
            print(f"[sf] knee_safety ON (v_safe={_v_safe:g} rad/s)", flush=True)

        if float(SF.slope_align_w) > 0.0:
            any_sf = True
            _has_scan = any(s.name == "terrain_scan" for s in env_cfg.scene.sensors)
            _ori_fn = r["flat_orientation"].func if "flat_orientation" in r else None
            if _ori_fn is not None:
                r["flat_orientation"] = RewardTermCfg(
                    func=_ori_fn,
                    weight=-float(SF.slope_align_w),
                    params={
                        "command_name": "base_pose",
                        "sensor_names": ("terrain_scan",) if _has_scan else (),
                        "max_slope_deg": 40.0,
                    },
                )
            if "base_height" in r:
                r["base_height"] = RewardTermCfg(
                    func=slope_crouch_base_height,
                    weight=float(r["base_height"].weight),
                    params={"command_name": "base_pose", "sensor_name": "terrain_scan"},
                )
            print(f"[sf] slope_align_w={float(SF.slope_align_w):g} (scan={_has_scan}, crouch_ref=0.44-0.25*sin(slope))", flush=True)

        _install_runner_hooks(cfg, curr_levels, payload_active=payload_active)

        _startup_line = _format_startup_cfg(env_cfg)
        print(_startup_line, flush=True)
        os.makedirs(log_dir, exist_ok=True)
        with open(os.path.join(log_dir, "sf_startup_cfg.log"), "w") as f:
            f.write(_startup_line + "\n")

        if any_sf:
            RT10.add_nan_guard(env_cfg)
            with open(os.path.join(log_dir, "sf_args.json"), "w") as f:
                json.dump({"sf": vars(SF), "rt": vars(RT10.RT), "rest": RT10.REST}, f, indent=1)

        return orig(task_id, cfg, log_dir)

    return run


def main() -> None:
    import mjlab.scripts.train as MT

    MT.run_train = patched_run_train(MT.run_train)
    RT10.main()


if __name__ == "__main__":
    main()
