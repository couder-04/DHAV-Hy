#!/usr/bin/env python3
"""T27 High-Stride IRRL + Physics-Guided Trainer for 16-DoF Wheeled-Legged Quadruped.

Two-stage Imitation-Relaxation RL (IRRL) trainer targeting >8.0-8.5+ m/s smooth,
low-cadence, high-stride locomotion with 0 falls and 0 self-collisions, strictly
compliant with the stock 360-dim MLP deploy contract (kp=40, kd=[1.15, 0.20, 0.05, 0.90]).

Key mechanisms:
  1. Exact hardware contract: wheel_kd=0.90, dt=0.001 (decimation=20), infinite plane,
     narrow DR, plain 512-256-128 ELU MLP (no CPG wrapper).
  2. Touchdown velocity matching & zero braking:
     - wheel_prespin_target: pre-spin wheels to ~40 rad/s at high cmd_vx.
     - wheel_backemf_penalty: penalize wheel speed > 44 rad/s (below 45 rad/s cliff).
     - touchdown_slip_braking: penalize positive longitudinal contact-patch slip (skid)
       and excessive spinout during stance, with 3x emphasis on first_contact.
  3. Stride elongation & cadence lowering (2.8-3.3 Hz):
     - highstride_air_time: event-triggered air-time reward on first_contact targeting
       0.16-0.26 s swing/flight phases.
     - ref_gait_prior: annealable Stage-1 reference gait tracking (loads verified template
       from temp/ref_gaits_8p5ms.py if provided, else built-in physics-derived fallback),
       supporting phase-free manifold tracking (ideal for stateless MLP) or clock-locked.
  4. Smoothness without killing stride:
     - Light 1st-order action_rate (-0.005), stronger 2nd-order jerk smoothness (-0.015).
     - Calf-specific velocity & torque reserve penalties (kills swing saturation).
     - Relaxed lin_vel_z (-0.5) so ballistic flight arcs are not penalized.
  5. Proactive zero self-collision:
     - Hard termination on self-collision (DARK_L_STRIKE=1.0 N).
     - Ipsilateral front-rear wheel clearance margin penalty (d_safe = 0.24 m).
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
import sys
from pathlib import Path

WORK = Path(__file__).resolve().parents[2]
# The training package is private and not shipped. Point these at it in sim/local.env (see the training README).
TSRC = Path(os.environ.get("TEACHER_SRC", str(WORK / "teacher_src")))
TEACHER_PKG = os.environ.get("TEACHER_PKG", "teacher_package")          # import name of the training package
TEACHER_ROBOT = os.environ.get("TEACHER_ROBOT_MOD", "robot")            # its robot asset module (<pkg>.mjlab.assets.<mod>.<mod>_constants)
TEACHER_RUNNER = os.environ.get("TEACHER_RUNNER", "OnPolicyRunner")     # its on-policy runner class (<pkg>.mjlab.rl.runner)
TEACHER_TASK = os.environ.get("TEACHER_TASK", "Mjlab-Velocity-Launch")  # its registered launch task id
TEACHER_WARM_ENV = os.environ.get("TEACHER_WARM_ENV", "WARM_START")     # env variable its runner reads the warm start from
if str(TSRC) not in sys.path:
    sys.path.insert(0, str(TSRC))

LEGS = ("FL", "FR", "RL", "RR")
WHEEL_R = 0.086


# ---------------------------------------------------------------------------
# Environment setup (matches T26 scratch5 base + stock deploy wheel_kd=0.90)
# ---------------------------------------------------------------------------
def _set_base_env(
    xmax: float = 9.5,
    xmin: float = 9.5,
    stop_prob: float = 0.20,
    strike_force: float = 1.0,
    terrains_json: str = '{"flat": 1.0}',
) -> None:
    defaults = {
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        "DARK_LAUNCH_BASE": "rolling",
        "DARK_WHEEL_KD": "0.9",
        "DARK_L_EP": "30.0",
        "DARK_L_HOLD": "8.0",
        "DARK_L_VFRAC": "0.40",
        "DARK_L_PROB": "0.8",
        "DARK_L_STOP_PROB": str(stop_prob),
        "DARK_L_TRACK_M": "0.34",
        "DARK_L_STRIKE": str(strike_force),
        "DARK_XMIN": str(xmin),
        "DARK_XMAX": str(xmax),
        "DARK_V_CAP": "1",
        "DARK_L_OVER": "-0.1",
        "DARK_TERM_W": "-750",
        "DARK_X_LANE": "0.25",
        "DARK_X_LANE_E0": "1.0",
        "DARK_X_LANE_S0": "0.3",
        "DARK_YAW_TRUE": "1",
        "DARK_GAMMA": "0.995",
        "DARK_CRITIC_LANE": "1",
        "DARK_WARM_ACTOR_ONLY": "1",
        "DARK_FIELD": "1",
        "DARK_FIELD_CONTACT": "1",
        "DARK_GYRO": "1",
        "DARK_TERRAINS": terrains_json,
        "DARK_ZERO_FRAC": "0.8",
    }
    for k, v in defaults.items():
        os.environ.setdefault(k, v)


# ---------------------------------------------------------------------------
# Reference Gait Template Loader (plugs into temp/ref_gaits_8p5ms.py)
# ---------------------------------------------------------------------------
def _build_builtin_ref_gait(
    gait_type: str = "trot",
    freq_hz: float = 3.0,
    n_bins: int = 64,
    hip_offset: float = 0.0,
) -> dict:
    """Physics-derived 8.5 m/s reference gait fallback (K=64 phase bins).

    Joint order: 12 leg joints [FL_h, FL_t, FL_c, FR_h, FR_t, FR_c, RL_h, RL_t, RL_c, RR_h, RR_t, RR_c].
    Stance (~20% duty, ~65ms at 3.0 Hz): thigh sweeps 0.35 -> 1.05 rad (+10.8 rad/s),
    calf extends -1.25 -> -0.95 rad (+4.6 rad/s).
    Swing (~80%): smooth knee tuck to -2.05 rad, thigh recovers 1.05 -> 0.35 rad.
    """
    import numpy as np

    phases = np.linspace(0.0, 1.0, n_bins, endpoint=False)
    if gait_type == "gallop":
        offsets = np.array([0.0, 0.15, 0.50, 0.65], dtype=np.float32)
    elif gait_type == "bound":
        offsets = np.array([0.0, 0.0, 0.50, 0.50], dtype=np.float32)
    else:  # flying diagonal trot
        offsets = np.array([0.0, 0.50, 0.50, 0.0], dtype=np.float32)

    duty = 0.22  # ~73 ms stance at 3.0 Hz
    q_ref = np.zeros((n_bins, 12), dtype=np.float32)
    contact_ref = np.zeros((n_bins, 4), dtype=np.float32)

    # Slight hip abduction if bounding (front outward, rear inward) to guarantee lateral clearance
    hip_targets = np.array([hip_offset, -hip_offset, -hip_offset, hip_offset], dtype=np.float32)

    for leg_i in range(4):
        is_rear = leg_i >= 2
        th_td = 0.42 if not is_rear else 0.58
        th_lo = 1.02 if not is_rear else 1.22
        cf_td = -1.25 if not is_rear else -1.20
        cf_lo = -0.98 if not is_rear else -0.95
        cf_tuck = -2.05 if not is_rear else -2.00

        phi_l = (phases + offsets[leg_i]) % 1.0
        for k, p in enumerate(phi_l):
            q_ref[k, leg_i * 3 + 0] = hip_targets[leg_i]
            if p < duty:
                s = p / duty
                contact_ref[k, leg_i] = 1.0
                # Stance retraction sweep
                q_ref[k, leg_i * 3 + 1] = th_td + s * (th_lo - th_td)
                q_ref[k, leg_i * 3 + 2] = cf_td + s * (cf_lo - cf_td)
            else:
                s = (p - duty) / (1.0 - duty)
                contact_ref[k, leg_i] = 0.0
                # Smooth cosine swing recovery + knee tuck
                sm = 0.5 * (1.0 - math.cos(math.pi * s))
                # Pre-retract slightly in final 12% of swing so leg is already moving back at TD
                if s > 0.88:
                    u = (s - 0.88) / 0.12
                    q_ref[k, leg_i * 3 + 1] = th_td - 0.08 * (1.0 - u)
                else:
                    s_rec = s / 0.88
                    sm_rec = 0.5 * (1.0 - math.cos(math.pi * s_rec))
                    q_ref[k, leg_i * 3 + 1] = th_lo + sm_rec * ((th_td - 0.08) - th_lo)
                tuck = math.sin(math.pi * s)
                base_cf = cf_lo + sm * (cf_td - cf_lo)
                q_ref[k, leg_i * 3 + 2] = base_cf + tuck * (cf_tuck - base_cf)

    # Periodic finite-difference velocity dq_ref = dq/dphi * freq_hz
    dphi = 1.0 / n_bins
    dq_ref = (np.roll(q_ref, -1, axis=0) - np.roll(q_ref, 1, axis=0)) / (2.0 * dphi) * freq_hz
    return {
        "name": f"builtin_{gait_type}_{freq_hz:.1f}hz",
        "freq_hz": float(freq_hz),
        "q_ref": q_ref.astype(np.float32),          # (K, 12)
        "dq_ref": dq_ref.astype(np.float32),        # (K, 12)
        "contact_ref": contact_ref.astype(np.float32),  # (K, 4)
        "wheel_target": 40.0,
        "base_z": 0.44,
    }


def _load_external_ref_gait(ref_path: str, template_name: str = "") -> dict | None:
    """Attempt to load a verified gait template from temp/ref_gaits_8p5ms.py (or .npz/.json)."""
    p = Path(ref_path)
    if not p.exists():
        return None
    import numpy as np

    if p.suffix == ".npz":
        d = np.load(p)
        return {
            "name": p.stem,
            "freq_hz": float(d.get("freq_hz", 3.0)),
            "q_ref": np.asarray(d["q_ref"], dtype=np.float32),
            "dq_ref": np.asarray(d["dq_ref"], dtype=np.float32),
            "contact_ref": np.asarray(d["contact_ref"], dtype=np.float32),
            "wheel_target": float(d.get("wheel_target", 40.0)),
            "base_z": float(d.get("base_z", 0.44)),
        }

    if p.suffix == ".py":
        spec = importlib.util.spec_from_file_location("ref_gaits_ext", str(p))
        if spec is None or spec.loader is None:
            return None
        mod = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = mod
        spec.loader.exec_module(mod)
        # Primary API from temp/ref_gaits_8p5ms.py
        if hasattr(mod, "load_ref_gait"):
            name = template_name or "flying_trot"
            gait = mod.load_ref_gait(name)
            n_bins = 128
            phi = np.linspace(0.0, 1.0, n_bins, endpoint=False)
            q_12, dq_16, c_4 = gait.eval_numpy(phi)
            leg_idx = getattr(mod, "LEG_IDX_16", (0, 1, 2, 4, 5, 6, 8, 9, 10, 12, 13, 14))
            dq_12 = dq_16[:, leg_idx]
            return {
                "name": f"ext_{gait.name}_{gait.freq_hz:.2f}hz",
                "freq_hz": float(gait.freq_hz),
                "q_ref": q_12.astype(np.float32),
                "dq_ref": dq_12.astype(np.float32),
                "contact_ref": c_4.astype(np.float32),
                "wheel_target": float(getattr(gait, "wheel_vel", 40.0)),
                "base_z": float(getattr(gait, "z_base_m", 0.44)),
            }
        # Fallback conventions
        if hasattr(mod, "get_reference_gait"):
            return mod.get_reference_gait(template_name or None)
        if hasattr(mod, "TEMPLATES") and isinstance(mod.TEMPLATES, dict):
            key = template_name if template_name in mod.TEMPLATES else next(iter(mod.TEMPLATES))
            tpl = mod.TEMPLATES[key]
            return tpl() if callable(tpl) else tpl
    return None


# ---------------------------------------------------------------------------
# Custom Physics-Guided High-Stride Reward Functions
# ---------------------------------------------------------------------------
def _get_leg_and_wheel_ids(env):
    """Cache ordered joint/body indices on env."""
    import torch

    ids = getattr(env, "_t27_ids", None)
    if ids is not None:
        return ids
    robot = env.scene["robot"]
    leg_jnames = tuple(f"{l}_{j}_joint" for l in LEGS for j in ("hip", "thigh", "calf"))
    wheel_jnames = tuple(f"{l}_wheel_joint" for l in LEGS)
    wheel_bnames = tuple(f"{l}_wheel" for l in LEGS)
    leg_jids = torch.tensor(robot.find_joints(leg_jnames, preserve_order=True)[0], device=env.device)
    wheel_jids = torch.tensor(robot.find_joints(wheel_jnames, preserve_order=True)[0], device=env.device)
    wheel_bids = robot.find_bodies(wheel_bnames, preserve_order=True)[0]
    ids = {"leg_jids": leg_jids, "wheel_jids": wheel_jids, "wheel_bids": wheel_bids}
    env._t27_ids = ids
    return ids


def _highspeed_gate(env, v_lo: float = 3.5, v_hi: float = 5.0):
    """Smooth [0, 1] gate based on forward velocity command so standing/slow cmds are untouched."""
    import torch

    cmd_vx = env.command_manager.get_command("twist")[:, 0]
    return torch.clamp((cmd_vx - v_lo) / max(v_hi - v_lo, 1e-3), 0.0, 1.0)


def _anneal_factor(env, start_iter: int, end_iter: int, end_scale: float = 0.0, steps_per_iter: int = 24) -> float:
    """Linear annealing schedule driven by env.common_step_counter."""
    if end_iter <= start_iter:
        return 1.0
    cur_iter = float(getattr(env, "common_step_counter", 0)) / float(steps_per_iter)
    if cur_iter <= start_iter:
        return 1.0
    if cur_iter >= end_iter:
        return float(end_scale)
    u = (cur_iter - start_iter) / float(end_iter - start_iter)
    return 1.0 + u * (float(end_scale) - 1.0)


def wheel_prespin_target(env, target_rad_s: float = 40.0, std: float = 8.0):
    """Reward keeping wheels spun near target_rad_s (38-42 rad/s) at high commanded speeds.

    Uses a linear ramp [0 -> target] plus a Gaussian peak at target so fresh policies get
    clean gradient from 0 rad/s all the way to 40 rad/s without pushing past the 45 rad/s cliff.
    """
    import torch

    ids = _get_leg_and_wheel_ids(env)
    w = env.scene["robot"].data.joint_vel[:, ids["wheel_jids"]]  # (B, 4)
    gate = _highspeed_gate(env, 3.5, 5.0)
    ramp = torch.clamp(w / target_rad_s, 0.0, 1.0)
    peak = torch.exp(-torch.square((w - target_rad_s) / std))
    r = (0.5 * ramp + 0.5 * peak).mean(dim=1)
    return gate * r


def wheel_backemf_penalty(env, limit_rad_s: float = 44.0):
    """Penalize wheel angular velocity exceeding limit_rad_s (just below 45 rad/s back-EMF cliff)."""
    import torch

    ids = _get_leg_and_wheel_ids(env)
    w = env.scene["robot"].data.joint_vel[:, ids["wheel_jids"]]
    excess = torch.clamp(w - limit_rad_s, min=0.0)
    return torch.square(excess).sum(dim=1)


def touchdown_slip_braking(
    env,
    sensor_name: str = "wheels_ground_contact",
    deadband_pos: float = 0.15,
    deadband_neg: float = 0.35,
    td_mult: float = 3.0,
):
    """Penalize longitudinal contact-patch slip during stance, emphasizing touchdown braking skid.

    Contact-patch velocity in world frame: v_c = v_hub + w_wheel x (0, 0, -R).
    Projected onto robot forward heading: v_con_x > 0 means the wheel is moving forward over
    the ground (skidding/braking!). Emphasized by td_mult on first_contact.
    """
    import torch

    ids = _get_leg_and_wheel_ids(env)
    robot = env.scene["robot"]
    wb = ids["wheel_bids"]
    v_hub = robot.data.body_link_lin_vel_w[:, wb]   # (B, 4, 3)
    w_hub = robot.data.body_link_ang_vel_w[:, wb]   # (B, 4, 3)
    r_vec = torch.zeros_like(w_hub)
    r_vec[..., 2] = -WHEEL_R
    v_c = v_hub + torch.linalg.cross(w_hub, r_vec, dim=-1)

    # Robot forward heading unit vector in XY
    q = robot.data.root_link_quat_w
    w_, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    fx = 1.0 - 2.0 * (y * y + z * z)
    fy = 2.0 * (x * y + w_ * z)
    v_con_x = v_c[..., 0] * fx.unsqueeze(1) + v_c[..., 1] * fy.unsqueeze(1)

    sensor = env.scene[sensor_name]
    data = sensor.data
    in_contact = (data.found > 0).float()
    first_c = sensor.compute_first_contact(env.step_dt).float()
    w_contact = in_contact + (td_mult - 1.0) * first_c

    brake_skid = torch.clamp(v_con_x - deadband_pos, min=0.0, max=4.0)
    spinout = torch.clamp(-v_con_x - deadband_neg, min=0.0, max=4.0)
    pen = (torch.square(brake_skid) + 0.25 * torch.square(spinout)) * w_contact
    gate = _highspeed_gate(env, 3.0, 4.5)
    return gate * pen.mean(dim=1)


def com_vx_convex_bonus(env, v0: float = 5.5, v_cap_margin: float = 0.0):
    """Convex high-speed reward on TRUE whole-robot CoM forward velocity: relu(min(v_com_x, cmd_vx) - v0)^2.

    Uses CoM velocity (from LaunchCommand) rather than base-link velocity so PPO cannot
    exploit body-pitch phantom surges, and caps at cmd_vx so low-speed commands stay accurate.
    Provides growing marginal incentive above 6.5 m/s to overcome quadratic physical/regularization costs.
    """
    import torch

    t = env.command_manager.get_term("launch")
    t.refresh()
    cmd_vx = env.command_manager.get_command("twist")[:, 0]
    # Project world CoM velocity onto robot forward heading
    q = env.scene["robot"].data.root_link_quat_w
    w_, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    fx = 1.0 - 2.0 * (y * y + z * z)
    fy = 2.0 * (x * y + w_ * z)
    v_com_x = t.vel[:, 0] * fx + t.vel[:, 1] * fy
    v_eff = torch.minimum(v_com_x, torch.clamp(cmd_vx + v_cap_margin, min=0.0))
    excess = torch.clamp(v_eff - v0, min=0.0, max=6.0)
    return torch.square(excess)


def low_z_floor(env, z_min: float = 0.41):
    """One-sided floor penalty relu(z_min - z)^2 preventing belly-crawling.

    Zero above z_min (0.41 m), quadratic below so the robot stays upright and athletic
    in the 0.41-0.46 m envelope.
    """
    import torch

    z = env.scene["robot"].data.root_link_pos_w[:, 2]
    deficit = torch.clamp(z_min - z, min=0.0)
    return torch.square(deficit)


def hip_splay_guard(env, q_max: float = 0.25):
    """One-sided soft hip-abduction guard sum(relu(|q_hip| - q_max)^2).

    Zero inside +-q_max (0.25 rad), strongly quadratic outside to eliminate spider-splaying
    and +-0.838 rad hip-stop slamming while keeping FL_calf|trunk clearance wide.
    """
    import torch

    ids = _get_leg_and_wheel_ids(env)
    hip_jids = ids["leg_jids"][0::3]
    q_hip = env.scene["robot"].data.joint_pos[:, hip_jids]
    excess = torch.clamp(torch.abs(q_hip) - q_max, min=0.0)
    return torch.square(excess).sum(dim=1)


def high_z_ceiling(env, z_max: float = 0.465):
    """One-sided ceiling penalty relu(z - z_max)^2 preventing vertical pogo-jumping.

    Zero below z_max (0.465 m), quadratic above so the robot stays in the low-and-long
    42-46.5 cm envelope away from the -0.86 rad knee extension stop.
    """
    import torch

    z = env.scene["robot"].data.root_link_pos_w[:, 2]
    excess = torch.clamp(z - z_max, min=0.0)
    return torch.square(excess)


def stance_retract_vel(
    env,
    sensor_name: str = "wheels_ground_contact",
    dq_target: float = 13.0,
):
    """Reward fast stance thigh retraction (dq_thigh > 0 while wheel is in contact).

    Directly closes the measured stance retraction gap (+8.4 -> 12-14 rad/s) without
    encouraging violent swing cycling (strictly gated by in_contact).
    """
    import torch

    ids = _get_leg_and_wheel_ids(env)
    # leg_jids is [FL_h, FL_t, FL_c, FR_h, FR_t, FR_c, RL_h, RL_t, RL_c, RR_h, RR_t, RR_c]
    thigh_jids = ids["leg_jids"][1::3]
    dq_th = env.scene["robot"].data.joint_vel[:, thigh_jids]  # (B, 4)
    in_contact = (env.scene[sensor_name].data.found > 0).float()
    # Linear ramp up to dq_target (13 rad/s, ~68% of v_nl=19.03)
    r = torch.clamp(dq_th / dq_target, 0.0, 1.0) * in_contact
    gate = _highspeed_gate(env, 4.0, 5.5)
    return gate * r.mean(dim=1)


def highstride_air_time(
    env,
    sensor_name: str = "wheels_ground_contact",
    t_thresh: float = 0.14,
    t_cap: float = 0.28,
):
    """Event-triggered air-time reward on touchdown encouraging longer, lower-cadence strides.

    At 3.0 Hz with 22% duty, swing/air time is ~0.26 s (vs ~0.16-0.19 s at 3.8 Hz).
    Rewards (min(last_air_time, t_cap) - t_thresh) on first_contact when cmd_vx > 3.5 m/s.
    """
    import torch

    sensor = env.scene[sensor_name]
    first_c = sensor.compute_first_contact(env.step_dt).float()
    last_air = torch.clamp(sensor.data.last_air_time, max=t_cap)
    # Mild penalty for choppy < t_thresh contacts, positive reward up to t_cap
    term = torch.clamp(last_air - t_thresh, min=-0.04) * first_c
    gate = _highspeed_gate(env, 3.5, 5.0)
    return gate * term.sum(dim=1)


def ipsilateral_clearance_margin(env, d_safe: float = 0.25, scale: float = 0.04):
    """Proactive ipsilateral front-rear wheel clearance penalty (FL-RL and FR-RR).

    Wheels touch at 2*R = 0.172 m. Penalizes any approach below d_safe (0.25 m = 7.8 cm buffer)
    to prevent scissor-kick self-collisions during high-amplitude stride gaits.
    """
    import torch

    ids = _get_leg_and_wheel_ids(env)
    pos = env.scene["robot"].data.body_link_pos_w[:, ids["wheel_bids"]]  # (B, 4, 3): FL, FR, RL, RR
    d_left = torch.linalg.norm(pos[:, 0] - pos[:, 2], dim=-1)
    d_right = torch.linalg.norm(pos[:, 1] - pos[:, 3], dim=-1)
    v_l = torch.clamp(d_safe - d_left, min=0.0) / scale
    v_r = torch.clamp(d_safe - d_right, min=0.0) / scale
    return torch.square(v_l) + torch.square(v_r)


def fk_ipsilateral_strike(env, d_term: float = 0.195):
    """Hard termination when ipsilateral wheel centers approach < d_term (0.195m = 23mm surface gap).

    Required because mjlab robot collision cfg uses conaffinity=0 (disabling MuJoCo robot-robot
    contacts), so FK distance termination is the exact training proxy for evaluator wheel SC.
    """
    import torch

    ids = _get_leg_and_wheel_ids(env)
    pos = env.scene["robot"].data.body_link_pos_w[:, ids["wheel_bids"]]
    d_left = torch.linalg.norm(pos[:, 0] - pos[:, 2], dim=-1)
    d_right = torch.linalg.norm(pos[:, 1] - pos[:, 3], dim=-1)
    return (d_left < d_term) | (d_right < d_term)


def ref_gait_prior(
    env,
    sensor_name: str = "wheels_ground_contact",
    mode: str = "phase_free",
    anneal_start: int = 400,
    anneal_end: int = 800,
    anneal_end_scale: float = 0.0,
    q_std: float = 0.45,
    dq_std: float = 4.5,
):
    """Annealable IRRL reference gait prior (position + velocity + contact schedule).

    In 'phase_free' mode (default, ideal for stateless MLP), finds the nearest phase bin
    phi* on the reference (q, dq) limit cycle so stance vs swing is uniquely disambiguated
    and 100% observable by the 6-frame MLP, then rewards matching (q_ref, dq_ref, c_ref).
    In 'clock' mode, uses episode time * freq_hz mod 1.
    """
    import torch

    tpl = getattr(env, "_t27_ref_gait", None)
    if tpl is None:
        return torch.zeros(env.num_envs, device=env.device)

    scale = _anneal_factor(env, anneal_start, anneal_end, anneal_end_scale)
    if scale <= 1e-6:
        return torch.zeros(env.num_envs, device=env.device)

    ids = _get_leg_and_wheel_ids(env)
    robot = env.scene["robot"]
    q_leg = robot.data.joint_pos[:, ids["leg_jids"]]    # (B, 12)
    dq_leg = robot.data.joint_vel[:, ids["leg_jids"]]   # (B, 12)

    q_ref = tpl["q_ref"]          # (K, 12)
    dq_ref = tpl["dq_ref"]        # (K, 12)
    c_ref = tpl["contact_ref"]    # (K, 4)
    K = q_ref.shape[0]

    if mode == "clock":
        t = env.episode_length_buf.float() * env.step_dt
        phi = (t * tpl["freq_hz"]) % 1.0
        idx = torch.clamp((phi * K).long(), 0, K - 1)
    else:
        # Joint (q, dq) nearest bin on the reference cycle: disambiguates stance vs swing
        dist2_q = (
            q_leg.square().sum(dim=1, keepdim=True)
            + tpl["q_ref_norm2"].unsqueeze(0)
            - 2.0 * (q_leg @ q_ref.T)
        )
        dist2_dq = (
            dq_leg.square().sum(dim=1, keepdim=True)
            + tpl["dq_ref_norm2"].unsqueeze(0)
            - 2.0 * (dq_leg @ dq_ref.T)
        )
        idx = torch.argmin(dist2_q + 0.01 * dist2_dq, dim=1)

    q_t = q_ref[idx]
    dq_t = dq_ref[idx]
    c_t = c_ref[idx]

    e_q = torch.square(q_leg - q_t).mean(dim=1)
    e_dq = torch.square(dq_leg - dq_t).mean(dim=1)
    r_q = torch.exp(-e_q / (q_std * q_std))
    r_dq = torch.exp(-e_dq / (dq_std * dq_std))

    in_contact = (env.scene[sensor_name].data.found > 0).float()
    r_c = 1.0 - torch.abs(in_contact - c_t).mean(dim=1)

    gate = _highspeed_gate(env, 3.5, 5.0)
    return scale * gate * (0.45 * r_q + 0.35 * r_dq + 0.20 * r_c)


# ---------------------------------------------------------------------------
# Actuator & Reward Configuration Patcher
# ---------------------------------------------------------------------------
def _configure_env(env_cfg, args, ref_dict: dict) -> None:
    import torch
    from mjlab.actuator import DcMotorActuatorCfg
    from mjlab.managers.reward_manager import RewardTermCfg
    from mjlab.managers.scene_entity_config import SceneEntityCfg
    import importlib
    DC = importlib.import_module(f"{TEACHER_PKG}.mjlab.assets.{TEACHER_ROBOT}.{TEACHER_ROBOT}_constants")
    xr = importlib.import_module(f"{TEACHER_PKG}.mjlab.tasks.velocity.mdp.rewards")

    # Physics solver settings matching calibrated evaluator fidelity
    if args.impratio > 0.0:
        env_cfg.sim.mujoco.impratio = float(args.impratio)
    if args.sim_iters > 0:
        env_cfg.sim.mujoco.iterations = int(args.sim_iters)
    if args.dt > 0.0:
        dec = int(round(0.02 / args.dt))
        env_cfg.sim.mujoco.timestep = float(args.dt)
        env_cfg.decimation = dec

    # Exact deploy.yaml hardware actuator contract: kp=40, kd=[1.15, 0.20, 0.05, 0.90]
    d_min = 0 if args.no_delay else 1
    d_max = 0 if args.no_delay else 4
    robot = env_cfg.scene.entities["robot"]
    robot.articulation.actuators = (
        DcMotorActuatorCfg(
            target_names_expr=(".*_hip_joint",),
            stiffness=40.0,
            damping=1.15,
            effort_limit=DC.EFFORT_HIP,
            saturation_effort=DC.EFFORT_HIP,
            velocity_limit=DC.HIP_NO_LOAD_SPEED,
            armature=DC.ARMATURE_LEG,
            delay_min_lag=d_min,
            delay_max_lag=d_max,
            delay_update_period=0,
        ),
        DcMotorActuatorCfg(
            target_names_expr=(".*_thigh_joint",),
            stiffness=40.0,
            damping=0.20,
            effort_limit=DC.EFFORT_HIP,
            saturation_effort=DC.EFFORT_HIP,
            velocity_limit=DC.HIP_NO_LOAD_SPEED,
            armature=DC.ARMATURE_LEG,
            delay_min_lag=d_min,
            delay_max_lag=d_max,
            delay_update_period=0,
        ),
        DcMotorActuatorCfg(
            target_names_expr=(".*_calf_joint",),
            stiffness=40.0,
            damping=0.05,
            effort_limit=DC.EFFORT_KNEE,
            saturation_effort=DC.EFFORT_KNEE,
            velocity_limit=DC.KNEE_NO_LOAD_SPEED,
            armature=DC.ARMATURE_LEG,
            delay_min_lag=d_min,
            delay_max_lag=d_max,
            delay_update_period=0,
        ),
        DcMotorActuatorCfg(
            target_names_expr=(".*_wheel_joint",),
            stiffness=0.0,
            damping=float(args.wheel_kd),
            effort_limit=DC.EFFORT_WHEEL,
            saturation_effort=DC.WHEEL_SATURATION_EFFORT,
            velocity_limit=DC.WHEEL_NO_LOAD_SPEED,
            armature=DC.ARMATURE_WHEEL,
        ),
    )

    # Infinite plane (no world-edge cliff) & friction DR
    if args.plane and not args.terrains:
        env_cfg.scene.terrain.terrain_type = "plane"
        env_cfg.scene.terrain.terrain_generator = None
        env_cfg.curriculum = {k: v for k, v in env_cfg.curriculum.items() if k != "terrain_levels"}
    if args.narrow_dr and not args.wide_friction:
        ff = env_cfg.events["foot_friction"].params
        ff["ranges"] = {0: (0.7, 0.9), 1: (0.015, 0.025), 2: (0.008, 0.012)}

    # Commands: high-speed sprint ceiling up to xmax
    if args.sprint_only:
        tw = env_cfg.commands["twist"]
        tw.rel_atcap_envs = 0.85
        tw.rel_standing_envs = 0.05
        tw.ranges.lin_vel_x = (0.0, float(args.xmax))
        tw.ranges.lin_vel_y = (-0.2, 0.2)
        tw.ranges.ang_vel_z = (-0.2, 0.2)
        if "push_robot" in env_cfg.events:
            env_cfg.events.pop("push_robot", None)
    elif args.robust_sprint:
        tw = env_cfg.commands["twist"]
        tw.rel_atcap_envs = float(args.atcap_frac)
        tw.rel_standing_envs = 0.20
        tw.resampling_time_range = (4.0, 7.0)
        tw.ranges.lin_vel_x = (-0.5, float(args.xmax))
        tw.ranges.lin_vel_y = (-0.6, 0.6)
        tw.ranges.ang_vel_z = (-0.8, 0.8)
        if args.push_y > 0.0 and "push_robot" in env_cfg.events:
            pr = env_cfg.events["push_robot"]
            pr.params["velocity_range"] = {
                **pr.params["velocity_range"],
                "x": (-float(args.push_y), float(args.push_y)),
                "y": (-float(args.push_y), float(args.push_y)),
            }
    else:
        env_cfg.commands["twist"].rel_atcap_envs = float(args.atcap_frac)
        env_cfg.commands["twist"].ranges.lin_vel_x = (-0.5, float(args.xmax))

    # Raise divergence guard slightly so 9-11 m/s bursts never false-trip
    if "bad_root_state" in env_cfg.terminations:
        env_cfg.terminations["bad_root_state"].params = {
            **env_cfg.terminations["bad_root_state"].params,
            "max_lin_vel": 14.0,
        }
    if args.fk_sc_term > 0.0:
        from mjlab.managers.termination_manager import TerminationTermCfg
        env_cfg.terminations["fk_ipsilateral_strike"] = TerminationTermCfg(
            func=fk_ipsilateral_strike,
            params={"d_term": float(args.fk_sc_term)},
        )

    # --- Base Reward Tuning ---
    r = env_cfg.rewards
    # Remove rolling-only air-time suppressors (they directly fight flying stride!)
    for name in ("wheel_air_dwell", "wheel_contact_cycles"):
        r.pop(name, None)

    if "track_lin_vel_x_lin" in r:
        r["track_lin_vel_x_lin"].params = {**r["track_lin_vel_x_lin"].params, "scale": float(args.xmax)}
        r["track_lin_vel_x_lin"].weight = float(args.vx_lin_w)
    if "directional_progress" in r:
        r["directional_progress"].weight = float(args.prog_w)
        r["directional_progress"].params = {
            **r["directional_progress"].params,
            "max_progress_rate": max(float(args.xmax), 3.0),
        }
    if "track_avg_lin_vel_xy" in r:
        r["track_avg_lin_vel_xy"].params = {
            **r["track_avg_lin_vel_xy"].params,
            "std_max": 0.27 * float(args.xmax) * 0.7,
        }
    if "joint_torques" in r:
        r["joint_torques"].weight = 0.0

    # Smoothness & posture balance: light 1st-order rate, stronger 2nd-order jerk, relaxed lin_vel_z
    for name, w in (
        ("base_height", args.base_h),
        ("flat_orientation", args.flat_or),
        ("lin_vel_z", args.lin_vel_z),
        ("joint_pos_penalty", args.jpos_pen),
        ("action_rate", args.act_rate),
        ("smoothness", args.smooth),
        ("wheel_action_rate", args.wheel_act_rate),
        ("wheel_action_smoothness", args.wheel_smooth),
    ):
        if name in r:
            r[name].weight = float(w)

    # --- High-Stride Physics-Guided Additions ---
    if args.com_convex_w > 0.0:
        r["com_vx_convex_bonus"] = RewardTermCfg(
            func=com_vx_convex_bonus,
            weight=float(args.com_convex_w),
            params={"v0": float(args.com_convex_v0)},
        )
    if args.high_z_w > 0.0:
        r["high_z_ceiling"] = RewardTermCfg(
            func=high_z_ceiling,
            weight=-float(args.high_z_w),
            params={"z_max": float(args.z_max)},
        )
    if args.low_z_w > 0.0:
        r["low_z_floor"] = RewardTermCfg(
            func=low_z_floor,
            weight=-float(args.low_z_w),
            params={"z_min": float(args.z_min)},
        )
    if args.hip_splay_w > 0.0:
        r["hip_splay_guard"] = RewardTermCfg(
            func=hip_splay_guard,
            weight=-float(args.hip_splay_w),
            params={"q_max": float(args.hip_splay_max)},
        )
    if args.stance_retract_w > 0.0:
        r["stance_retract_vel"] = RewardTermCfg(
            func=stance_retract_vel,
            weight=float(args.stance_retract_w),
            params={"sensor_name": "wheels_ground_contact", "dq_target": 14.0},
        )
    if args.prespin_w > 0.0:
        r["wheel_prespin_target"] = RewardTermCfg(
            func=wheel_prespin_target,
            weight=float(args.prespin_w),
            params={"target_rad_s": float(ref_dict.get("wheel_target", 40.0)), "std": 8.0},
        )
    if args.backemf_w > 0.0:
        r["wheel_backemf_penalty"] = RewardTermCfg(
            func=wheel_backemf_penalty,
            weight=-float(args.backemf_w),
            params={"limit_rad_s": 44.0},
        )
    if args.td_slip_w > 0.0:
        r["touchdown_slip_braking"] = RewardTermCfg(
            func=touchdown_slip_braking,
            weight=-float(args.td_slip_w),
            params={"sensor_name": "wheels_ground_contact", "deadband_pos": 0.15, "deadband_neg": 0.35, "td_mult": 3.0},
        )
    if args.air_w > 0.0:
        r["highstride_air_time"] = RewardTermCfg(
            func=highstride_air_time,
            weight=float(args.air_w),
            params={"sensor_name": "wheels_ground_contact", "t_thresh": args.air_thresh, "t_cap": args.air_cap},
        )
    if args.clearance_w > 0.0:
        r["ipsilateral_clearance"] = RewardTermCfg(
            func=ipsilateral_clearance_margin,
            weight=-float(args.clearance_w),
            params={"d_safe": args.d_safe, "scale": args.d_safe_scale},
        )
    if args.calf_vel_w > 0.0:
        calf_cfg = SceneEntityCfg("robot", joint_names=(".*_calf_joint",))
        r["calf_vel_reserve"] = RewardTermCfg(
            func=xr.joint_velocity_reserve,
            weight=-float(args.calf_vel_w),
            params={"u0": 0.80, "asset_cfg": calf_cfg, "max_excess": 0.5},
        )
    if args.calf_tau_w > 0.0:
        calf_cfg = SceneEntityCfg("robot", joint_names=(".*_calf_joint",))
        r["calf_torque_reserve"] = RewardTermCfg(
            func=xr.torque_reserve,
            weight=-float(args.calf_tau_w),
            params={"u0": 0.85, "asset_cfg": calf_cfg},
        )
    if args.ref_w > 0.0:
        r["ref_gait_prior"] = RewardTermCfg(
            func=ref_gait_prior,
            weight=float(args.ref_w),
            params={
                "sensor_name": "wheels_ground_contact",
                "mode": args.ref_mode,
                "anneal_start": args.anneal_start,
                "anneal_end": args.anneal_end,
                "anneal_end_scale": args.anneal_end_scale,
            },
        )

    # Optional JSON overrides applied last
    if args.rw:
        for k, w in json.loads(args.rw).items():
            if k in r:
                r[k].weight = float(w)
            else:
                print(f"[T27] WARNING reward {k} not present", flush=True)


def _install_ref_gait_hook(ref_dict: dict, clamp_std: float) -> None:
    """Attach GPU reference gait tensors to env upon runner init (+ optional warm std clamp)."""
    import torch
    import importlib
    Runner = getattr(importlib.import_module(f"{TEACHER_PKG}.mjlab.rl.runner"), TEACHER_RUNNER)

    orig_init = Runner.__init__

    def init_with_ref(self, env, train_cfg, log_dir=None, device="cpu", **kwargs):
        uenv = getattr(env, "unwrapped", env)
        q_t = torch.as_tensor(ref_dict["q_ref"], dtype=torch.float32, device=uenv.device)
        dq_t = torch.as_tensor(ref_dict["dq_ref"], dtype=torch.float32, device=uenv.device)
        c_t = torch.as_tensor(ref_dict["contact_ref"], dtype=torch.float32, device=uenv.device)
        uenv._t27_ref_gait = {
            "name": ref_dict["name"],
            "freq_hz": float(ref_dict["freq_hz"]),
            "q_ref": q_t,
            "q_ref_norm2": q_t.square().sum(dim=1),
            "dq_ref": dq_t,
            "dq_ref_norm2": dq_t.square().sum(dim=1),
            "contact_ref": c_t,
        }
        print(
            f"[T27] attached ref gait '{ref_dict['name']}' "
            f"(freq={ref_dict['freq_hz']:.2f} Hz, K={q_t.shape[0]}, device={uenv.device})",
            flush=True,
        )
        orig_init(self, env, train_cfg, log_dir=log_dir, device=device, **kwargs)

    Runner.__init__ = init_with_ref

    if clamp_std > 0.0:
        orig_ws = Runner.warm_start

        def warm_start_clamped(self, path: str) -> None:
            orig_ws(self, path)
            dist = getattr(self.alg.actor, "distribution", None)
            if dist is not None and hasattr(dist, "std_param"):
                with torch.no_grad():
                    before = (float(dist.std_param.min()), float(dist.std_param.max()))
                    dist.std_param.data.clamp_(max=clamp_std)
                    after = (float(dist.std_param.min()), float(dist.std_param.max()))
                print(f"[T27] clamped actor std_param: {before} -> {after}", flush=True)

        Runner.warm_start = warm_start_clamped


def main() -> None:
    ap = argparse.ArgumentParser(description="T27 High-Stride IRRL + Physics-Guided Trainer")
    ap.add_argument("--run_name", type=str, default="t27_s1")
    ap.add_argument("--num_envs", type=int, default=4096)
    ap.add_argument("--max_iter", type=int, default=800)
    ap.add_argument("--save_interval", type=int, default=100)
    ap.add_argument("--seed", type=int, default=101)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--schedule", type=str, default="adaptive")
    ap.add_argument("--entropy_coef", type=float, default=0.002)
    ap.add_argument("--init_std", type=float, default=0.8)
    ap.add_argument("--std_max", type=float, default=0.8)
    ap.add_argument("--clamp_std", type=float, default=0.0)
    ap.add_argument("--critic_warmup", type=int, default=0)
    ap.add_argument("--warm_start", type=str, default="")
    ap.add_argument("--full_warm", action="store_true")

    # Sim & hardware contract
    ap.add_argument("--plane", action="store_true", default=True)
    ap.add_argument("--narrow_dr", action="store_true", default=True)
    ap.add_argument("--no_delay", action="store_true", default=True)
    ap.add_argument("--dt", type=float, default=0.001)
    ap.add_argument("--impratio", type=float, default=100.0)
    ap.add_argument("--sim_iters", type=int, default=20)
    ap.add_argument("--wheel_kd", type=float, default=0.90)
    ap.add_argument("--strike_force", type=float, default=1.0)
    ap.add_argument("--xmax", type=float, default=9.5)
    ap.add_argument("--xmin", type=float, default=9.5)
    ap.add_argument("--stop_prob", type=float, default=0.20)
    ap.add_argument("--sprint_only", action="store_true", help="pure high-speed sprint specialist env (85% at-cap, no stops/pushes/payload)")
    ap.add_argument("--robust_sprint", action="store_true", help="full-envelope robustness polish (stops, standing, low/mid speed, pushes, payload, friction) while keeping ~55-60% sprint")
    ap.add_argument("--atcap_frac", type=float, default=0.55, help="fraction of envs sampled at top speed cap")
    ap.add_argument("--zero_frac", type=float, default=0.8, help="fraction of envs with nominal (zero) payload")
    ap.add_argument("--push_y", type=float, default=0.0, help="sideways shove band m/s (e.g. 1.2 for 250N/0.1s)")
    ap.add_argument("--wide_friction", action="store_true", help="keep full (0.3, 1.2) sliding friction DR instead of narrow (0.7, 0.9)")
    ap.add_argument("--brake_pitch", type=float, default=0.0, help="pitch/pitch-rate penalty during braking stops")
    ap.add_argument("--terrains", type=str, default="", help="optional JSON terrain mix (disables --plane if non-empty)")

    # Core velocity & smoothness weights
    ap.add_argument("--prog_w", type=float, default=3.2)
    ap.add_argument("--vx_lin_w", type=float, default=1.6)
    ap.add_argument("--base_h", type=float, default=-1.5)
    ap.add_argument("--flat_or", type=float, default=-1.5)
    ap.add_argument("--lin_vel_z", type=float, default=-0.5)
    ap.add_argument("--jpos_pen", type=float, default=-0.01)
    ap.add_argument("--act_rate", type=float, default=-0.005)
    ap.add_argument("--smooth", type=float, default=-0.010)
    ap.add_argument("--wheel_act_rate", type=float, default=-0.01)
    ap.add_argument("--wheel_smooth", type=float, default=-0.005)
    ap.add_argument("--stance_retract_w", type=float, default=0.0)
    ap.add_argument("--com_convex_w", type=float, default=0.0, help="weight of relu(min(v_com_x, cmd_vx) - v0)^2")
    ap.add_argument("--com_convex_v0", type=float, default=5.5)
    ap.add_argument("--high_z_w", type=float, default=0.0, help="one-sided relu(z - z_max)^2 pogo ceiling penalty")
    ap.add_argument("--z_max", type=float, default=0.465)
    ap.add_argument("--low_z_w", type=float, default=0.0, help="one-sided relu(z_min - z)^2 belly-crawl floor penalty")
    ap.add_argument("--z_min", type=float, default=0.41)
    ap.add_argument("--hip_splay_w", type=float, default=0.0, help="one-sided sum(relu(|q_hip| - q_max)^2) hip-splay guard")
    ap.add_argument("--hip_splay_max", type=float, default=0.25)
    ap.add_argument("--sym_loss", type=float, default=0.0, help="L-R mirror loss coeff on straight commands")
    ap.add_argument("--straight_yaw", type=float, default=0.0, help="squared yaw-rate penalty on straight commands")

    # Physics-guided high-stride terms
    ap.add_argument("--prespin_w", type=float, default=0.6)
    ap.add_argument("--backemf_w", type=float, default=0.05)
    ap.add_argument("--td_slip_w", type=float, default=0.4)
    ap.add_argument("--air_w", type=float, default=1.2)
    ap.add_argument("--air_thresh", type=float, default=0.14)
    ap.add_argument("--air_cap", type=float, default=0.28)
    ap.add_argument("--clearance_w", type=float, default=1.0)
    ap.add_argument("--d_safe", type=float, default=0.25)
    ap.add_argument("--d_safe_scale", type=float, default=0.04)
    ap.add_argument("--fk_sc_term", type=float, default=0.0, help="hard FK termination if FL-RL or FR-RR wheel dist < d_term (e.g. 0.195 m)")
    ap.add_argument("--calf_vel_w", type=float, default=0.30)
    ap.add_argument("--calf_tau_w", type=float, default=0.20)

    # IRRL reference gait prior
    ap.add_argument("--ref_path", type=str, default="")
    ap.add_argument("--ref_template", type=str, default="")
    ap.add_argument("--ref_gait", type=str, default="trot", choices=("trot", "gallop", "bound"))
    ap.add_argument("--ref_freq", type=float, default=3.0)
    ap.add_argument("--ref_hip_off", type=float, default=0.0)
    ap.add_argument("--ref_mode", type=str, default="phase_free", choices=("phase_free", "clock"))
    ap.add_argument("--ref_w", type=float, default=1.2)
    ap.add_argument("--anneal_start", type=int, default=400)
    ap.add_argument("--anneal_end", type=int, default=800)
    ap.add_argument("--anneal_end_scale", type=float, default=0.2)

    ap.add_argument("--rw", type=str, default="", help="JSON reward overrides")
    ap.add_argument("--smoke", action="store_true", help="15-iteration smoke test")
    args = ap.parse_args()

    if args.smoke:
        args.max_iter = 15
        args.save_interval = 15
        if args.run_name == "t27_s1":
            args.run_name = "smoke15"

    os.environ["DARK_CRITIC_WARMUP"] = str(args.critic_warmup)
    if args.full_warm:
        os.environ["DARK_WARM_ACTOR_ONLY"] = "0"
    if args.sym_loss > 0.0:
        os.environ["DARK_SYM_LOSS"] = str(args.sym_loss)
        os.environ["DARK_SYM_STRAIGHT"] = "1"
        os.environ["DARK_SYM_VMIN"] = "1.0"
    if args.straight_yaw > 0.0:
        os.environ["DARK_STRAIGHT_YAW"] = str(args.straight_yaw)
    if args.sprint_only:
        os.environ["DARK_L_PROB"] = "0.25"
        os.environ["DARK_L_VFRAC"] = "0.75"
        os.environ["DARK_L_HOLD"] = "12.0"
        os.environ["DARK_ZERO_FRAC"] = "1.0"
        args.stop_prob = 0.0
    elif args.robust_sprint:
        os.environ["DARK_L_PROB"] = "0.55"
        os.environ["DARK_L_VFRAC"] = "0.35"
        os.environ["DARK_L_HOLD"] = "8.0"
        os.environ["DARK_L_STOP_HOLD"] = "4.0"
        os.environ["DARK_ZERO_FRAC"] = str(args.zero_frac)
        if args.push_y > 0.0:
            os.environ["DARK_PUSH_Y"] = str(args.push_y)
        if args.brake_pitch > 0.0:
            os.environ["DARK_BRAKE_PITCH"] = str(args.brake_pitch)
    _set_base_env(
        xmax=args.xmax,
        xmin=args.xmin,
        stop_prob=args.stop_prob,
        strike_force=args.strike_force,
        terrains_json=args.terrains if args.terrains else '{"flat": 1.0}',
    )
    if args.warm_start:
        os.environ[TEACHER_WARM_ENV] = os.path.abspath(args.warm_start)
    else:
        os.environ.pop(TEACHER_WARM_ENV, None)

    # Load external verified ref gait if provided and present, else fallback
    ref_dict = None
    if args.ref_path:
        ref_dict = _load_external_ref_gait(args.ref_path, args.ref_template)
        if ref_dict is None:
            print(f"[T27] ref_path '{args.ref_path}' not found/loadable; using built-in template", flush=True)
    if ref_dict is None:
        ref_dict = _build_builtin_ref_gait(
            gait_type=args.ref_gait,
            freq_hz=args.ref_freq,
            hip_offset=args.ref_hip_off,
        )

    import mjlab.tasks  # noqa: F401
    import importlib
    importlib.import_module(f"{TEACHER_PKG}.mjlab.tasks")
    from mjlab.scripts.train import TrainConfig, run_train
    from mjlab.tasks.registry import load_env_cfg, load_rl_cfg

    _install_ref_gait_hook(ref_dict, args.clamp_std)

    task_id = TEACHER_TASK
    env_cfg = load_env_cfg(task_id)
    agent_cfg = load_rl_cfg(task_id)
    env_cfg.scene.num_envs = args.num_envs
    _configure_env(env_cfg, args, ref_dict)

    dist = agent_cfg.actor.distribution_cfg
    if args.std_max > 0.0:
        dist["std_range"] = (1e-6, float(args.std_max))
    if args.init_std > 0.0:
        dist["init_std"] = float(args.init_std)

    agent_cfg.seed = args.seed
    agent_cfg.max_iterations = args.max_iter
    agent_cfg.save_interval = args.save_interval
    agent_cfg.logger = "tensorboard"
    agent_cfg.experiment_name = "T27_highstride"
    agent_cfg.run_name = args.run_name
    agent_cfg.algorithm.learning_rate = args.lr
    agent_cfg.algorithm.schedule = args.schedule
    agent_cfg.algorithm.entropy_coef = args.entropy_coef
    agent_cfg.algorithm.gamma = 0.995

    log_dir = Path(__file__).resolve().parent / args.run_name
    os.environ["CUDA_VISIBLE_DEVICES"] = os.environ.get("CUDA_VISIBLE_DEVICES") or "0"
    os.environ["MUJOCO_GL"] = "egl"

    print(
        f"[T27] starting {args.run_name}: num_envs={args.num_envs} max_iter={args.max_iter} "
        f"dt={args.dt} wheel_kd={args.wheel_kd} xmax={args.xmax} ref={ref_dict['name']} "
        f"ref_w={args.ref_w} ({args.ref_mode}) log_dir={log_dir}",
        flush=True,
    )
    print("[T27] active rewards:", sorted(env_cfg.rewards.keys()), flush=True)
    cfg = TrainConfig(env=env_cfg, agent=agent_cfg, gpu_ids=[0])
    run_train(task_id, cfg, log_dir)


if __name__ == "__main__":
    main()
