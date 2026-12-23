#!/usr/bin/env python3
"""Unified Mirrored-P50 Ground Locomotion Trainer (0-11 m/s, Stops, Turns, Strafe, Payload 0-10 kg).

Single lightweight policy replacing fast + sprint + lateral + afterburner_router + lateral_switch:
  - Enforces 4-quadrant mirrored P50 quadratic leg torque-speed curve (wheels stay linear DC).
  - Unfrozen 360-512-256-128-16 ELU actor + MultiScaleEstimator (25-frame TCN + 3 EMAs ->
    calibrated Gaussian NLL (mu, sigma) + 16-d latent z) + zero-init FiLM conditioning.
  - Losslessly warm-startable from t27_gallop_s5_9plus/model_999.pt (unfrozen MLP by default).
  - Online supervised estimator updates via separate AdamW optimizer inside alg.update().
  - Anti-hip-sway & COT rewards: body-XZ-only ipsilateral clearance, tightened speed-conditioned
    hip guard + dq_hip^2 + hip smoothness, low-speed wheel-rolling bias, speed-tapered COT.
  - Curriculum-gated DR (0-15 ms delay, friction, rolling res, motor strength, kp/kd, IMU tilt,
    gyro bias, 0-10 kg payload, pushes, primitive box bumps).
"""

from __future__ import annotations

import argparse
import copy
import importlib
import os
import sys
from pathlib import Path

UP50_DIR = Path(__file__).resolve().parent
WORK_DIR = UP50_DIR.parent
if str(UP50_DIR) not in sys.path:
    sys.path.insert(0, str(UP50_DIR))

TSRC = Path(os.environ.get("TEACHER_SRC", str(WORK_DIR / "teacher_src")))
TEACHER_PKG = os.environ.get("TEACHER_PKG", "teacher_package")
if str(TSRC) not in sys.path:
    sys.path.insert(0, str(TSRC))

import actuator_p50 as A50  # noqa: E402
import commands_dr as CDR  # noqa: E402
import estimator as EST  # noqa: E402
import rewards as REW  # noqa: E402


def _resolve_teacher_symbols() -> dict:
    """Resolve robot asset module, launch task id, runner class, and warm-start env var from TEACHER_PKG."""
    robot_mod = os.environ.get("TEACHER_ROBOT_MOD", "").strip()
    if not robot_mod:
        assets_dir = TSRC / TEACHER_PKG / "mjlab" / "assets"
        cands = [
            p.name
            for p in sorted(assets_dir.iterdir())
            if p.is_dir() and not p.name.startswith("_") and (p / f"{p.name}_constants.py").is_file()
        ]
        if len(cands) != 1:
            raise RuntimeError(f"Expected 1 robot asset module under {assets_dir}, found {cands}")
        robot_mod = cands[0]

    runner_mod = importlib.import_module(f"{TEACHER_PKG}.mjlab.rl.runner")
    runner_name = os.environ.get("TEACHER_RUNNER", "").strip()
    if runner_name:
        runner_cls = getattr(runner_mod, runner_name)
    else:
        r_cands = [
            obj
            for obj in vars(runner_mod).values()
            if isinstance(obj, type) and obj.__module__ == runner_mod.__name__ and hasattr(obj, "warm_start")
        ]
        if len(r_cands) != 1:
            raise RuntimeError(
                f"Expected 1 runner class in {runner_mod.__name__}, found {[c.__name__ for c in r_cands]}"
            )
        runner_cls = r_cands[0]

    warm_env = os.environ.get("TEACHER_WARM_ENV", "").strip() or str(
        getattr(runner_mod, "_WARM_START_ENV", "WARM_START")
    )

    import mjlab.tasks  # noqa: F401

    importlib.import_module(f"{TEACHER_PKG}.mjlab.tasks")
    from mjlab.tasks.registry import list_tasks

    task_id = os.environ.get("TEACHER_TASK", "").strip()
    if not task_id:
        t_cands = [t for t in list_tasks() if "Launch" in t]
        if len(t_cands) != 1:
            raise RuntimeError(f"Expected 1 Launch task in registry, found {t_cands}")
        task_id = t_cands[0]

    return {
        "robot_mod": robot_mod,
        "runner_cls": runner_cls,
        "warm_env": warm_env,
        "task_id": task_id,
    }


def _set_base_env(xmax: float, stop_prob: float, terrains_json: str) -> None:
    defaults = {
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        "RLX_LAUNCH_BASE": "rolling",
        "RLX_WHEEL_KD": "0.9",
        "RLX_L_EP": "25.0",
        "RLX_L_HOLD": "6.0",
        "RLX_L_VFRAC": "0.35",
        "RLX_L_PROB": "0.20",
        "RLX_L_STOP_PROB": str(stop_prob),
        "RLX_L_TRACK_M": "0.34",
        "RLX_L_STRIKE": "1.0",
        "RLX_XMIN": "0.0",
        "RLX_XMAX": str(xmax),
        "RLX_V_CAP": "1",
        "RLX_L_OVER": "-0.1",
        "RLX_TERM_W": "-750",
        "RLX_X_LANE": "0.25",
        "RLX_X_LANE_E0": "1.0",
        "RLX_X_LANE_S0": "0.3",
        "RLX_YAW_TRUE": "1",
        "RLX_GAMMA": "0.995",
        "RLX_CRITIC_LANE": "1",
        "RLX_WARM_ACTOR_ONLY": "0",
        "RLX_FIELD": "1",
        "RLX_FIELD_CONTACT": "1",
        "RLX_GYRO": "1",
        "RLX_TERRAINS": terrains_json,
        "RLX_ZERO_FRAC": "0.25",
    }
    for k, v in defaults.items():
        os.environ.setdefault(k, v)


def _configure_env(env_cfg, args, robot_mod: str) -> dict:
    from mjlab.actuator import DcMotorActuatorCfg
    from mjlab.managers.curriculum_manager import CurriculumTermCfg
    from mjlab.managers.event_manager import EventTermCfg
    from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg
    from mjlab.managers.reward_manager import RewardTermCfg
    from mjlab.managers.termination_manager import TerminationTermCfg

    DC = importlib.import_module(f"{TEACHER_PKG}.mjlab.assets.{robot_mod}.{robot_mod}_constants")
    MirroredP50LegActuatorCfg, _ = A50.build_mjlab_mirrored_p50_actuator_cls()

    # Physics fidelity: dt=0.001 (decimation=20 -> 50 Hz policy), elliptic cone
    env_cfg.sim.mujoco.timestep = float(args.dt)
    env_cfg.decimation = int(round(0.02 / float(args.dt)))
    env_cfg.sim.mujoco.impratio = float(args.impratio)
    env_cfg.sim.mujoco.iterations = int(args.sim_iters)

    # Mirrored P50 leg actuators (with delay buffer pre-allocated to delay_max_ms) + untouched linear DC wheels
    delay_max_steps = int(round(float(args.delay_max_ms) / (float(args.dt) * 1000.0)))
    robot = env_cfg.scene.entities["robot"]
    hip_kd = float(os.environ.get("SF_HIP_KD", "1.15"))
    thigh_kd = float(os.environ.get("SF_THIGH_KD", "0.20"))
    calf_kd = float(os.environ.get("SF_CALF_KD", "0.05"))
    robot.articulation.actuators = (
        MirroredP50LegActuatorCfg(
            target_names_expr=(".*_hip_joint",),
            stiffness=40.0,
            damping=hip_kd,
            effort_limit=A50.HIP_PLATEAU_NM,
            saturation_effort=A50.HIP_PLATEAU_NM,
            velocity_limit=A50.HIP_ZERO_TORQUE_RAD_S,
            armature=DC.ARMATURE_LEG,
            gear_mult=1.0,
            delay_min_lag=0,
            delay_max_lag=delay_max_steps,
            delay_update_period=0,
        ),
        MirroredP50LegActuatorCfg(
            target_names_expr=(".*_thigh_joint",),
            stiffness=40.0,
            damping=thigh_kd,
            effort_limit=A50.HIP_PLATEAU_NM,
            saturation_effort=A50.HIP_PLATEAU_NM,
            velocity_limit=A50.HIP_ZERO_TORQUE_RAD_S,
            armature=DC.ARMATURE_LEG,
            gear_mult=1.0,
            delay_min_lag=0,
            delay_max_lag=delay_max_steps,
            delay_update_period=0,
        ),
        MirroredP50LegActuatorCfg(
            target_names_expr=(".*_calf_joint",),
            stiffness=40.0,
            damping=calf_kd,
            effort_limit=A50.KNEE_PLATEAU_NM,
            saturation_effort=A50.KNEE_PLATEAU_NM,
            velocity_limit=A50.KNEE_ZERO_TORQUE_RAD_S,
            armature=DC.ARMATURE_LEG,
            gear_mult=A50.KNEE_REDUCTION,
            delay_min_lag=0,
            delay_max_lag=delay_max_steps,
            delay_update_period=0,
        ),
        DcMotorActuatorCfg(
            target_names_expr=(".*_wheel_joint",),
            stiffness=0.0,
            damping=DC.WHEEL_DAMPING,
            effort_limit=DC.EFFORT_WHEEL,
            saturation_effort=DC.WHEEL_SATURATION_EFFORT,
            velocity_limit=DC.WHEEL_NO_LOAD_SPEED,
            armature=DC.ARMATURE_WHEEL,
        ),
    )

    # Terrain: infinite plane by default (or primitive box-bump terrain mix if --terrains given; NO heightfield artefact)
    if not args.terrains:
        env_cfg.scene.terrain.terrain_type = "plane"
        env_cfg.scene.terrain.terrain_generator = None
        env_cfg.curriculum = {k: v for k, v in env_cfg.curriculum.items() if k != "terrain_levels"}

    # Stratified multi-regime command sampler (placed after twist & launch)
    tw = env_cfg.commands["twist"]
    tw.ranges.lin_vel_x = (-0.5, float(args.xmax))
    tw.ranges.lin_vel_y = (-0.8, 0.8)
    tw.ranges.ang_vel_z = (-1.0, 1.0)
    env_cfg.commands["stratified_unified"] = CDR.build_stratified_command_cfg(
        xmax=float(args.xmax),
        p_stand=0.08,
        p_low=0.14,
        p_strafe=0.08,
        p_mid=0.15,
        p_high=0.55,
        stop_prob=float(args.stop_prob),
    )

    # Wrap actor IMU terms so tilt & gyro bias apply identically to actor & estimator
    actor_terms = env_cfg.observations["actor"].terms
    if "projected_gravity" in actor_terms:
        actor_terms["projected_gravity"].func = CDR.projected_gravity
    if "base_ang_vel" in actor_terms:
        actor_terms["base_ang_vel"].func = CDR.builtin_sensor

    # Attach estimator obs groups (25-frame proprio history, 3-timescale EMA, 15-d ground-truth targets)
    est_terms = {
        k: copy.deepcopy(actor_terms[k])
        for k in ("base_ang_vel", "projected_gravity", "joint_pos", "joint_vel", "actions")
    }
    env_cfg.observations["est_hist"] = ObservationGroupCfg(
        terms=est_terms,
        concatenate_terms=True,
        enable_corruption=True,
        history_length=EST.HIST_LEN,
    )
    env_cfg.observations["est_ema"] = ObservationGroupCfg(
        terms={"ema_proprio": ObservationTermCfg(func=CDR.build_est_ema_obs, clip=(-100.0, 100.0))},
        concatenate_terms=True,
        enable_corruption=False,
    )
    env_cfg.observations["est_cal"] = ObservationGroupCfg(
        terms={"cal_state": ObservationTermCfg(func=CDR.build_est_cal_obs, clip=(-100.0, 100.0))},
        concatenate_terms=True,
        enable_corruption=False,
    )
    env_cfg.observations["est_targets"] = ObservationGroupCfg(
        terms={"phys_targets": ObservationTermCfg(func=EST.build_est_targets, clip=(-100.0, 100.0))},
        concatenate_terms=True,
        enable_corruption=False,
    )

    # Append 15-d privileged physical targets to the asymmetric critic as well
    if "critic" in env_cfg.observations:
        env_cfg.observations["critic"].terms["up50_priv_targets"] = ObservationTermCfg(
            func=EST.build_est_targets,
            clip=(-100.0, 100.0),
        )

    # Terminations: body-XZ sagittal ipsilateral strike (cannot be cheated by splaying hips!)
    if "bad_root_state" in env_cfg.terminations:
        env_cfg.terminations["bad_root_state"].params = {
            **env_cfg.terminations["bad_root_state"].params,
            "max_lin_vel": 14.0,
        }
    env_cfg.terminations["fk_sagittal_strike"] = TerminationTermCfg(
        func=REW.fk_sagittal_strike,
        params={"d_term": float(args.fk_sc_term)},
    )

    # Rewards: unified multi-regime + anti-hip-sway + speed-tapered COT + XZ clearance + strafe
    r = env_cfg.rewards
    for dead in (
        "wheel_air_dwell",
        "wheel_contact_cycles",
        "joint_torques",
        "soft_landing",
        "ground_reaction_force_moving",
        "leg_barrier",
        "joint_deviation_hip",
        "launch_heading",
    ):
        r.pop(dead, None)

    if "track_lin_vel_x_lin" in r:
        r["track_lin_vel_x_lin"].params = {**r["track_lin_vel_x_lin"].params, "scale": float(args.xmax)}
        r["track_lin_vel_x_lin"].weight = 2.5
    if "directional_progress" in r:
        r["directional_progress"].weight = 6.0
        r["directional_progress"].params = {**r["directional_progress"].params, "max_progress_rate": float(args.xmax)}
    for k_base, w_base in (
        ("action_rate", -0.005),
        ("smoothness", -0.015),
        ("joint_pos_penalty", -0.01),
        ("lin_vel_z", -0.4),
        ("flat_orientation", -3.5),
        ("base_height", -1.5),
        ("wheel_action_rate", -0.001),
        ("wheel_action_smoothness", -0.0005),
    ):
        if k_base in r:
            r[k_base].weight = float(w_base)

    if "track_ang_vel_z" in r:
        r["track_ang_vel_z"].weight = float(args.yaw_w)
    if "x_lane" in r:
        r["x_lane"].weight = -0.25

    r["safe_com_vx_convex_bonus"] = RewardTermCfg(
        func=REW.safe_com_vx_convex_bonus, weight=float(args.com_convex_w), params={"v0": float(args.com_convex_v0)}
    )
    r["strafe_two_scale_tracking"] = RewardTermCfg(
        func=REW.strafe_two_scale_tracking, weight=float(args.strafe_w), params={"std_narrow": 0.25, "std_wide": 0.70}
    )
    r["yaw_two_scale_tracking"] = RewardTermCfg(
        func=REW.yaw_two_scale_tracking, weight=float(args.yaw_two_w), params={"std_narrow": 0.20, "std_wide": 0.70}
    )
    if args.ref_w > 0.0:
        r["sagittal_ref_gait_prior"] = RewardTermCfg(
            func=REW.sagittal_ref_gait_prior,
            weight=float(args.ref_w),
            params={
                "sensor_name": "wheels_ground_contact",
                "v_gate_lo": 6.0,
                "v_gate_hi": 7.0,
                "anneal_start": int(args.ref_anneal_start),
                "anneal_end": int(args.ref_anneal_end),
            },
        )
    r["sagittal_ipsilateral_clearance"] = RewardTermCfg(
        func=REW.sagittal_ipsilateral_clearance,
        weight=-float(args.clearance_w),
        params={"d_safe": 0.25, "scale": 0.05},
    )
    r["hip_splay_guard_speed_cond"] = RewardTermCfg(
        func=REW.hip_splay_guard_speed_cond,
        weight=-float(args.hip_splay_w),
        params={"q_max_low": 0.06, "q_max_high": 0.20, "strafe_relax": 0.20},
    )
    r["hip_velocity_penalty"] = RewardTermCfg(
        func=REW.hip_velocity_penalty, weight=-float(args.hip_vel_w), params={"low_mult": 4.0}
    )
    r["hip_action_rate_penalty"] = RewardTermCfg(
        func=REW.hip_action_rate_penalty, weight=-float(args.hip_act_w), params={"low_mult": 4.0}
    )
    r["low_speed_rolling_bias"] = RewardTermCfg(
        func=REW.low_speed_rolling_bias,
        weight=-float(args.roll_bias_w),
        params={"sensor_name": "wheels_ground_contact"},
    )
    r["mechanical_cot_penalty"] = RewardTermCfg(
        func=REW.mechanical_cot_penalty, weight=-float(args.cot_w), params={"high_taper": 0.0}
    )
    r["wrong_way_and_stand_drift"] = RewardTermCfg(
        func=REW.wrong_way_and_stand_drift_penalty, weight=-float(args.drift_w)
    )
    r["wheel_prespin_target"] = RewardTermCfg(
        func=REW.wheel_prespin_target, weight=10.0, params={"target_rad_s": 40.0, "std": 8.0}
    )
    r["wheel_backemf_penalty"] = RewardTermCfg(
        func=REW.wheel_backemf_penalty, weight=-0.05, params={"limit_rad_s": 44.0}
    )
    r["touchdown_slip_braking"] = RewardTermCfg(
        func=REW.touchdown_slip_braking, weight=-3.0, params={"sensor_name": "wheels_ground_contact"}
    )
    r["stance_retract_vel"] = RewardTermCfg(
        func=REW.stance_retract_vel, weight=4.5, params={"sensor_name": "wheels_ground_contact", "dq_target": 14.0}
    )
    r["calf_vel_reserve"] = RewardTermCfg(func=REW.calf_vel_reserve, weight=-0.15, params={"v_thresh": 11.5})
    r["highstride_air_time"] = RewardTermCfg(
        func=REW.highstride_air_time, weight=2.5, params={"sensor_name": "wheels_ground_contact"}
    )
    r["low_z_floor"] = RewardTermCfg(func=REW.low_z_floor, weight=-120.0, params={"z_min": 0.41})
    r["high_z_ceiling"] = RewardTermCfg(func=REW.high_z_ceiling, weight=-30.0, params={"z_max": 0.485})

    # DR Events & Performance-Gated Curriculum (45% nominal dry/unloaded envs preserved at full dr_level=1.0)
    dr_spec = {
        "xmax": float(args.xmax),
        "nom_env_frac": 0.45,
        "delay_max_steps": delay_max_steps,
        "mu_lo": 0.35,
        "mu_hi": 1.10,
        "torsion_lo": 0.005,
        "torsion_hi": 0.04,
        "rollres_lo": 0.002,
        "rollres_hi": 0.018,
        "alpha_lo": CDR.mass_delta_to_alpha(0.0),
        "alpha_hi": CDR.mass_delta_to_alpha(float(args.payload_max_kg)),
        "com_xy": 0.07,
        "com_z_lo": -0.02,
        "com_z_hi": 0.14,
        "push_vel_xy": float(args.push_vel_xy),
    }

    env_cfg.events["up50_motor_strength"] = EventTermCfg(
        func=CDR.randomize_motor_strength, mode="reset", params={"lo": 0.85, "hi": 1.10}
    )
    env_cfg.events["up50_pd_gains"] = EventTermCfg(
        func=CDR.randomize_pd_gains, mode="reset", params={"kp_lo": 0.85, "kp_hi": 1.15, "kd_lo": 0.85, "kd_hi": 1.15}
    )
    env_cfg.events["up50_imu_faults"] = EventTermCfg(
        func=CDR.sample_imu_faults, mode="reset", params={"tilt_deg": 2.5, "gyro_bias": 0.01}
    )
    env_cfg.curriculum["up50_dr_curr"] = CurriculumTermCfg(
        func=CDR.dr_curriculum_step,
        params={
            "spec": dr_spec,
            "init_level": float(args.dr_init),
            "step": float(args.curr_step),
            "cooldown_iters": int(args.curr_cooldown),
            "min_vx": float(args.curr_min_vx),
            "max_fall_rate": float(args.curr_max_fall),
        },
    )
    return dr_spec


def _load_sagittal_ref_gait(ref_path: str) -> dict | None:
    """Load verified sagittal gallop (dq_hip=0, 232 mm XZ clearance) from ref_gaits_8p5ms.py."""
    p = Path(ref_path)
    if not p.is_file():
        return None
    import importlib.util
    import numpy as np

    spec = importlib.util.spec_from_file_location("up50_ref_gaits", str(p))
    if spec is None or spec.loader is None:
        return None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    gait = mod.load_ref_gait("transverse_gallop")
    phi = np.linspace(0.0, 1.0, 128, endpoint=False)
    q_12, dq_16, c_4 = gait.eval_numpy(phi)
    leg_idx = getattr(mod, "LEG_IDX_16", (0, 1, 2, 4, 5, 6, 8, 9, 10, 12, 13, 14))
    dq_12 = dq_16[:, leg_idx]
    return {
        "q_ref": q_12.astype(np.float32),
        "dq_ref": dq_12.astype(np.float32),
        "contact_ref": c_4.astype(np.float32),
    }


def _mirror_proprio_54(x54: "torch.Tensor", p16: "torch.Tensor", s16: "torch.Tensor") -> "torch.Tensor":
    """Mirror (..., 54) proprioception frame [gyro(3), grav(3), q_rel(16), dq(16), act(16)] left <-> right."""
    import torch

    dev = x54.device
    g_s = torch.tensor([-1.0, 1.0, -1.0], device=dev, dtype=x54.dtype)
    gr_s = torch.tensor([1.0, -1.0, 1.0], device=dev, dtype=x54.dtype)
    return torch.cat(
        (
            x54[..., 0:3] * g_s,
            x54[..., 3:6] * gr_s,
            x54[..., 6:22][..., p16] * s16,
            x54[..., 22:38][..., p16] * s16,
            x54[..., 38:54][..., p16] * s16,
        ),
        dim=-1,
    )


def _mirror_actor_360(x360: "torch.Tensor", p16: "torch.Tensor", s16: "torch.Tensor") -> "torch.Tensor":
    """Mirror (B, 360) term-major oldest-first actor obs left <-> right."""
    import torch

    B = x360.shape[0]
    dev = x360.device
    dt = x360.dtype
    c_s = torch.tensor([1.0, -1.0, -1.0], device=dev, dtype=dt)
    g_s = torch.tensor([-1.0, 1.0, -1.0], device=dev, dtype=dt)
    gr_s = torch.tensor([1.0, -1.0, 1.0], device=dev, dtype=dt)
    po_s = torch.tensor([1.0, 1.0, -1.0], device=dev, dtype=dt)
    return torch.cat(
        (
            (x360[:, 0:18].reshape(B, 6, 3) * c_s).reshape(B, 18),
            (x360[:, 18:36].reshape(B, 6, 3) * g_s).reshape(B, 18),
            (x360[:, 36:54].reshape(B, 6, 3) * gr_s).reshape(B, 18),
            (x360[:, 54:150].reshape(B, 6, 16)[:, :, p16] * s16).reshape(B, 96),
            (x360[:, 150:246].reshape(B, 6, 16)[:, :, p16] * s16).reshape(B, 96),
            (x360[:, 246:342].reshape(B, 6, 16)[:, :, p16] * s16).reshape(B, 96),
            (x360[:, 342:360].reshape(B, 6, 3) * po_s).reshape(B, 18),
        ),
        dim=1,
    )


def _install_hooks(args, dr_spec: dict, runner_cls) -> None:
    import torch
    from rsl_rl.algorithms import PPO

    Runner = runner_cls
    UnifiedFiLMMLPActor = EST.build_unified_film_actor_class()

    orig_construct = PPO.construct_algorithm

    def construct_unified(obs, env, cfg, device):
        actor_cfg = copy.deepcopy(cfg["actor"])
        alg = orig_construct(obs, env, cfg, device)
        actor_cfg.pop("class_name", None)
        film_actor = UnifiedFiLMMLPActor(
            obs=obs, obs_groups=cfg["obs_groups"], obs_set="actor", output_dim=env.num_actions, **actor_cfg
        ).to(device)
        film_actor.est_detach_rl = not bool(args.est_unfreeze_latent_rl)
        alg.actor = film_actor
        alg._raw_actor = film_actor

        # Base MLP is UNFROZEN so low/mid-speed rolling, strafing, and stops are genuinely learned!
        ppo_params = [p for n, p in alg.actor.named_parameters() if not n.startswith("estimator.")] + list(
            alg.critic.parameters()
        )
        alg.optimizer = torch.optim.Adam(ppo_params, lr=alg.learning_rate)
        alg._up50_est_opt = torch.optim.AdamW(
            alg.actor.estimator.parameters(), lr=float(args.est_lr), weight_decay=1e-4
        )
        alg._up50_iter = 0
        return alg

    PPO.construct_algorithm = staticmethod(construct_unified)

    orig_init = Runner.__init__

    def init_unified(self, env, train_cfg, log_dir=None, device="cpu", **kwargs):
        uenv = getattr(env, "unwrapped", env)
        uenv._up50_n_nom_envs = int(round(uenv.num_envs * float(dr_spec["nom_env_frac"])))
        CDR.apply_dr_level(uenv, float(args.dr_init), dr_spec)
        if args.ref_w > 0.0 and args.ref_path:
            rd = _load_sagittal_ref_gait(args.ref_path)
            if rd is not None:
                q_t = torch.as_tensor(rd["q_ref"], dtype=torch.float32, device=uenv.device)
                dq_t = torch.as_tensor(rd["dq_ref"], dtype=torch.float32, device=uenv.device)
                c_t = torch.as_tensor(rd["contact_ref"], dtype=torch.float32, device=uenv.device)
                uenv._up50_ref_gait = {
                    "q_ref": q_t,
                    "q_ref_norm2": q_t.square().sum(dim=1),
                    "dq_ref": dq_t,
                    "dq_ref_norm2": dq_t.square().sum(dim=1),
                    "contact_ref": c_t,
                }
                print(f"[UP50] attached sagittal ref gait from {args.ref_path} (K={q_t.shape[0]})", flush=True)
        orig_init(self, env, train_cfg, log_dir=log_dir, device=device, **kwargs)

        alg = self.alg
        orig_update = alg.update
        film_params = list(alg.actor.film1.parameters()) + list(alg.actor.film2.parameters())
        actor_non_est_params = [p for n, p in alg.actor.named_parameters() if not n.startswith("estimator.")]
        sym_opt = (
            torch.optim.Adam(actor_non_est_params, lr=float(args.lr) * 0.15) if float(args.sym_loss) > 0.0 else None
        )
        p16_buf = torch.tensor([4, 5, 6, 7, 0, 1, 2, 3, 12, 13, 14, 15, 8, 9, 10, 11], device=device, dtype=torch.long)
        s16_buf = torch.tensor(
            [-1.0, 1.0, 1.0, 1.0, -1.0, 1.0, 1.0, 1.0, -1.0, 1.0, 1.0, 1.0, -1.0, 1.0, 1.0, 1.0],
            device=device,
            dtype=torch.float32,
        )

        def update_with_estimator():
            it = alg._up50_iter
            obs_buf = alg.storage.observations
            est_metrics = {}
            if "est_hist" in obs_buf and "est_targets" in obs_buf:
                h_flat = obs_buf["est_hist"].reshape(-1, EST.HIST_LEN * EST.PROPRIO_DIM)
                tgt = obs_buf["est_targets"].reshape(-1, EST.TARGET_DIM)
                ema_buf = obs_buf["est_ema"].reshape(-1, EST.EMA_DIM) if "est_ema" in obs_buf else None
                N = h_flat.shape[0]
                bs = max(256, N // max(int(args.est_mini_batches), 1))
                acc = {}
                steps = 0
                alg.actor.estimator.train()
                for _ in range(int(args.est_epochs)):
                    perm = torch.randperm(N, device=h_flat.device)
                    for i0 in range(0, N, bs):
                        idx = perm[i0 : i0 + bs]
                        hist_bt = EST.unpack_est_hist(h_flat[idx], EST.HIST_LEN)
                        ema_b = ema_buf[idx] if ema_buf is not None else EST.fallback_ema_from_hist(hist_bt)
                        mu_raw, log_std, _ = alg.actor.estimator(hist_bt, ema_b)
                        loss, m = EST.compute_estimator_loss(mu_raw, log_std, tgt[idx])
                        alg._up50_est_opt.zero_grad(set_to_none=True)
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(alg.actor.estimator.parameters(), 1.0)
                        alg._up50_est_opt.step()
                        for k, v in m.items():
                            acc[k] = acc.get(k, 0.0) + v
                        steps += 1
                if steps > 0:
                    est_metrics = {f"est_{k}": v / steps for k, v in acc.items()}

                # Exact L/R equivariance symmetry loss on actor actions (eliminates straight-line crabbing)
                if sym_opt is not None and it >= int(args.critic_warmup) and "actor" in obs_buf:
                    a_flat = obs_buf["actor"].reshape(-1, 360)
                    ns = min(2048, N)
                    sidx = torch.randperm(N, device=a_flat.device)[:ns]
                    x_orig = a_flat[sidx]
                    h_orig = EST.unpack_est_hist(h_flat[sidx], EST.HIST_LEN)
                    e_orig = ema_buf[sidx] if ema_buf is not None else EST.fallback_ema_from_hist(h_orig)
                    c_orig = (
                        obs_buf["est_cal"].reshape(-1, EST.CAL_DIM)[sidx]
                        if "est_cal" in obs_buf
                        else torch.zeros((ns, EST.CAL_DIM), device=a_flat.device, dtype=a_flat.dtype)
                    )

                    x_mir = _mirror_actor_360(x_orig, p16_buf, s16_buf)
                    h_mir = _mirror_proprio_54(h_orig, p16_buf, s16_buf)
                    e_mir = _mirror_proprio_54(e_orig.reshape(ns, 3, EST.PROPRIO_DIM), p16_buf, s16_buf).reshape(
                        ns, EST.EMA_DIM
                    )
                    cal_s = torch.tensor([1.0, -1.0, -1.0, -1.0], device=a_flat.device, dtype=a_flat.dtype)
                    c_mir = c_orig * cal_s

                    with torch.no_grad():
                        mu1, ls1, z1 = alg.actor.estimator(h_orig, e_orig)
                        ctx1 = EST.format_ctx(mu1, ls1, z1, c_orig)
                        mu2, ls2, z2 = alg.actor.estimator(h_mir, e_mir)
                        ctx2 = EST.format_ctx(mu2, ls2, z2, c_mir)
                    act1 = alg.actor._forward_film_mlp(x_orig, ctx1)
                    act2 = alg.actor._forward_film_mlp(x_mir, ctx2)
                    act2_unmir = act2[:, p16_buf] * s16_buf
                    sym_l = float(args.sym_loss) * torch.nn.functional.mse_loss(act1, act2_unmir)
                    sym_opt.zero_grad(set_to_none=True)
                    sym_l.backward()
                    torch.nn.utils.clip_grad_norm_(actor_non_est_params, 1.0)
                    sym_opt.step()
                    est_metrics["est_sym_loss"] = float(sym_l.item())

            freeze_actor = it < int(args.critic_warmup)
            freeze_film = it < int(args.est_warmup_iters)
            if freeze_actor:
                for p in actor_non_est_params:
                    p.requires_grad_(False)
            elif freeze_film:
                for p in film_params:
                    p.requires_grad_(False)
            try:
                ppo_losses = orig_update()
            finally:
                if freeze_actor:
                    for p in actor_non_est_params:
                        p.requires_grad_(True)
                elif freeze_film:
                    for p in film_params:
                        p.requires_grad_(True)
            alg._up50_iter += 1
            if isinstance(ppo_losses, dict):
                ppo_losses.update(est_metrics)
            return ppo_losses

        alg.update = update_with_estimator

    Runner.__init__ = init_unified

    def warm_start_unified(self, path: str) -> None:
        if not os.path.isfile(path):
            raise SystemExit(f"[ERROR] --warm_start checkpoint not found: {path}")
        ck = torch.load(path, map_location=self.device, weights_only=False)
        missing, unexpected = self.alg.actor.load_state_dict(ck["actor_state_dict"], strict=False)
        bad_missing = [k for k in missing if not k.startswith(("estimator.", "film1.", "film2."))]
        if bad_missing or unexpected:
            raise RuntimeError(f"Warm-start mismatch: missing={bad_missing}, unexpected={unexpected}")
        loaded_critic = False
        if "critic_state_dict" in ck:
            try:
                self.alg.critic.load_state_dict(ck["critic_state_dict"], strict=True)
                loaded_critic = True
            except RuntimeError:
                loaded_critic = False
        dist = getattr(self.alg.actor, "distribution", None)
        if dist is not None and hasattr(dist, "std_param"):
            with torch.no_grad():
                before = (float(dist.std_param.min()), float(dist.std_param.max()))
                if args.clamp_std > 0.0:
                    dist.std_param.data.clamp_(max=float(args.clamp_std))
                if args.floor_std_leg > 0.0:
                    hip_i = [0, 4, 8, 12]
                    leg_i = [1, 2, 3, 5, 6, 7, 9, 10, 11, 13, 14, 15]
                    dist.std_param.data[leg_i].clamp_(min=float(args.floor_std_leg))
                    if args.floor_std_hip > 0.0:
                        dist.std_param.data[hip_i].clamp_(min=float(args.floor_std_hip))
                after = (float(dist.std_param.min()), float(dist.std_param.max()))
                print(f"[UP50] actor std_param: {before} -> {after}", flush=True)
        self.current_learning_iteration = 0
        uenv = getattr(self.env, "unwrapped", self.env)
        if hasattr(uenv, "common_step_counter"):
            uenv.common_step_counter = 0
        tag = "full (MLP+estimator+FiLM)" if len(missing) == 0 else "MLP-only (fresh estimator+FiLM)"
        print(f"[UP50] warm-started UNFROZEN {tag} + critic={loaded_critic} from {path}", flush=True)

    Runner.warm_start = warm_start_unified


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Unified Mirrored-P50 Ground Policy Trainer")
    ap.add_argument("--run_name", type=str, default="unified_p50_s1")
    ap.add_argument("--num_envs", type=int, default=3072)
    ap.add_argument("--max_iter", type=int, default=1200)
    ap.add_argument("--save_interval", type=int, default=100)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--est_lr", type=float, default=1e-3)
    ap.add_argument("--est_epochs", type=int, default=2)
    ap.add_argument("--est_mini_batches", type=int, default=16)
    ap.add_argument("--est_warmup_iters", type=int, default=60)
    ap.add_argument("--critic_warmup", type=int, default=30)
    ap.add_argument("--est_unfreeze_latent_rl", action="store_true")
    ap.add_argument("--clamp_std", type=float, default=0.60)
    ap.add_argument("--floor_std_leg", type=float, default=0.55)
    ap.add_argument("--floor_std_hip", type=float, default=0.35)
    ap.add_argument("--warm_start", type=str, default="")
    ap.add_argument("--log_root", type=str, default=str(UP50_DIR / "runs"))
    ap.add_argument("--smoke", action="store_true")

    # Sim & DR
    ap.add_argument("--dt", type=float, default=0.001)
    ap.add_argument("--impratio", type=float, default=100.0)
    ap.add_argument("--sim_iters", type=int, default=20)
    ap.add_argument("--xmax", type=float, default=11.0)
    ap.add_argument("--stop_prob", type=float, default=0.20)
    ap.add_argument("--delay_max_ms", type=float, default=15.0)
    ap.add_argument("--payload_max_kg", type=float, default=10.0)
    ap.add_argument("--push_vel_xy", type=float, default=1.2)
    ap.add_argument("--dr_init", type=float, default=0.15)
    ap.add_argument("--curr_min_vx", type=float, default=5.8)
    ap.add_argument("--curr_max_fall", type=float, default=0.08)
    ap.add_argument("--curr_step", type=float, default=0.12)
    ap.add_argument("--curr_cooldown", type=int, default=35)
    ap.add_argument("--terrains", type=str, default="")

    # Reward weights
    ap.add_argument("--com_convex_w", type=float, default=9.0)
    ap.add_argument("--com_convex_v0", type=float, default=5.0)
    ap.add_argument("--strafe_w", type=float, default=4.0)
    ap.add_argument("--yaw_w", type=float, default=2.0)
    ap.add_argument("--yaw_two_w", type=float, default=4.5)
    ap.add_argument(
        "--ref_path",
        type=str,
        default=str(WORK_DIR.parent / "release" / "superspeed" / "training" / "ref_gaits_8p5ms.py"),
    )
    ap.add_argument("--ref_w", type=float, default=4.0)
    ap.add_argument("--ref_anneal_start", type=int, default=1000)
    ap.add_argument("--ref_anneal_end", type=int, default=2000)
    ap.add_argument("--clearance_w", type=float, default=8.0)
    ap.add_argument("--fk_sc_term", type=float, default=0.175)
    ap.add_argument("--hip_splay_w", type=float, default=12.0)
    ap.add_argument("--hip_vel_w", type=float, default=0.015)
    ap.add_argument("--hip_act_w", type=float, default=0.005)
    ap.add_argument("--roll_bias_w", type=float, default=0.4)
    ap.add_argument("--cot_w", type=float, default=0.15)
    ap.add_argument("--drift_w", type=float, default=1.5)
    ap.add_argument("--sym_loss", type=float, default=0.5)
    return ap


def main() -> None:
    args = build_arg_parser().parse_args()
    if args.smoke:
        args.max_iter = 10
        args.save_interval = 10
        args.est_warmup_iters = 3
        args.num_envs = min(args.num_envs, 512)

    _set_base_env(args.xmax, args.stop_prob, args.terrains if args.terrains else '{"flat": 1.0}')
    syms = _resolve_teacher_symbols()
    warm_env = syms["warm_env"]
    task_id = syms["task_id"]
    if args.warm_start:
        os.environ[warm_env] = os.path.abspath(args.warm_start)
    else:
        os.environ.pop(warm_env, None)

    from mjlab.scripts.train import TrainConfig, run_train
    from mjlab.tasks.registry import load_env_cfg, load_rl_cfg

    env_cfg = load_env_cfg(task_id)
    agent_cfg = load_rl_cfg(task_id)
    env_cfg.scene.num_envs = args.num_envs
    dr_spec = _configure_env(env_cfg, args, syms["robot_mod"])
    _install_hooks(args, dr_spec, syms["runner_cls"])

    agent_cfg.seed = args.seed
    agent_cfg.max_iterations = args.max_iter
    agent_cfg.save_interval = args.save_interval
    agent_cfg.logger = "tensorboard"
    agent_cfg.experiment_name = "unified_p50"
    agent_cfg.run_name = args.run_name
    agent_cfg.algorithm.learning_rate = args.lr
    agent_cfg.algorithm.gamma = 0.995

    log_dir = Path(args.log_root) / args.run_name
    os.environ["CUDA_VISIBLE_DEVICES"] = os.environ.get("CUDA_VISIBLE_DEVICES") or "0"
    os.environ["MUJOCO_GL"] = "egl"
    run_train(task_id, TrainConfig(env=env_cfg, agent=agent_cfg, gpu_ids=[0]), log_dir)


if __name__ == "__main__":
    main()
