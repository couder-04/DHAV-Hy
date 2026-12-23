#!/usr/bin/env python3
"""Focused Mirrored-P50 Sagittal Sprint Trainer (warm-started from t27_gallop_s5_9plus).

Stays inside the high-flight (50-60% flight) 8.5-9+ m/s gallop basin while adapting to:
  1. 4-quadrant mirrored P50 leg torque-speed curve (wheels stay linear DC).
  2. 0-15 ms leg actuator delay + wide friction (0.35-1.0) + pushes + full-speed stops.
  3. Body-XZ-only sagittal ipsilateral clearance + tighter hip_splay_guard (0.15 rad) + dq_hip penalty
     (cuts the ~295 W hip-scissor cheat without collapsing ballistic flight).
  4. Active non-zero-gated wz steering (launch_heading removed) + light calf_vel_reserve (>11.5 rad/s).

Exports a plain 360-512-256-128-16 ELU TorchScript policy (0.04 ms CPU, strict deploy.yaml).
"""

from __future__ import annotations

import argparse
import importlib
import os
import shutil
import sys
import time
from pathlib import Path

import torch
from torch import nn

UP50_DIR = Path(__file__).resolve().parent
WORK_DIR = UP50_DIR.parent
if str(UP50_DIR) not in sys.path:
    sys.path.insert(0, str(UP50_DIR))

import actuator_p50 as A50  # noqa: E402
import rewards as REW  # noqa: E402
import train_unified as TU  # noqa: E402


def _export_plain_mlp(ckpt_path: str, out_dir: str, deploy_src: str) -> None:
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sd = ck["actor_state_dict"]
    mlp = nn.Sequential(
        nn.Linear(360, 512),
        nn.ELU(),
        nn.Linear(512, 256),
        nn.ELU(),
        nn.Linear(256, 128),
        nn.ELU(),
        nn.Linear(128, 16),
    ).eval()
    mlp.load_state_dict({k[4:]: v for k, v in sd.items() if k.startswith("mlp.")}, strict=True)
    scripted = torch.jit.script(mlp)
    os.makedirs(out_dir, exist_ok=True)
    out_pt = os.path.join(out_dir, "final.pt")
    scripted.save(out_pt)
    if os.path.isfile(deploy_src):
        shutil.copy(deploy_src, os.path.join(out_dir, "deploy.yaml"))

    reloaded = torch.jit.load(out_pt)
    torch.manual_seed(0)
    x = torch.randn(1, 360) * 0.2
    with torch.no_grad():
        diff = float((mlp(x) - reloaded(x)).abs().max().item())
        assert diff < 1e-5, f"TorchScript parity mismatch: {diff}"
        torch.set_num_threads(1)
        for _ in range(50):
            reloaded(x)
        ts = []
        for _ in range(400):
            t0 = time.perf_counter()
            reloaded(x)
            ts.append((time.perf_counter() - t0) * 1000.0)
    ts.sort()
    print(
        f"[ok] {out_pt} (max_diff={diff:.2e}, 1-thread CPU: median={ts[len(ts) // 2]:.3f} ms, p99={ts[int(0.99 * len(ts))]:.3f} ms)"
    )


def _configure_sprint_env(env_cfg, args, robot_mod: str) -> None:
    from mjlab.actuator import DcMotorActuatorCfg
    from mjlab.managers.reward_manager import RewardTermCfg
    from mjlab.managers.termination_manager import TerminationTermCfg

    DC = importlib.import_module(f"{TU.TEACHER_PKG}.mjlab.assets.{robot_mod}.{robot_mod}_constants")
    MirroredP50LegActuatorCfg, _ = A50.build_mjlab_mirrored_p50_actuator_cls()

    env_cfg.sim.mujoco.timestep = float(args.dt)
    env_cfg.decimation = int(round(0.02 / float(args.dt)))
    env_cfg.sim.mujoco.impratio = 100.0
    env_cfg.sim.mujoco.iterations = 20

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

    # Infinite analytic plane + wide friction (0.35-1.0) + pushes
    env_cfg.scene.terrain.terrain_type = "plane"
    env_cfg.scene.terrain.terrain_generator = None
    env_cfg.curriculum = {k: v for k, v in env_cfg.curriculum.items() if k != "terrain_levels"}

    if "foot_friction" in env_cfg.events:
        ff = env_cfg.events["foot_friction"].params
        ff["axes"] = [0, 1, 2]
        ff["ranges"] = {0: (float(args.mu_min), 1.0), 1: (0.008, 0.03), 2: (0.002, 0.018)}

    if "push_robot" in env_cfg.events and args.push_vel_xy > 0.0:
        pr = env_cfg.events["push_robot"]
        pv = float(args.push_vel_xy)
        pr.params["velocity_range"] = {**pr.params["velocity_range"], "x": (-pv, pv), "y": (-pv, pv)}

    # Pure high-speed sprint (stays in 50-60% flight gallop basin) + active wz lane steering + stops
    tw = env_cfg.commands["twist"]
    tw.rel_atcap_envs = 0.75
    tw.rel_standing_envs = 0.05
    tw.ranges.lin_vel_x = (5.0, float(args.xmax))
    tw.ranges.lin_vel_y = (-0.2, 0.2)
    tw.ranges.ang_vel_z = (-0.55, 0.55)

    if "bad_root_state" in env_cfg.terminations:
        env_cfg.terminations["bad_root_state"].params = {
            **env_cfg.terminations["bad_root_state"].params,
            "max_lin_vel": 14.0,
        }
    env_cfg.terminations["fk_sagittal_strike"] = TerminationTermCfg(
        func=REW.fk_sagittal_strike, params={"d_term": float(args.fk_sc_term)}
    )

    r = env_cfg.rewards
    for dead in (
        "wheel_air_dwell",
        "wheel_contact_cycles",
        "joint_torques",
        "soft_landing",
        "ground_reaction_force_moving",
        "leg_barrier",
        "launch_heading",
    ):
        r.pop(dead, None)

    if "track_lin_vel_x_lin" in r:
        r["track_lin_vel_x_lin"].params = {**r["track_lin_vel_x_lin"].params, "scale": float(args.xmax)}
        r["track_lin_vel_x_lin"].weight = 2.5
    if "directional_progress" in r:
        r["directional_progress"].weight = 6.0
        r["directional_progress"].params = {**r["directional_progress"].params, "max_progress_rate": float(args.xmax)}
    if "track_ang_vel_z" in r:
        r["track_ang_vel_z"].weight = 2.5
    for k_b, w_b in (
        ("base_height", -2.0),
        ("flat_orientation", -3.0),
        ("lin_vel_z", -0.4),
        ("joint_pos_penalty", -0.01),
        ("action_rate", -0.005),
        ("smoothness", -0.025),
        ("wheel_action_rate", -0.001),
        ("wheel_action_smoothness", -0.0005),
        ("x_lane", -0.25),
    ):
        if k_b in r:
            r[k_b].weight = float(w_b)

    r["safe_com_vx_convex_bonus"] = RewardTermCfg(func=REW.safe_com_vx_convex_bonus, weight=4.5, params={"v0": 5.5})
    r["yaw_two_scale_tracking"] = RewardTermCfg(
        func=REW.yaw_two_scale_tracking, weight=5.0, params={"std_narrow": 0.20, "std_wide": 0.70}
    )
    r["sagittal_ipsilateral_clearance"] = RewardTermCfg(
        func=REW.sagittal_ipsilateral_clearance, weight=-12.0, params={"d_safe": 0.25, "scale": 0.05}
    )
    r["hip_splay_guard_speed_cond"] = RewardTermCfg(
        func=REW.hip_splay_guard_speed_cond,
        weight=-float(args.hip_splay_w),
        params={"q_max_low": float(args.hip_splay_q), "q_max_high": float(args.hip_splay_q), "strafe_relax": 0.10},
    )
    r["hip_velocity_penalty"] = RewardTermCfg(
        func=REW.hip_velocity_penalty, weight=-float(args.hip_vel_w), params={"low_mult": 1.0}
    )
    r["hip_action_rate_penalty"] = RewardTermCfg(
        func=REW.hip_action_rate_penalty, weight=-float(args.hip_act_w), params={"low_mult": 1.0}
    )
    r["wheel_prespin_target"] = RewardTermCfg(
        func=REW.wheel_prespin_target, weight=10.0, params={"target_rad_s": 40.0, "std": 8.0}
    )
    r["wheel_backemf_penalty"] = RewardTermCfg(
        func=REW.wheel_backemf_penalty, weight=-0.05, params={"limit_rad_s": 44.0}
    )
    r["touchdown_slip_braking"] = RewardTermCfg(
        func=REW.touchdown_slip_braking, weight=-3.5, params={"sensor_name": "wheels_ground_contact"}
    )
    r["stance_retract_vel"] = RewardTermCfg(
        func=REW.stance_retract_vel, weight=3.5, params={"sensor_name": "wheels_ground_contact", "dq_target": 14.0}
    )
    r["calf_vel_reserve"] = RewardTermCfg(func=REW.calf_vel_reserve, weight=-0.15, params={"v_thresh": 11.5})
    r["highstride_air_time"] = RewardTermCfg(
        func=REW.highstride_air_time, weight=0.5, params={"sensor_name": "wheels_ground_contact"}
    )
    r["low_z_floor"] = RewardTermCfg(func=REW.low_z_floor, weight=-150.0, params={"z_min": 0.41})
    r["high_z_ceiling"] = RewardTermCfg(func=REW.high_z_ceiling, weight=-30.0, params={"z_max": 0.485})


def main() -> None:
    ap = argparse.ArgumentParser(description="Mirrored-P50 Sagittal Sprint Trainer")
    ap.add_argument("--run_name", type=str, default="sprint_p50_s1")
    ap.add_argument(
        "--warm_start",
        type=str,
        default=str(WORK_DIR.parent / "release" / "superspeed" / "policies" / "sprint" / "final_weights.pt"),
    )
    ap.add_argument("--num_envs", type=int, default=2048)
    ap.add_argument("--max_iter", type=int, default=600)
    ap.add_argument("--save_interval", type=int, default=200)
    ap.add_argument("--lr", type=float, default=1.5e-4)
    ap.add_argument("--clamp_std", type=float, default=0.45)
    ap.add_argument("--critic_warmup", type=int, default=30)
    ap.add_argument("--dt", type=float, default=0.001)
    ap.add_argument("--xmax", type=float, default=11.0)
    ap.add_argument("--stop_prob", type=float, default=0.35)
    ap.add_argument("--mu_min", type=float, default=0.25)
    ap.add_argument("--delay_max_ms", type=float, default=20.0)
    ap.add_argument("--push_vel_xy", type=float, default=0.8)
    ap.add_argument("--fk_sc_term", type=float, default=0.165)
    ap.add_argument("--hip_splay_q", type=float, default=0.08)
    ap.add_argument("--hip_splay_w", type=float, default=45.0)
    ap.add_argument("--hip_vel_w", type=float, default=0.06)
    ap.add_argument("--hip_act_w", type=float, default=0.02)
    ap.add_argument("--sym_loss", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--export_out", type=str, default="")
    args = ap.parse_args()

    os.environ["RLX_WARM_ACTOR_ONLY"] = "0"
    os.environ["RLX_CRITIC_WARMUP"] = str(args.critic_warmup)
    os.environ["RLX_L_PROB"] = "0.25"
    os.environ["RLX_L_VFRAC"] = "0.75"
    os.environ["RLX_L_HOLD"] = "12.0"
    os.environ["RLX_L_STOP_HOLD"] = "4.0"
    os.environ["RLX_BRAKE_PITCH"] = "1.5"
    os.environ["RLX_ZERO_FRAC"] = "1.0"
    TU._set_base_env(args.xmax, args.stop_prob, '{"flat": 1.0}')

    syms = TU._resolve_teacher_symbols()
    os.environ[syms["warm_env"]] = os.path.abspath(args.warm_start)

    from mjlab.scripts.train import TrainConfig, run_train
    from mjlab.tasks.registry import load_env_cfg, load_rl_cfg

    env_cfg = load_env_cfg(syms["task_id"])
    agent_cfg = load_rl_cfg(syms["task_id"])
    env_cfg.scene.num_envs = args.num_envs
    _configure_sprint_env(env_cfg, args, syms["robot_mod"])

    Runner = syms["runner_cls"]
    orig_ws = Runner.warm_start
    orig_init = Runner.__init__

    def init_with_sym(self, env, train_cfg, log_dir=None, device="cpu", **kwargs):
        orig_init(self, env, train_cfg, log_dir=log_dir, device=device, **kwargs)
        if float(args.sym_loss) > 0.0:
            alg = self.alg
            orig_upd = alg.update
            actor_params = list(alg.actor.mlp.parameters())
            sym_opt = torch.optim.Adam(actor_params, lr=float(args.lr) * 0.15)
            p16 = torch.tensor([4, 5, 6, 7, 0, 1, 2, 3, 12, 13, 14, 15, 8, 9, 10, 11], device=device, dtype=torch.long)
            s16 = torch.tensor(
                [-1.0, 1.0, 1.0, 1.0, -1.0, 1.0, 1.0, 1.0, -1.0, 1.0, 1.0, 1.0, -1.0, 1.0, 1.0, 1.0], device=device
            )
            st = {"it": 0}

            def upd_with_sym():
                sym_val = 0.0
                if st["it"] >= int(args.critic_warmup) and "actor" in alg.storage.observations:
                    a_flat = alg.storage.observations["actor"].reshape(-1, 360)
                    ns = min(2048, a_flat.shape[0])
                    sidx = torch.randperm(a_flat.shape[0], device=a_flat.device)[:ns]
                    x_o = a_flat[sidx]
                    x_m = TU._mirror_actor_360(x_o, p16, s16)
                    a1 = alg.actor.mlp(x_o)
                    a2 = alg.actor.mlp(x_m)[:, p16] * s16
                    sl = float(args.sym_loss) * torch.nn.functional.mse_loss(a1, a2)
                    sym_opt.zero_grad(set_to_none=True)
                    sl.backward()
                    torch.nn.utils.clip_grad_norm_(actor_params, 1.0)
                    sym_opt.step()
                    sym_val = float(sl.item())
                out = orig_upd()
                st["it"] += 1
                if isinstance(out, dict):
                    out["sym_loss"] = sym_val
                return out

            alg.update = upd_with_sym

    Runner.__init__ = init_with_sym

    def ws_clamped(self, path: str) -> None:
        orig_ws(self, path)
        dist = getattr(self.alg.actor, "distribution", None)
        if dist is not None and hasattr(dist, "std_param") and args.clamp_std > 0.0:
            with torch.no_grad():
                dist.std_param.data.clamp_(max=float(args.clamp_std))

    Runner.warm_start = ws_clamped

    agent_cfg.seed = args.seed
    agent_cfg.max_iterations = args.max_iter
    agent_cfg.save_interval = args.save_interval
    agent_cfg.logger = "tensorboard"
    agent_cfg.experiment_name = "sprint_p50"
    agent_cfg.run_name = args.run_name
    agent_cfg.algorithm.learning_rate = args.lr
    agent_cfg.algorithm.gamma = 0.995

    log_dir = UP50_DIR / "runs" / args.run_name
    os.environ["CUDA_VISIBLE_DEVICES"] = os.environ.get("CUDA_VISIBLE_DEVICES") or "0"
    os.environ["MUJOCO_GL"] = "egl"
    run_train(syms["task_id"], TrainConfig(env=env_cfg, agent=agent_cfg, gpu_ids=[0]), log_dir)

    if args.export_out:
        final_ckpt = log_dir / f"model_{args.max_iter - 1}.pt"
        deploy_src = str(WORK_DIR.parent / "release" / "superspeed" / "policies" / "sprint" / "deploy.yaml")
        _export_plain_mlp(str(final_ckpt), args.export_out, deploy_src)


if __name__ == "__main__":
    main()
