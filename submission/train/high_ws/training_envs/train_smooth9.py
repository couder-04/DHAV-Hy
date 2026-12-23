#!/usr/bin/env python3
"""Smooth full-range sprint trainer (mirrored P50 leg curve, linear DC wheels).

Builds on train_sprint_p50 (same physics, actuator, symmetry loss, export) and changes the task:
  * commands span the whole range 0..xmax (not only 5..xmax), so mid speeds are trained,
  * lateral (vy) and turn (wz) commands, stronger pushes,
  * anti-sway terms: base roll rate, lateral body velocity error, lateral acceleration,
  * optional command slew during training so launches are smooth.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import torch

UP50_DIR = Path(__file__).resolve().parent
if str(UP50_DIR) not in sys.path:
    sys.path.insert(0, str(UP50_DIR))

import train_sprint_p50 as SP  # noqa: E402
import rewards as REW  # noqa: E402
import train_unified as TU  # noqa: E402
import cpg9  # noqa: E402


# --------------------------------------------------------------------------- anti-sway terms
def roll_rate_sq(env) -> torch.Tensor:
    """Body roll rate squared (the sideways shake)."""
    w = env.scene["robot"].data.root_link_ang_vel_b
    return torch.square(w[:, 0])


def lateral_vel_err_sq(env) -> torch.Tensor:
    """Body lateral velocity error squared against the vy command."""
    vy = env.scene["robot"].data.root_link_lin_vel_b[:, 1]
    cmd_vy = env.command_manager.get_command("twist")[:, 1]
    return torch.square(vy - cmd_vy)


def lateral_acc_sq(env) -> torch.Tensor:
    """Change of body lateral velocity between policy steps, squared (sway jerk proxy)."""
    vy = env.scene["robot"].data.root_link_lin_vel_b[:, 1]
    prev = getattr(env, "_sm9_prev_vy", None)
    if prev is None or prev.shape != vy.shape:
        prev = vy.clone()
    out = torch.square(vy - prev)
    # reset envs that just started: no penalty on their first step
    if hasattr(env, "episode_length_buf"):
        out = torch.where(env.episode_length_buf <= 1, torch.zeros_like(out), out)
    env._sm9_prev_vy = vy.detach().clone()
    return out


def lr_pair_sync(env, v_lo: float = 5.5, v_hi: float = 7.0) -> torch.Tensor:
    """Left/right desync of contacts and thigh angles (a bound has none; a gallop rocks the body sideways).
    Gated on straight high-speed commands."""
    ids = REW._get_ids(env)
    c = (env.scene["wheels_ground_contact"].data.found > 0).float()  # FL FR RL RR
    th = env.scene["robot"].data.joint_pos[:, ids["thigh_jids"]]
    d = torch.square(c[:, 0] - c[:, 1]) + torch.square(c[:, 2] - c[:, 3])
    d = d + 0.5 * (torch.square(th[:, 0] - th[:, 1]) + torch.square(th[:, 2] - th[:, 3]))
    cmd = env.command_manager.get_command("twist")
    g = torch.clamp((cmd[:, 0] - v_lo) / (v_hi - v_lo), 0.0, 1.0)
    g = g * (cmd[:, 1].abs() < 0.10).float() * (cmd[:, 2].abs() < 0.15).float()
    return g * d


def mid_speed_track(env, lo: float = 2.5, hi: float = 7.5, std: float = 0.6) -> torch.Tensor:
    """Narrow forward-speed tracker for mid commands (kills the 3 m/s rolling crawl basin)."""
    vx = env.scene["robot"].data.root_link_lin_vel_b[:, 0]
    cmd = env.command_manager.get_command("twist")[:, 0]
    g = ((cmd >= lo) & (cmd <= hi)).float()
    return g * torch.exp(-torch.square((vx - cmd) / std))


def roll_rate_wall(env, dead: float = 0.45) -> torch.Tensor:
    """Dead-band wall on roll rate: zero below `dead` rad/s, quadratic above."""
    w = env.scene["robot"].data.root_link_ang_vel_b[:, 0]
    return torch.square(torch.clamp(w.abs() - dead, min=0.0))


def calf_reserve_stance(env, v_thresh: float = 11.2) -> torch.Tensor:
    """calf_vel_reserve counted only for legs in contact (swing retraction is free)."""
    ids = REW._get_ids(env)
    dq = env.scene["robot"].data.joint_vel[:, ids["calf_jids"]]
    c = (env.scene["wheels_ground_contact"].data.found > 0).float()
    return (torch.square(torch.clamp(dq.abs() - v_thresh, min=0.0)) * c).mean(dim=1)


def wheel_prespin_swing(env, target_rad_s: float = 40.0, std: float = 8.0) -> torch.Tensor:
    """wheel_prespin_target counted only for wheels in the air (stance wheel speed is free)."""
    ids = REW._get_ids(env)
    w = env.scene["robot"].data.joint_vel[:, ids["wheel_jids"]]
    air = 1.0 - (env.scene["wheels_ground_contact"].data.found > 0).float()
    gate = REW._highspeed_gate(env, 3.5, 5.0)
    ramp = torch.clamp(w / target_rad_s, 0.0, 1.0)
    peak = torch.exp(-torch.square((w - target_rad_s) / std))
    return gate * ((0.5 * ramp + 0.5 * peak) * air).mean(dim=1)


def roll_angle_sq(env) -> torch.Tensor:
    g = env.scene["robot"].data.projected_gravity_b
    return torch.square(g[:, 1])


def main() -> None:
    ap = argparse.ArgumentParser(description="Smooth full-range sprint trainer (P50)")
    ap.add_argument("--run_name", type=str, default="smooth9_r1")
    ap.add_argument("--warm_start", type=str, default="")
    ap.add_argument("--num_envs", type=int, default=2048)
    ap.add_argument("--max_iter", type=int, default=800)
    ap.add_argument("--save_interval", type=int, default=100)
    ap.add_argument("--lr", type=float, default=1.0e-4)
    ap.add_argument("--clamp_std", type=float, default=0.40)
    ap.add_argument("--critic_warmup", type=int, default=40)
    ap.add_argument("--dt", type=float, default=0.001)
    ap.add_argument("--xmin", type=float, default=0.0)
    ap.add_argument("--xmax", type=float, default=10.5)
    ap.add_argument("--atcap", type=float, default=0.40)
    ap.add_argument("--standing", type=float, default=0.06)
    ap.add_argument("--vy", type=float, default=0.4)
    ap.add_argument("--wz", type=float, default=0.6)
    ap.add_argument("--stop_prob", type=float, default=0.30)
    ap.add_argument("--mu_min", type=float, default=0.30)
    ap.add_argument("--delay_max_ms", type=float, default=20.0)
    ap.add_argument("--push_vel_xy", type=float, default=1.0)
    ap.add_argument("--fk_sc_term", type=float, default=0.165)
    ap.add_argument("--hip_splay_q", type=float, default=0.08)
    ap.add_argument("--hip_splay_w", type=float, default=45.0)
    ap.add_argument("--hip_vel_w", type=float, default=0.12)
    ap.add_argument("--hip_act_w", type=float, default=0.04)
    ap.add_argument("--sym_loss", type=float, default=0.05)
    ap.add_argument("--roll_rate_w", type=float, default=1.0)
    ap.add_argument("--lat_vel_w", type=float, default=2.0)
    ap.add_argument("--lat_acc_w", type=float, default=20.0)
    ap.add_argument("--roll_w", type=float, default=10.0)
    ap.add_argument("--strafe_w", type=float, default=2.0)
    ap.add_argument("--track_x_w", type=float, default=4.0)
    ap.add_argument("--bonus_w", type=float, default=4.5)
    ap.add_argument("--bonus_v0", type=float, default=6.0)
    ap.add_argument("--lr_sync_w", type=float, default=0.0)
    ap.add_argument("--mid_track_w", type=float, default=0.0)
    ap.add_argument("--calf_res_v", type=float, default=11.5)
    ap.add_argument("--calf_res_w", type=float, default=0.15)
    ap.add_argument("--hip_low_mult", type=float, default=1.0)
    ap.add_argument("--splay_q_high", type=float, default=-1.0)
    ap.add_argument("--splay_relax", type=float, default=0.10)
    ap.add_argument("--rw", action="append", default=[], help="reward weight override NAME=W (repeatable)")
    ap.add_argument("--rp", action="append", default=[], help="reward param override NAME.PARAM=V (repeatable)")
    ap.add_argument("--roll_wall_w", type=float, default=0.0)
    ap.add_argument("--prespin_swing_only", action="store_true")
    ap.add_argument("--retract_target", type=float, default=14.0)
    ap.add_argument("--mid_lo", type=float, default=2.5)
    ap.add_argument("--mid_hi", type=float, default=7.5)
    ap.add_argument("--calf_stance_only", action="store_true")
    ap.add_argument("--strafe_lane", type=float, default=0.0)
    ap.add_argument("--turn_lane", type=float, default=0.0)
    ap.add_argument("--cpg", action="store_true")
    ap.add_argument("--cpg_ramp", type=int, default=100)
    ap.add_argument("--gait_w", type=float, default=1.5)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    # SP.main() parses its own argv, so rebuild the env config here with the same helpers.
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
    if str(args.warm_start).strip():
        os.environ[syms["warm_env"]] = os.path.abspath(args.warm_start)
    else:
        os.environ.pop(syms["warm_env"], None)

    from mjlab.managers.reward_manager import RewardTermCfg
    from mjlab.scripts.train import TrainConfig, run_train
    from mjlab.tasks.registry import load_env_cfg, load_rl_cfg

    env_cfg = load_env_cfg(syms["task_id"])
    agent_cfg = load_rl_cfg(syms["task_id"])
    env_cfg.scene.num_envs = args.num_envs
    SP._configure_sprint_env(env_cfg, args, syms["robot_mod"])

    # ---- task changes on top of the sprint config
    tw = env_cfg.commands["twist"]
    tw.rel_atcap_envs = float(args.atcap)
    tw.rel_standing_envs = float(args.standing)
    tw.ranges.lin_vel_x = (float(args.xmin), float(args.xmax))
    tw.ranges.lin_vel_y = (-float(args.vy), float(args.vy))
    tw.ranges.ang_vel_z = (-float(args.wz), float(args.wz))
    if args.strafe_lane > 0:
        tw.rel_strafe_envs = float(args.strafe_lane)
        tw.strafe_vy_range = (0.15, 0.5)
        tw.strafe_vx_range = (-0.2, 2.0)
    if args.turn_lane > 0:
        tw.rel_turn_envs = float(args.turn_lane)
        tw.turn_wz_range = (0.15, 0.6)
        tw.turn_vx_range = (0.0, 4.0)
        tw.turn_pure_frac = 0.35

    r = env_cfg.rewards
    if "track_lin_vel_x_lin" in r:
        r["track_lin_vel_x_lin"].weight = float(args.track_x_w)
    r["safe_com_vx_convex_bonus"].weight = float(args.bonus_w)
    r["safe_com_vx_convex_bonus"].params = {"v0": float(args.bonus_v0)}
    r["strafe_two_scale_tracking"] = RewardTermCfg(
        func=REW.strafe_two_scale_tracking, weight=float(args.strafe_w), params={"std_narrow": 0.20, "std_wide": 0.60}
    )
    r["sm9_roll_rate"] = RewardTermCfg(func=roll_rate_sq, weight=-float(args.roll_rate_w))
    r["sm9_lat_vel"] = RewardTermCfg(func=lateral_vel_err_sq, weight=-float(args.lat_vel_w))
    r["sm9_lat_acc"] = RewardTermCfg(func=lateral_acc_sq, weight=-float(args.lat_acc_w))
    r["sm9_roll"] = RewardTermCfg(func=roll_angle_sq, weight=-float(args.roll_w))
    if args.lr_sync_w > 0:
        r["sm9_lr_sync"] = RewardTermCfg(func=lr_pair_sync, weight=-float(args.lr_sync_w))
    if args.mid_track_w > 0:
        r["sm9_mid_track"] = RewardTermCfg(
            func=mid_speed_track,
            weight=float(args.mid_track_w),
            params={"lo": float(args.mid_lo), "hi": float(args.mid_hi)},
        )
    r["calf_vel_reserve"].weight = -float(args.calf_res_w)
    r["calf_vel_reserve"].params = {"v_thresh": float(args.calf_res_v)}
    if args.prespin_swing_only:
        r["wheel_prespin_target"].func = wheel_prespin_swing
    r["stance_retract_vel"].params = {**r["stance_retract_vel"].params, "dq_target": float(args.retract_target)}
    if args.calf_stance_only:
        r["calf_vel_reserve"].func = calf_reserve_stance
    if args.roll_wall_w > 0:
        r["sm9_roll_wall"] = RewardTermCfg(func=roll_rate_wall, weight=-float(args.roll_wall_w))
    r["hip_velocity_penalty"].params = {"low_mult": float(args.hip_low_mult)}
    qh = float(args.splay_q_high) if args.splay_q_high > 0 else float(args.hip_splay_q)
    r["hip_splay_guard_speed_cond"].params = {
        "q_max_low": float(args.hip_splay_q),
        "q_max_high": qh,
        "strafe_relax": float(args.splay_relax),
    }

    for kv in args.rw:
        k, v = kv.split("=")
        assert k in r, f"unknown reward {k}"
        print(f"[sm9] reward {k}: {r[k].weight} -> {float(v)}", flush=True)
        r[k].weight = float(v)

    for kv in args.rp:
        k, v = kv.split("=")
        name, prm = k.split(".")
        assert name in r, f"unknown reward {name}"
        r[name].params = {**(r[name].params or {}), prm: float(v)}
        print(f"[sm9] reward {name}.{prm} -> {float(v)}", flush=True)

    if args.cpg:
        n_wrapped = 0
        for gname, group in env_cfg.observations.items():
            terms = getattr(group, "terms", None) or {}
            jp = terms.get("joint_pos") if isinstance(terms, dict) else getattr(group, "joint_pos", None)
            if jp is not None and getattr(jp.func, "__name__", "") == "joint_pos_rel_without_wheel":
                jp.func = cpg9.make_joint_pos_obs(jp.func)
                n_wrapped += 1
        print(f"[cpg9] wrapped joint_pos in {n_wrapped} obs groups", flush=True)
        assert n_wrapped >= 1
        r["cpg_gait"] = RewardTermCfg(func=cpg9.gait_prior, weight=float(args.gait_w))

    log_dir = UP50_DIR / "runs" / args.run_name
    log_dir_holder = [log_dir]
    Runner = syms["runner_cls"]
    orig_ws = Runner.warm_start
    orig_init = Runner.__init__

    def init_with_sym(self, env, train_cfg, log_dir=None, device="cpu", **kwargs):
        orig_init(self, env, train_cfg, log_dir=log_dir, device=device, **kwargs)
        if float(args.sym_loss) <= 0.0:
            return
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
            if hasattr(alg.actor.mlp, "gain"):
                alg.actor.mlp.gain.fill_(min(1.0, (st["it"] + 1) / max(1, int(args.cpg_ramp))))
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
        ff_saved = None
        ck = torch.load(path, map_location="cpu", weights_only=False)
        if any(k.startswith("mlp.mlp.") for k in ck["actor_state_dict"]):
            # resume from a CPG checkpoint: strip the wrapper for the strict loader, restore ff after
            ff_saved = ck["actor_state_dict"]["mlp.ff"].clone()
            ck["actor_state_dict"] = {
                k.replace("mlp.mlp.", "mlp."): v
                for k, v in ck["actor_state_dict"].items()
                if k not in ("mlp.ff", "mlp.gain")
            }
            path = str(log_dir_holder[0] / "_warm_stripped.pt")
            os.makedirs(os.path.dirname(path), exist_ok=True)
            torch.save(ck, path)
        orig_ws(self, path)
        if args.cpg and not hasattr(self.alg.actor.mlp, "ff"):
            core = cpg9.CPGResidual(self.alg.actor.mlp).to(self.device)
            if ff_saved is not None:
                core.ff.data.copy_(ff_saved.to(self.device))
            core.gain.fill_(0.0 if ff_saved is None else 1.0)
            self.alg.actor.mlp = core
            print(f"[cpg9] actor wrapped (ff restored: {ff_saved is not None})", flush=True)
        dist = getattr(self.alg.actor, "distribution", None)
        if dist is not None and hasattr(dist, "std_param") and args.clamp_std > 0.0:
            with torch.no_grad():
                dist.std_param.data.clamp_(max=float(args.clamp_std))

    Runner.warm_start = ws_clamped

    agent_cfg.seed = args.seed
    agent_cfg.max_iterations = args.max_iter
    agent_cfg.save_interval = args.save_interval
    agent_cfg.logger = "tensorboard"
    agent_cfg.experiment_name = "smooth9"
    agent_cfg.run_name = args.run_name
    agent_cfg.algorithm.learning_rate = args.lr
    agent_cfg.algorithm.gamma = 0.995

    os.environ["CUDA_VISIBLE_DEVICES"] = os.environ.get("CUDA_VISIBLE_DEVICES") or "0"
    os.environ["MUJOCO_GL"] = "egl"
    run_train(syms["task_id"], TrainConfig(env=env_cfg, agent=agent_cfg, gpu_ids=[0]), log_dir)


if __name__ == "__main__":
    main()
