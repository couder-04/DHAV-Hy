"""Targeted Safety-Only Unfolded CPU-Parallel MuJoCo PPO (v3.0).

Designed specifically to eliminate the last 1-2 B2 250N hip/brake push falls and any
self-contact under 32-36 rad/s wheels WITHOUT degrading flat sprint speed or B6 yaw:
  - 75% B2 250N pushes + MC_medium compound worlds, 15% flat sprints (KL-frozen), 10% yaw/ramps
  - Strong KL anchor (kl_coef=0.85) + mirror symmetry (sym_coef=0.06) + conservative lr=2e-5, std=0.08
  - 5-iter Critic warmup + exact cylindrical-wheel official_bench physics + instant -50 SC/fall term!
"""
from __future__ import annotations

import argparse
import copy
import math
import sys
import time
from multiprocessing import get_context
from pathlib import Path
from typing import Any

import mujoco
import numpy as np
import torch
import torch.nn as nn

PACK_DIR = Path(__file__).resolve().parent
MK9 = PACK_DIR.parent
INTER = MK9.parent
for p in (INTER / "official_bench", PACK_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from mirror import MirrorTransform  # noqa: E402
from official_contract import (  # noqa: E402
    HardwareActuator,
    SelfContactProbe,
    build_randomized_model,
    drv,
    infer_obs_noise,
    load_deploy_yaml,
    official_eval,
)
from train_mlp import Student, export_student  # noqa: E402
from wheel_physics import apply_wheel_damping, sample_wheel_33_35  # noqa: E402

LEGS = ("FL", "FR", "RL", "RR")
WHEEL_COLS = np.asarray(drv.WHEEL_COLUMN_IDX, dtype=int)
HIP_COLS = np.asarray([0, 4, 8, 12], dtype=int)


def _sample_scenario(rng: np.random.Generator) -> dict[str, Any]:
    kind = str(rng.choice(["hip_push_250n", "compound_mc", "flat_sprint", "yaw_ramp"], p=[0.45, 0.30, 0.15, 0.10]))
    seed = int(rng.integers(1_000_000_000))
    w_phys = sample_wheel_33_35(rng, lo=32.0, hi=36.0)
    if rng.random() < 0.15:
        w_phys = dict(wheel_v_nl=45.0, wheel_vnl_scale=1.0, wheel_b_w=0.03388889)
    base_w = {"seed": seed, "wheel_vnl": float(w_phys["wheel_vnl_scale"]), "wheel_b_w": float(w_phys["wheel_b_w"]), "brake_k": float(rng.uniform(0.65, 1.0))}

    if kind == "hip_push_250n":
        v = float(rng.uniform(3.5, 5.8))
        if rng.random() < 0.40:
            sched = [[0.0, 0.0, 0.0, 0.0], [1.2, v, 0.0, 0.0], [5.8, 0.0, 0.0, 0.0]]
            tp = float(rng.uniform(5.85, 7.0))
            dur = 10.5
        else:
            sched = [[0.0, 0.0, 0.0, 0.0], [1.2, v, 0.0, 0.0]]
            tp = float(rng.uniform(4.2, 6.5))
            dur = 10.0
        site = str(rng.choice(["RL", "RR", "com", "FL", "FR"], p=[0.35, 0.35, 0.14, 0.08, 0.08]))
        fy = float(rng.uniform(210.0, 275.0)) * float(rng.choice([-1.0, 1.0]))
        w = {**base_w, "mu": float(rng.uniform(0.45, 0.90)), "cmd_delay_ms": float(rng.choice([0, 10, 15, 20, 25])), "jitter_ms": float(rng.uniform(0.0, 5.0)), "obs_noise_mult": 1.0}
        if rng.random() < 0.30:
            w["payload_kg"] = float(rng.uniform(2.0, 7.0))
        return {"kind": kind, "terrain": "flat", "duration_s": dur, "cmd_sched": sched, "pushes": [{"t": tp, "fx": 0.0, "fy": fy, "fz": 0.0, "site": site, "dur": 0.1}], "world": w}

    if kind == "compound_mc":
        v = float(rng.uniform(2.5, 5.2))
        sched = [[0.0, 0.0, 0.0, 0.0], [1.2, v, 0.0, 0.0], [7.8, 0.0, 0.0, 0.0]]
        w = {**base_w, "mu": float(rng.uniform(0.40, 0.90)), "slope_deg": float(rng.uniform(-12.0, 12.0)), "side_deg": float(rng.uniform(-7.0, 7.0)) if rng.random() < 0.7 else 0.0, "c_r": float(rng.uniform(0.02, 0.11)), "cmd_delay_ms": float(rng.choice([0, 10, 15, 20, 25, 30])), "obs_noise_mult": 1.0, "leg_kt": float(rng.uniform(0.78, 1.02))}
        if rng.random() < 0.70:
            w["payload_kg"] = float(rng.uniform(2.0, 9.5))
        if rng.random() < 0.65:
            w["bumps_m"] = float(rng.uniform(0.015, 0.040))
        pushes = []
        if rng.random() < 0.60:
            pushes.append({"t": float(rng.uniform(3.5, 6.8)), "fx": 0.0, "fy": float(rng.uniform(160.0, 250.0)) * float(rng.choice([-1.0, 1.0])), "fz": 0.0, "site": str(rng.choice(["RL", "RR", "com"])), "dur": 0.1})
        return {"kind": kind, "terrain": "flat", "duration_s": 11.0, "cmd_sched": sched, "pushes": pushes, "world": w}

    if kind == "flat_sprint":
        is_clean = rng.random() < 0.50
        v = float(rng.choice([5.5, 6.5, 7.5, 8.0]))
        w = {**base_w, "mu": 0.80 if is_clean else float(rng.uniform(0.5, 1.0)), "cmd_delay_ms": 0.0 if is_clean else float(rng.choice([10, 20, 25])), "obs_noise_mult": 0.0 if is_clean else 1.0}
        return {"kind": kind, "terrain": "flat", "duration_s": 10.0, "cmd_sched": [[0.0, 0.0, 0.0, 0.0], [1.0, v, 0.0, 0.0]], "pushes": [], "world": w}

    wz = float(rng.choice([-1.0, 1.0]) * rng.uniform(0.7, 1.4))
    w = {**base_w, "mu": float(rng.choice([0.4, 0.8, 1.2])), "cmd_delay_ms": float(rng.choice([0, 15, 20])), "obs_noise_mult": float(rng.choice([0.0, 1.0]))}
    return {"kind": kind, "terrain": "flat", "duration_s": 10.0, "cmd_sched": [[0.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, wz], [5.5, 0.0, 0.0, -wz]], "pushes": [], "world": w}


def _cmd_at(sched, t_s: float) -> np.ndarray:
    c = np.zeros(3, dtype=np.float32)
    for row in sched:
        if t_s >= float(row[0]):
            c = np.asarray(row[1:4], dtype=np.float32)
        else:
            break
    return c


def _rollout(args: tuple[Any, ...]) -> dict[str, Any]:
    seed, deploy_path, actor_sd, log_std_np, hidden = args
    torch.set_num_threads(1)
    rng = np.random.default_rng(seed)
    sc = _sample_scenario(rng)

    actor = Student(actor_sd["mean"], actor_sd["std"], tuple(hidden)).eval()
    actor.load_state_dict(actor_sd, strict=True)
    action_std = np.exp(log_std_np).astype(np.float32)

    deploy_cfg = load_deploy_yaml(deploy_path)
    noise_cfg = infer_obs_noise(deploy_cfg)
    world = sc["world"]
    model = build_randomized_model(sc["terrain"], world)
    idx = official_eval.index_model(model)
    qpos_arr = np.asarray(idx.qpos_idx, dtype=int)
    dof_arr = np.asarray(idx.dof_idx, dtype=int)
    apply_wheel_damping(model, dof_arr, WHEEL_COLS, float(world.get("wheel_b_w", 0.03388889)))
    data = mujoco.MjData(model)

    act_cfg = deploy_cfg.get("actuator") or {}

    class _BaseDcAct:
        def __init__(self) -> None:
            self.effort = np.asarray(deploy_cfg["effort_limit"], dtype=np.float64)
            self.sat = np.asarray(act_cfg.get("saturation_effort", deploy_cfg["effort_limit"]), dtype=np.float64)
            self.v_nl = np.asarray(act_cfg.get("velocity_limit", [19.0315, 19.0315, 9.51575, 45.0] * 4), dtype=np.float64)

        def clip(self, tau_d: np.ndarray, dq: np.ndarray) -> tuple[np.ndarray, None]:
            hi = np.minimum(self.sat * (1.0 - dq / self.v_nl), self.effort)
            lo = -np.minimum(self.sat * (1.0 + dq / self.v_nl), self.effort)
            return np.clip(tau_d, lo, hi), None

    actuator = HardwareActuator(_BaseDcAct(), world)
    self_probe = SelfContactProbe(model)
    calf_ids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"{leg}_calf_link") for leg in LEGS]

    sim_dt = float(model.opt.timestep)
    decimation = max(1, int(round(float(deploy_cfg.get("policy_dt", 0.02)) / sim_dt)))
    max_steps = int(round(float(sc["duration_s"]) / sim_dt))
    default_q = np.asarray(deploy_cfg["default_joint_pos"], dtype=np.float64)
    kp = np.asarray(deploy_cfg["stiffness"], dtype=np.float64)
    kd = np.asarray(deploy_cfg["damping"], dtype=np.float64)
    pos_mask = np.ones(16, dtype=bool)
    pos_mask[WHEEL_COLS] = False
    act_scale = np.asarray([0.125, 0.25, 0.25, 5.0] * 4, dtype=np.float64)

    mujoco.mj_resetData(model, data)
    qadr = idx.floating_base_qadr
    data.qpos[qadr + 2] = float(deploy_cfg.get("init_pos_z", 0.45))
    data.qpos[qadr + 3 : qadr + 7] = [1.0, 0.0, 0.0, 0.0]
    data.qpos[qpos_arr] = default_q
    mujoco.mj_forward(model, data)

    cmd_delay_s = float(world.get("cmd_delay_ms", 0.0)) / 1000.0
    jitter_s = float(world.get("jitter_ms", 0.0)) / 1000.0
    noise_mult = float(world.get("obs_noise_mult", 1.0))
    g_unit = model.opt.gravity / max(float(np.linalg.norm(model.opt.gravity)), 1e-9)

    obs_history = np.zeros(600, dtype=np.float32)
    history_primed = False
    last_action = np.zeros(16, dtype=np.float32)
    active_targets = np.where(pos_mask, default_q, 0.0)
    pending: list[tuple[float, np.ndarray]] = []
    obs_buf, act_buf, logp_buf, rew_buf, done_buf = [], [], [], [], []
    fell = sc_hit = False

    for step in range(max_steps):
        t_s = step * sim_dt
        if step % decimation == 0:
            cmd = _cmd_at(sc["cmd_sched"], t_s)
            jpos = data.qpos[qpos_arr].astype(np.float32)
            jvel = data.qvel[dof_arr].astype(np.float32)
            rot = drv._rot_from_quat(data.xquat[idx.base_id])
            proj_grav = (rot.T @ g_unit).astype(np.float32)
            ang_vel = (rot.T @ data.cvel[idx.base_id][:3]).astype(np.float32)
            lin_vel = drv.root_link_lin_vel_b(data, idx.base_id, rot)

            ang_obs, grav_obs, dq_obs = ang_vel.copy(), proj_grav.copy(), jvel.copy()
            qrel_obs = jpos - default_q.astype(np.float32)
            qrel_obs[WHEEL_COLS] = 0.0
            if noise_mult > 0.0:
                ang_obs += rng.uniform(-noise_cfg["base_ang_vel"] * noise_mult, noise_cfg["base_ang_vel"] * noise_mult, 3).astype(np.float32)
                grav_obs += rng.uniform(-noise_cfg["projected_gravity"] * noise_mult, noise_cfg["projected_gravity"] * noise_mult, 3).astype(np.float32)
                ln = rng.uniform(-noise_cfg["joint_pos_rel"] * noise_mult, noise_cfg["joint_pos_rel"] * noise_mult, 16).astype(np.float32)
                ln[WHEEL_COLS] = 0.0
                qrel_obs += ln
                dq_obs += rng.uniform(-noise_cfg["joint_vel_rel"] * noise_mult, noise_cfg["joint_vel_rel"] * noise_mult, 16).astype(np.float32)

            cur = np.concatenate([cmd, ang_obs * 0.25, grav_obs, qrel_obs, dq_obs * 0.05, last_action, np.zeros(3, dtype=np.float32)]).astype(np.float32)
            obs_history = np.tile(cur, 10) if not history_primed else np.concatenate([cur, obs_history[:540]])
            history_primed = True
            net_in = drv._policy_input(obs_history, drv.LAYOUT_TERM_MAJOR, 60, True)

            with torch.no_grad():
                mean_a = actor(torch.from_numpy(net_in).unsqueeze(0)).squeeze(0).numpy().astype(np.float32)
            act = np.clip(mean_a + action_std * rng.standard_normal(16).astype(np.float32), -100.0, 100.0)
            logp = float(-0.5 * np.sum(((act - mean_a) / (action_std + 1e-8)) ** 2 + 2.0 * log_std_np + math.log(2.0 * math.pi)))
            mapped = np.where(pos_mask, default_q + act * act_scale, np.clip(act * act_scale, -60.0, 60.0))
            if cmd_delay_s <= 0.0 and jitter_s <= 0.0:
                active_targets = mapped
            else:
                pending.append((t_s + cmd_delay_s + (float(rng.uniform(0.0, jitter_s)) if jitter_s > 0 else 0.0), mapped))
                pending.sort(key=lambda x: x[0])
            last_action = act.copy()

            sc_count, _, _ = self_probe.read(model, data)
            roll_deg = abs(math.degrees(math.atan2(-proj_grav[1], -proj_grav[2])))
            pitch_deg = abs(math.degrees(math.asin(max(-1.0, min(1.0, float(proj_grav[0]))))))
            knee_z = float(min(data.xpos[cid][2] for cid in calf_ids))
            hip_max = float(np.max(np.abs(jpos[HIP_COLS])))
            vx, vy, wz = float(lin_vel[0]), float(lin_vel[1]), float(ang_vel[2])

            is_fell = (float(proj_grav[2]) >= -math.sqrt(1.0 - 0.9**2)) or (data.xpos[idx.base_id][2] < 0.14)
            is_sc = sc_count > 0

            r_step = 0.50 + 1.0 * math.exp(-((vx - float(cmd[0])) ** 2) / 0.8)
            if abs(cmd[2]) > 0.2:
                r_step += 0.8 * math.exp(-((wz - float(cmd[2])) ** 2) / 0.25)
            if roll_deg > 10.0:
                r_step -= 0.06 * (roll_deg - 10.0) ** 2
            if pitch_deg > 14.0:
                r_step -= 0.04 * (pitch_deg - 14.0) ** 2
            if knee_z < 0.105:
                r_step -= 15.0 * ((0.105 - knee_z) / 0.05) ** 2
            if abs(cmd[0]) < 3.2 and abs(cmd[2]) < 0.1 and hip_max > 0.12:
                r_step -= 8.0 * (hip_max - 0.12) ** 2

            done = is_fell or is_sc
            if done:
                r_step = -50.0
                fell, sc_hit = is_fell, is_sc

            obs_buf.append(net_in.astype(np.float32))
            act_buf.append(act.astype(np.float32))
            logp_buf.append(logp)
            rew_buf.append(float(r_step))
            done_buf.append(1.0 if done else 0.0)
            if done:
                break

        while pending and pending[0][0] <= t_s + 1e-9:
            active_targets = pending.pop(0)[1]

        q_s, dq_s = data.qpos[qpos_arr], data.qvel[dof_arr]
        tau_d = np.where(pos_mask, kp * (active_targets - q_s) + kd * (-dq_s), kd * (active_targets - dq_s))
        data.ctrl[idx.act_idx] = actuator.clip(tau_d, dq_s)
        data.xfrc_applied[idx.base_id] = 0.0
        for push in sc["pushes"]:
            if float(push["t"]) <= t_s < float(push["t"]) + float(push.get("dur", 0.1)):
                f = np.asarray([float(push["fx"]), float(push["fy"]), float(push.get("fz", 0.0))], dtype=np.float64)
                site = str(push.get("site", "com"))
                pt = data.xipos[idx.base_id] if site == "com" else data.xpos[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"{site}_hip_link")]
                data.xfrc_applied[idx.base_id, :3] += f
                data.xfrc_applied[idx.base_id, 3:] += np.cross(pt - data.xipos[idx.base_id], f)
        mujoco.mj_step(model, data)

    return dict(obs=np.asarray(obs_buf, np.float32), act=np.asarray(act_buf, np.float32), logp=np.asarray(logp_buf, np.float32), rew=np.asarray(rew_buf, np.float32), done=np.asarray(done_buf, np.float32), fell=fell, sc=sc_hit)


class Critic(nn.Module):
    def __init__(self, mean: torch.Tensor, std: torch.Tensor):
        super().__init__()
        self.register_buffer("mean", mean.clone())
        self.register_buffer("std", std.clone())
        mask = torch.ones(600, dtype=torch.float32)
        mask[570:600] = 0.0
        self.register_buffer("mask", mask)
        self.net = nn.Sequential(nn.Linear(600, 512), nn.ELU(), nn.Linear(512, 256), nn.ELU(), nn.Linear(256, 128), nn.ELU(), nn.Linear(128, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(((x - self.mean) / self.std) * self.mask).squeeze(-1)


def main() -> None:
    torch.multiprocessing.set_sharing_strategy("file_system")
    ap = argparse.ArgumentParser()
    ap.add_argument("--init-sd", required=True)
    ap.add_argument("--deploy", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--hidden", default="768,512,256")
    ap.add_argument("--iters", type=int, default=30)
    ap.add_argument("--eps-per-iter", type=int, default=96)
    ap.add_argument("--workers", type=int, default=44)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--kl-coef", type=float, default=0.85)
    ap.add_argument("--sym-coef", type=float, default=0.06)
    ap.add_argument("--critic-warmup", type=int, default=5)
    ap.add_argument("--save-every", type=int, default=15)
    ap.add_argument("--seed", type=int, default=3000)
    a = ap.parse_args()

    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    mirror = MirrorTransform(dev)
    hidden = tuple(int(x) for x in a.hidden.split(","))
    out_dir = Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    init_sd = torch.load(a.init_sd, map_location="cpu", weights_only=True)
    actor = Student(init_sd["mean"], init_sd["std"], hidden).to(dev)
    actor.load_state_dict(init_sd, strict=True)
    anchor = Student(init_sd["mean"], init_sd["std"], hidden).to(dev).eval()
    anchor.load_state_dict(init_sd, strict=True)
    for p in anchor.parameters():
        p.requires_grad_(False)

    log_std = nn.Parameter(torch.full((16,), math.log(0.08), device=dev))
    critic = Critic(init_sd["mean"], init_sd["std"]).to(dev)
    opt_a = torch.optim.AdamW(list(actor.parameters()) + [log_std], lr=a.lr, weight_decay=1e-5)
    opt_c = torch.optim.AdamW(critic.parameters(), lr=5e-4, weight_decay=1e-5)

    t0 = time.time()
    with get_context("spawn").Pool(a.workers) as pool:
        for it in range(1, a.iters + 1):
            actor_cpu_sd = {k: v.detach().cpu() for k, v in actor.state_dict().items()}
            ls_np = log_std.detach().cpu().numpy().astype(np.float32)
            trajs = pool.map(_rollout, [(a.seed + it * 10000 + e, a.deploy, actor_cpu_sd, ls_np, hidden) for e in range(a.eps_per_iter)])

            obs_l = [t["obs"] for t in trajs if len(t["obs"]) > 0]
            act_l = [t["act"] for t in trajs if len(t["obs"]) > 0]
            lp_l = [t["logp"] for t in trajs if len(t["obs"]) > 0]
            rew_l = [t["rew"] for t in trajs if len(t["obs"]) > 0]
            dn_l = [t["done"] for t in trajs if len(t["obs"]) > 0]

            critic.eval()
            with torch.no_grad():
                val_l = [critic(torch.from_numpy(o).to(dev)).cpu().numpy() for o in obs_l]
            advs, rets = [], []
            for r, d, v in zip(rew_l, dn_l, val_l):
                adv = np.zeros(len(r), np.float32)
                gae = 0.0
                for t in reversed(range(len(r))):
                    nxt = 0.0 if d[t] > 0.5 else (v[t + 1] if t + 1 < len(r) else v[t])
                    gae = (r[t] + 0.99 * nxt - v[t]) + 0.99 * 0.95 * (1.0 - d[t]) * gae
                    adv[t] = gae
                advs.append(adv)
                rets.append(adv + v)
            adv_np = np.concatenate(advs)
            adv_np = (adv_np - adv_np.mean()) / (adv_np.std() + 1e-8)

            obs_t = torch.from_numpy(np.concatenate(obs_l)).to(dev)
            act_t = torch.from_numpy(np.concatenate(act_l)).to(dev)
            olp_t = torch.from_numpy(np.concatenate(lp_l)).to(dev)
            adv_t = torch.from_numpy(adv_np).to(dev)
            ret_t = torch.from_numpy(np.concatenate(rets)).to(dev)
            N = len(obs_t)

            critic.train()
            for _ in range(5):
                perm = torch.randperm(N, device=dev)
                for s in range(0, N, 2048):
                    ib = perm[s : s + 2048]
                    opt_c.zero_grad()
                    (0.5 * ((critic(obs_t[ib]) - ret_t[ib]) ** 2).mean()).backward()
                    nn.utils.clip_grad_norm_(critic.parameters(), 1.0)
                    opt_c.step()

            if it > a.critic_warmup:
                actor.train()
                for _ in range(4):
                    perm = torch.randperm(N, device=dev)
                    for s in range(0, N, 2048):
                        ib = perm[s : s + 2048]
                        xb, ab, olp, advb = obs_t[ib], act_t[ib], olp_t[ib], adv_t[ib]
                        mean_a = actor(xb)
                        std_a = torch.exp(torch.clamp(log_std, -3.2, -1.8))
                        lp = -0.5 * (((ab - mean_a) / std_a) ** 2 + 2.0 * torch.log(std_a) + math.log(2.0 * math.pi)).sum(-1)
                        ratio = torch.exp(torch.clamp(lp - olp, -10.0, 10.0))
                        pg = -torch.minimum(ratio * advb, torch.clamp(ratio, 0.8, 1.2) * advb).mean()
                        with torch.no_grad():
                            anc_a = anchor(xb)
                        # Extra 2x KL freeze on flat sprints (vx_cmd > 5.0) so PPO never hurts sprint speed!
                        is_sp = (xb[:, 27] > 5.0).float().unsqueeze(-1)
                        kl = (((mean_a - anc_a) ** 2) * (1.0 + is_sp)).mean()
                        sym = ((actor(mirror.mirror_obs(xb)) - mirror.mirror_act(mean_a)) ** 2).mean()
                        opt_a.zero_grad()
                        (pg + a.kl_coef * kl + a.sym_coef * sym).backward()
                        nn.utils.clip_grad_norm_(list(actor.parameters()) + [log_std], 0.5)
                        opt_a.step()

            print(
                f"[ppo_v30] it={it:03d}/{a.iters} ({time.time()-t0:4.0f}s) ret={np.mean([r.sum() for r in rew_l]):6.1f} "
                f"fell={sum(t['fell'] for t in trajs)}/{len(trajs)} sc={sum(t['sc'] for t in trajs)}/{len(trajs)}",
                flush=True,
            )
            if it % a.save_every == 0 or it == a.iters:
                export_student(copy.deepcopy(actor).cpu().eval(), str(out_dir / f"v30_ppo_it{it:03d}.pt"), it_num=it)


if __name__ == "__main__":
    main()
