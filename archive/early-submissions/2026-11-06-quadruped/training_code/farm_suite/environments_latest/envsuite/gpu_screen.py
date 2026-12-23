"""A fast GPU check with many robots, before the slower reference score.

Not leaderboard-grade: it uses GPU MuJoCo with a larger timestep (implicitfast at 2 ms) so thousands of robots
run quickly. Each robot gets its own command and a push at its own moment, because identical robots would
all do exactly the same thing. A policy whose robots mostly fall stops here.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

PASS_SURVIVAL = 0.8
SCREEN_DT = 0.002
SCREEN_HF_CELL_M = 0.2      # GPU MuJoCo's contact limit, as in dark's training terrain: the fine grids overflow it
PUSH_N, PUSH_S = 250.0, 0.1


def split_bots(total: int, envs: list[str], split: dict | None = None) -> dict[str, int]:
    """Bots per environment: equal unless a split gives shares or counts. Adds up to `total`."""
    split = split or {e: 1.0 for e in envs}
    unknown = set(split) - set(envs)
    if unknown:
        raise ValueError(f"split names unknown environments: {sorted(unknown)}")
    weights = {e: float(split.get(e, 0)) for e in envs}
    whole = sum(weights.values())
    if whole <= 0:
        raise ValueError("split gives no bots to any environment")
    out = {e: int(total * w / whole) for e, w in weights.items()}
    for e in sorted((e for e in envs if weights[e] > 0), key=lambda e: -weights[e]):
        if sum(out.values()) >= total:
            break
        out[e] += 1
    return {e: n for e, n in out.items() if n > 0}


def verdict(per_env: dict[str, dict], threshold: float = PASS_SURVIVAL) -> dict:
    """Pass only if every environment keeps enough robots standing."""
    weak = sorted(e for e, r in per_env.items() if r["survival"] < threshold)
    return {"pass": bool(per_env) and not weak, "threshold": threshold, "weak": weak}


def coarsen(terrain, cell_m: float = SCREEN_HF_CELL_M):
    """The same ground on a coarser height grid, for the screen only. Reference scoring keeps the real one."""
    if not terrain.hfields:
        return terrain
    out = []
    for hf in terrain.hfields:
        ny, nx = hf.heights.shape
        step = max(1, int(round(cell_m / ((hf.x1 - hf.x0) / max(nx - 1, 1)))))
        heights = hf.heights[::step, ::step]
        x1 = hf.x0 + (hf.x1 - hf.x0) * (heights.shape[1] - 1) * step / max(nx - 1, 1)
        y1 = hf.y0 + (hf.y1 - hf.y0) * (heights.shape[0] - 1) * step / max(ny - 1, 1)
        out.append(replace(hf, heights=heights, x1=x1, y1=y1))
    return replace(terrain, hfields=out)


def _screen_env(env_id, c0, profile, net, n, seconds, seed, vx_max, wz_max, device):
    from types import SimpleNamespace

    import mujoco
    import mujoco_warp as mjw
    import torch
    import warp as wp

    from . import sim as ES
    from .config import load_config
    from .scenarios import get_env, trial_terrain
    env = get_env(env_id)
    trial = env.trials[0]
    terrain = coarsen(trial_terrain(env, trial))
    c = ES.apply_hw_limits(c0, profile)
    m = ES.build_model(SimpleNamespace(robot_xml=load_config().robot_xml), env, trial.payload, profile=profile, terrain=terrain, joint_names=c.joint_names)
    m.opt.integrator, m.opt.timestep = mujoco.mjtIntegrator.mjINT_IMPLICITFAST, SCREEN_DT
    rb, motor = ES.Robot(m, c), ES.stress_motor(c, None)
    d0 = mujoco.MjData(m)
    mujoco.mj_resetData(m, d0)
    d0.qpos[rb.free_q:rb.free_q + 3] = [0.0, 0.0, terrain.height_at(0.0, 0.0) + c.init_pos_z]
    d0.qpos[rb.free_q + 3:rb.free_q + 7] = [1, 0, 0, 0]
    d0.qpos[rb.qadr] = c.default_joint_pos
    mujoco.mj_forward(m, d0)
    mw, dw = mjw.put_model(m), mjw.put_data(m, d0, nworld=n, nconmax=128, njmax=800)
    t = lambda v: torch.as_tensor(np.asarray(v, dtype=np.float32), device=device)  # noqa: E731
    rng = np.random.default_rng(seed)
    cmds = t(np.stack([rng.uniform(0.3, 1.0, n) * vx_max, np.zeros(n), rng.uniform(-0.5, 0.5, n) * wz_max], 1))
    push_at = t(rng.uniform(2.0, max(2.5, seconds - 1.0), n))
    push_dir = t(rng.choice([-1.0, 1.0], n))
    qpos, qvel, ctrl = wp.to_torch(dw.qpos), wp.to_torch(dw.qvel), wp.to_torch(dw.ctrl)
    xmat, cvel, xpos, xfrc = wp.to_torch(dw.xmat), wp.to_torch(dw.cvel), wp.to_torch(dw.xpos), wp.to_torch(dw.xfrc_applied)
    qadr, dadr, act = (torch.tensor(v, device=device) for v in (rb.qadr, rb.dadr, rb.act))
    pos = torch.tensor([k == "position" for k in c.kind], device=device)
    wheel = torch.tensor(np.asarray(ES.WHEEL_MASK), device=device)
    a2j = torch.tensor([c.joint_names.index(j) for j in c.action_joint_order], device=device)
    default, scale, lo, hi, kp, kd = (t(v) for v in (c.default_joint_pos, c.action_scale, c.target_lo, c.target_hi, c.stiffness, c.damping))
    gear, eff, sat, vnl, corner = (t(v) for v in (rb.gear, motor.effort, motor.sat, motor.v_nl, motor.v_corner))
    climit, clo, chi = torch.tensor(rb.ctrl_limited, device=device), t(rb.mjcf_ctrl_lo), t(rb.mjcf_ctrl_hi)
    down = torch.tensor([0.0, 0.0, -1.0], device=device)
    decim = int(round(c.policy_dt / SCREEN_DT))
    last, frames, alive, time_s = torch.zeros((n, 16), device=device), [], torch.ones(n, dtype=torch.bool, device=device), 0.0
    cos_fall = float(np.cos(np.radians(70.0)))
    b = rb.base_id
    x0 = xpos[:, b, 0].clone()
    with torch.no_grad():
        for step in range(int(seconds / c.policy_dt)):
            R = xmat[:, b].reshape(-1, 3, 3)
            Rt = R.transpose(1, 2)
            q = qpos[:, qadr] - default
            q[:, wheel] = 0.0
            terms = {"velocity_commands": cmds if time_s >= 1.0 else torch.zeros_like(cmds),
                     "base_ang_vel": (Rt @ cvel[:, b, :3].unsqueeze(-1)).squeeze(-1) * c.ang_vel_scale,
                     "projected_gravity": Rt @ down, "joint_pos_rel": q, "joint_vel_rel": qvel[:, dadr] * c.joint_vel_scale,
                     "last_action": last, "pose_commands": torch.zeros((n, 3), device=device)}
            frame = {k: torch.nan_to_num(torch.clamp(terms[k], -c.obs_clip, c.obs_clip)) for k in c.obs_order}
            if not frames:
                stand = {k: torch.zeros_like(v) for k, v in frame.items()}
                stand["projected_gravity"] = down.expand(n, 3)
                frames = ([stand] * (c.history_size - 1) + [frame]) if c.standing_fill else [frame] * c.history_size
            else:
                frames = frames[1:] + [frame]
            action = net(torch.cat([f[k] for k in c.obs_order for f in frames], dim=1)).to(torch.float32)
            if c.raw_action_clip is not None:
                action = torch.clamp(action, -c.raw_action_clip, c.raw_action_clip)
            last = action.clone()
            a_j = torch.empty_like(action)
            a_j[:, a2j] = action
            targets = torch.minimum(torch.maximum(torch.where(pos, default + a_j * scale, a_j * scale), lo), hi)
            for _ in range(decim):
                qq, vv = qpos[:, qadr], qvel[:, dadr]
                tau = torch.where(pos, kp * (targets - qq) - kd * vv, kd * (targets - vv))
                v = torch.minimum(torch.maximum(vv, -corner), corner)
                top, bot = torch.minimum(sat * (1.0 - v / vnl), eff), torch.maximum(sat * (-1.0 - v / vnl), -eff)
                u = torch.minimum(torch.maximum(tau, bot), top) / gear
                ctrl[:, act] = torch.where(climit, torch.minimum(torch.maximum(u, clo), chi), u)
                on = (push_at <= time_s) & (time_s < push_at + PUSH_S)
                xfrc[:, b] = 0.0
                xfrc[:, b, 1] = on.float() * push_dir * PUSH_N
                mjw.step(mw, dw)
                time_s += SCREEN_DT
            upright = xmat[:, b].reshape(-1, 9)[:, 8]
            alive &= torch.nan_to_num(upright, nan=-1.0) > cos_fall
    moved = torch.nan_to_num(xpos[:, b, 0] - x0)
    speed = float((moved[alive] / max(seconds - 1.0, 1e-6)).mean().item()) if alive.any() else 0.0
    result = {"bots": n, "survival": round(float(alive.float().mean().item()), 4), "mean_speed_mps": round(speed, 3)}
    del mw, dw
    return result


def run_screen(policy, deploy, farm_name, envs, bots, split=None, seconds=10.0, seed=0, out=None, threshold=PASS_SURVIVAL) -> dict:
    import torch

    from .contract import Contract
    from .farms import load_farm
    from .suites import get_profile, resolve_command_limits
    farm = load_farm(farm_name)
    envs = envs or list(farm.envs)
    unknown = sorted(set(envs) - set(farm.envs))
    if unknown:
        raise ValueError(f"{farm_name} has no {unknown}; it has {sorted(farm.envs)}")
    profile = get_profile(farm.suite)
    c0 = Contract.from_deploy_yaml(deploy)
    limits = resolve_command_limits(getattr(c0, "deploy_raw", None), None, {}, deploy_source=str(deploy), config_source="", profile=profile)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    net = torch.jit.load(str(policy), map_location=device).eval()
    per_env = {}
    for env_id, n in split_bots(int(bots), list(envs), split).items():
        print(f"[screen] {env_id}: {n} robots", flush=True)
        per_env[env_id] = _screen_env(env_id, c0, profile, net, n, seconds, seed, limits.vx_max, limits.wz_max, device)
        print(f"[screen] {env_id}: {per_env[env_id]}", flush=True)
    res = {"farm": farm_name, "release": farm.release, "device": device, "seconds": seconds, "environments": per_env,
           "verdict": verdict(per_env, threshold), "note": "A fast check, not a leaderboard score."}
    if out:
        Path(out).mkdir(parents=True, exist_ok=True)
        (Path(out) / "screen.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    return res


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--policy", required=True)
    ap.add_argument("--deploy", required=True)
    ap.add_argument("--farm", required=True)
    ap.add_argument("--scenarios", default=None)
    ap.add_argument("--bots", type=int, default=int(os.environ.get("XTERRA_BOTS") or 1024))
    ap.add_argument("--split", default=None, help='JSON, e.g. {"course_flat": 0.5, "course_grass": 0.5}')
    ap.add_argument("--seconds", type=float, default=10.0)
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    res = run_screen(a.policy, a.deploy, a.farm, a.scenarios.split(",") if a.scenarios else None, a.bots,
                     json.loads(a.split) if a.split else None, a.seconds, out=a.out)
    v = res["verdict"]
    print(f"[screen] {'PASS' if v['pass'] else 'FAIL'}: {v}", flush=True)
    return 0 if v["pass"] else 3


if __name__ == "__main__":
    sys.exit(main())
