"""Recurrent PPO fine-tuning of the single student network on the OFFICIAL CPU physics (test-suite harness).

Rollouts: CPU worker processes drive the current network (Gaussian exploration) through a fresh mix of suite
scenarios each iteration and return per-step observations, actions, log-probs, anchor actions, rewards and
privileged critic features (true heading error, lane offset, velocities). Learning: GPU, whole-episode GRU
replay (episodes start from a zero state), clipped PPO, privileged critic, and a decaying pull toward the
starting network so skills the reward does not cover are kept.

    python -m fast_aux.ppo_cpu --init runs/dagger/model_r5.pt --run ppo1 --minutes 50
"""
import argparse
import csv
import math
import os
import sys
import time
import zlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

import numpy as np
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
from fast_aux.paths import SIM_REPO as _SIM, SUITE_REPO as ENVS_DIR, assets_dir, eval_module_name
ASSETS_DIR = assets_dir()

# (env_id, trial, weight). Dashes dominate: they are where drift shows.
SCEN = [
    ("dash_standing", "dash", 4.0),
    ("dash_standing_payload", "dash", 4.0),
    ("turn_at_speed", "ampp1_00", 1.0),
    ("turn_at_speed", "ampp0_50", 1.0),
    ("cmd_sweep_flat", "vxp0_00_vyp0_00_wzp1_00", 1.0),
    ("cmd_sweep_flat", "vxp0_00_vyp0_00_wzm1_00", 1.0),
    ("cmd_sweep_flat", "vxp0_00_vyp0_50_wzp0_00", 1.0),
    ("cmd_sweep_flat", "vxp0_00_vym0_50_wzp0_00", 1.0),
    ("cmd_sweep_flat", "vxp2_00_vyp0_00_wzp0_50", 0.7),
    ("cmd_sweep_flat", "vxp2_00_vyp0_00_wzm0_50", 0.7),
    ("cmd_sweep_flat", "vxm1_00_vyp0_00_wzp0_00", 0.7),
    ("terrain_sweep_uneven", "vxp4_25", 1.0),
    ("stress_payload_com", "payload_com_p0_07_p0_00_p0_14", 1.0),
    ("stress_payload_com", "payload_com_m0_07_p0_00_p0_14", 1.0),
    ("stress_stairs", "stairs_p0_08", 1.0),
    ("stress_push", "push_p1_10", 0.7),
    # the official script's command box beyond the suite's built-in trials (custom segments)
    ("sched", "6:0,1.5,0", 0.8), ("sched", "6:0,-1.5,0", 0.8), ("sched", "6:0,1.0,0", 0.6), ("sched", "6:0,-1.0,0", 0.6),
    ("sched", "6:0,0,2.0", 0.6), ("sched", "6:0,0,-2.0", 0.6), ("sched", "6:0,0,1.5", 0.6), ("sched", "6:0,0,-1.5", 0.6),
    # the official script's base-pose sweeps, through the organisers' eval harness (standing still)
    ("pose", "-0.15,0,0", 0.5), ("pose", "-0.3,0,0", 0.5), ("pose", "0,0.3,0", 0.4), ("pose", "0,-0.3,0", 0.4),
    ("pose", "0,0,0.2", 0.4), ("pose", "0,0,-0.2", 0.4),
]
# Driver-steered courses: every one must FINISH (no fall, no lane exit, torque rule kept). Bumps weigh most
# because even the teacher fails them; the rest of the old mix stays in so nothing regresses.
COURSES = [
    ("course_bumps_5cm", "dash", 5.0), ("course_bumps_10cm", "dash", 5.0),
    ("course_flat", "dash", 2.5), ("course_grass", "dash", 2.5), ("course_marble", "dash", 2.5),
    ("course_bumps_5cm", "dash@payload", 2.0), ("course_bumps_10cm", "dash@payload", 2.0),
    ("course_flat", "dash@payload", 1.5), ("course_grass", "dash@payload", 1.5), ("course_marble", "dash@payload", 1.5),
]
# Steering at speed: straight for 2.5 s, then hold a turn for 5 s (no teacher shows these; reward-driven).
STEER = [("sched", f"2.5:{vx},0,0;5:{vx},0,{wz}", 1.0)
         for vx in (1.5, 2.0, 3.0, 4.0, 5.0, 6.0) for wz in (-1.0, -0.6, -0.3, 0.3, 0.6, 1.0)]
SCEN_STEER = STEER + [(e, t, 0.5 * w) for e, t, w in COURSES] + [(e, t, 0.4 * w) for e, t, w in SCEN]
SCEN_COURSES = COURSES + [(e, t, w * (0.5 if "dash_standing" in e else 1.0)) for e, t, w in SCEN]
CF_DIM = 17
_W = {}


def _make(path):
    sd0 = torch.load(path, map_location="cpu", weights_only=False)
    if isinstance(sd0, dict) and sd0.get("arch") == "ff" or str(path).endswith("ff.pt"):
        from fast_aux.ff_policy import FFAdapter, FFPolicy
        net = FFPolicy(); net.load_state_dict(sd0["model"] if "model" in sd0 else sd0)
        return FFAdapter(net).eval()
    from fast_aux.model import StudentPolicy, load_expanding
    m = StudentPolicy(integ_dim=0)
    sd = torch.load(path, map_location="cpu", weights_only=False)
    load_expanding(m, sd["model"] if "model" in sd else sd)
    return m.eval()


def _init(init_ckpt, base_pt):
    torch.set_num_threads(1)
    if str(ENVS_DIR) not in sys.path:
        sys.path.insert(0, str(ENVS_DIR))
    _W["pi"] = _make(init_ckpt)
    _W["ref"] = _make(init_ckpt)
    _W["base_pt"] = base_pt


def _yaw(rpy):
    return rpy[:, 2]


def rollout(job):
    from envsuite.config import load_config
    from envsuite.policy import load_policy
    from envsuite.run import effective_contract
    from envsuite.scenarios import get_env, resolve_trial, trial_terrain
    from envsuite.sim import build_model, run_trial, Robot, apply_hw_limits
    from envsuite.steplog import StepRecorder
    from envsuite.suites import get_profile, CommandLimits
    from envsuite.metrics_v12 import point_metrics

    pi, ref = _W["pi"], _W["ref"]
    pi.load_state_dict({k: torch.as_tensor(v) for k, v in job["sd"].items()}, strict=False)
    std = np.asarray(job["std"], dtype=np.float32)
    rng = np.random.default_rng(job["seed"] * 7 + 1)
    cfg = load_config(ASSETS_DIR)
    prof = get_profile(None)
    p = load_policy(_W["base_pt"], seed=job["seed"])
    contract, _ = effective_contract(p.contract, prof, None)
    if job["env_id"] == "pose":
        return rollout_pose(job)
    if job["env_id"] == "sched":
        from envsuite.scenarios import Segment, Trial
        env = get_env("cmd_sweep_flat")
        segs = []
        for part in job["trial"].split(";"):
            dur, c = part.split(":")
            vx, vy, wz = (float(x) for x in c.split(","))
            segs.append(Segment(float(dur), vx=vx, vy=vy, wz=wz, settle=0.0, label="s"))
        t0 = Trial("sched", segs, meta={"cmd": [0.0, 0.0, 0.0]})
    else:
        env = get_env(job["env_id"])
        tname, _, variant = job["trial"].partition("@")
        t0 = next(t for t in env.trials if t.name == tname)
        if variant == "payload":
            import dataclasses
            t0 = dataclasses.replace(t0, payload=get_env("dash_standing_payload").trials[0].payload)
    trial = resolve_trial(env, t0, CommandLimits(vx_max=8.0).scale(), mrs=8.0)
    model = build_model(cfg, env, trial.payload, profile=prof, joint_names=contract.joint_names,
                        terrain=trial_terrain(env, trial))
    c_hw = apply_hw_limits(contract, prof)
    rec = StepRecorder(model, Robot(model, c_hw), c_hw)
    h = [torch.zeros(1, pi.hidden_dim), torch.zeros(1, ref.hidden_dim)]
    O, A, LP, MR = [], [], [], []

    def act(obs_np):
        x = torch.from_numpy(np.asarray(obs_np, dtype=np.float32).reshape(1, 600))
        with torch.no_grad():
            mu, _, h[0] = pi.forward_step(x, h[0])
            mr, _, h[1] = ref.forward_step(x, h[1])
        mu = mu[0].numpy()
        a = mu + std * rng.standard_normal(16).astype(np.float32)
        lp = float((-0.5 * ((a - mu) / std) ** 2 - np.log(std) - 0.5 * np.log(2 * np.pi)).sum())
        O.append(x[0].numpy()); A.append(a); LP.append(lp); MR.append(mr[0].numpy())
        return a.astype(np.float64)

    p.act = act
    ts = (job["seed"] * 7919 + zlib.crc32(f"{job['env_id']}/{trial.name}/{job['trial']}".encode())) & 0x7FFFFFFF
    log = run_trial(model, env, trial, p, contract, rng_seed=ts, profile=prof, recorder=rec)
    s = log.steps
    pm = point_metrics(env, trial, log)
    n = min(len(O), len(s["t"]))
    if n < 8:
        return None
    cmd = s["cmd"][:n, :3].astype(np.float32)
    v = s["true_lin_vel_b"][:n].astype(np.float32)
    w = s["true_ang_vel_b"][:n].astype(np.float32)
    rpy = s["true_rpy"][:n].astype(np.float32)
    pos = s["base_pos"][:n].astype(np.float32)
    ratio = s["tau_ratio"][:n].astype(np.float32)
    A_ = np.stack(A[:n])
    # reference heading/line: reset whenever the command changes or is not straight
    straight = (np.abs(cmd[:, 1]) < 0.05) & (np.abs(cmd[:, 2]) < 0.05) & (np.abs(cmd[:, 0]) > 0.3)
    yaw = _yaw(rpy)
    ref_yaw = np.zeros(n, np.float32); x0 = np.zeros((n, 2), np.float32)
    ry, rp = yaw[0], pos[0, :2]
    for t in range(n):
        if t == 0 or not straight[t] or np.any(np.abs(cmd[t] - cmd[t - 1]) > 1e-3):
            ry, rp = yaw[t], pos[t, :2]
        ref_yaw[t], x0[t] = ry, rp
    he = np.sin(yaw - ref_yaw)
    d = pos[:, :2] - x0
    lat = -np.sin(ref_yaw) * d[:, 0] + np.cos(ref_yaw) * d[:, 1]
    sg = straight.astype(np.float32)
    std_vx = np.maximum(0.25, 0.2 * np.abs(cmd[:, 0]))
    e_vx = v[:, 0] - cmd[:, 0]
    over = np.zeros((n, 16), np.float32); run = np.zeros(16, np.float32)
    for t in range(n):
        run = np.where(ratio[t] > 0.8, run + 1.0, 0.0); over[t] = np.clip(run - W_SAT_FREE, 0.0, 10.0)
    tilt = np.maximum(np.sqrt(np.sin(rpy[:, 0]) ** 2 + np.sin(rpy[:, 1]) ** 2) - 0.42, 0.0)
    da = np.diff(A_, axis=0, prepend=A_[:1])
    W = dict(job["w"])
    course = job["env_id"].startswith("course_")
    if job["env_id"].startswith("course_bumps"):
        W["vx"] *= W.get("bumps_vx", 1.0)  # speed on bumps does not matter: finishing does
    if course:
        W["fall"] = W.get("course_fall", W["fall"])
    r = (W["alive"] + W["vx"] * (2.0 * np.exp(-e_vx ** 2 / std_vx ** 2) + np.maximum(0.0, 1.0 - np.abs(e_vx) / 4.0))
         + W["vy"] * np.exp(-(v[:, 1] - cmd[:, 1]) ** 2 / 0.0625) + W["wz"] * np.exp(-(w[:, 2] - cmd[:, 2]) ** 2 / 0.0625)
         - W["head"] * sg * he ** 2 - W["lat"] * sg * (v[:, 1] ** 2 + 0.1 * np.clip(lat, -3, 3) ** 2)
         - W["wob"] * sg * w[:, 2] ** 2 - 0.03 * (w[:, 0] ** 2 + w[:, 1] ** 2) - 8.0 * tilt
         - W["sat"] * over.sum(1) - W.get("sat_soft", 0.0) * np.maximum(ratio - 0.75, 0.0).sum(1)
         - W["rate"] * (da ** 2).sum(1)) * 0.02
    fell = not bool(pm.get("survival")) and log.termination != "lane_exit"
    lane_exit = log.termination == "lane_exit"
    term = np.zeros(n, np.float32)
    if fell or lane_exit:
        r[-1] += W["fall"] if fell else W["lane"]
        term[-1] = 1.0
    elif course and log.termination == "completed":
        r[-1] += W.get("finish", 0.0)
    pl_mass = float(trial.payload.mass) if getattr(trial, "payload", None) is not None else 0.0
    cf = np.concatenate([cmd, v, w, np.sin(rpy[:, :2]), np.stack([he, np.cos(yaw - ref_yaw), np.clip(lat, -3, 3) / 3, sg], 1),
                         np.full((n, 1), pl_mass / 10.0, np.float32), np.full((n, 1), float(course), np.float32)], 1)
    return dict(obs=np.stack(O[:n]), act=A_, logp=np.array(LP[:n], np.float32), mu_ref=np.stack(MR[:n]),
                rew=r.astype(np.float32), term=term, cf=cf.astype(np.float32), kind=job["env_id"],
                wz_err=float(np.abs(w[:, 2] - cmd[:, 2])[np.abs(cmd[:, 2]) > 0.05].mean()) if (np.abs(cmd[:, 2]) > 0.05).any() else None,
                vx_turn=float(v[:, 0][np.abs(cmd[:, 2]) > 0.05].mean()) if (np.abs(cmd[:, 2]) > 0.05).any() else 0.0,
                aw=W.get("anchor_scale", 1.0), sat_run=float(max(_longest(ratio[:, j] > 0.8) for j in range(16))),
                fell=fell, lane_exit=lane_exit, done_ok=log.termination == "completed",
                x=float(pos[-1, 0]), lat=float(lat[-1]), head=float(np.abs(he[straight]).mean()) if straight.any() else 0.0)


def rollout_pose(job):
    """Standing still with a base-pose command, through the organisers' eval harness (as the official script's
    pose sweeps). Reward: stay upright, stay still, reach the commanded height. Pitch/roll targets are not
    pushed (only kept stable); the anchor keeps the rest of the behaviour."""
    import argparse as _ap
    import mujoco
    import importlib
    cwd = os.getcwd()
    try:
        os.chdir(_SIM)
        if str(_SIM / "scripts") not in sys.path:
            sys.path.insert(0, str(_SIM / "scripts"))
        E = importlib.import_module(eval_module_name())
        from _actuator import add_actuator_args
        pa = _ap.ArgumentParser(); add_actuator_args(pa)
        import io
        from contextlib import redirect_stdout
        with redirect_stdout(io.StringIO()):
            rt = E.build_runtime("p", str(ROOT / _W["base_pt"]) if not Path(_W["base_pt"]).is_absolute() else _W["base_pt"],
                                 None, False, None, height_min=E.HEIGHT_MIN, actuator_args=pa.parse_args([]))
        rt.spawn_yaw = 0.0
        pose = np.array([float(x) for x in job["trial"].split(",")], np.float32)
        rt.cmd_pose = pose
        scene = str(next(_SIM.glob("**/xmls/scene_flat.xml")))
        m = E.load_model(scene, 0.0, 0.10)
        d = mujoco.MjData(m)
        idx = E.index_model(m)
        pi, ref = _W["pi"], _W["ref"]
        pi.load_state_dict({k: torch.as_tensor(v) for k, v in job["sd"].items()}, strict=False)
        std = np.asarray(job["std"], dtype=np.float32)
        rng = np.random.default_rng(job["seed"] * 7 + 3)
        h = [torch.zeros(1, pi.hidden_dim), torch.zeros(1, ref.hidden_dim)]
        O, A, LP, MR = [], [], [], []

        class Pol:
            def __call__(self, t_in):
                x = t_in.reshape(1, 600).float()
                with torch.no_grad():
                    mu, _, h[0] = pi.forward_step(x, h[0])
                    mr, _, h[1] = ref.forward_step(x, h[1])
                mu_ = mu[0].numpy()
                a = mu_ + std * rng.standard_normal(16).astype(np.float32)
                lp = float((-0.5 * ((a - mu_) / std) ** 2 - np.log(std) - 0.5 * np.log(2 * np.pi)).sum())
                O.append(x[0].numpy()); A.append(a); LP.append(lp); MR.append(mr[0].numpy())
                return torch.from_numpy(a).reshape(1, 16)

        rt.policy = Pol()
        log = E.rollout(m, d, rt, idx, np.zeros(3, np.float32), 6.0)
    finally:
        os.chdir(cwd)
    n = min(len(O), len(log["t"]))
    if n < 8:
        return None
    W = job["w"]
    vx, vy = np.asarray(log["vx"][:n]), np.asarray(log["vy"][:n])
    pz, gz = np.asarray(log["pz"][:n]), np.asarray(log["gz"][:n])
    yaw = np.unwrap(np.radians(np.asarray(log["yaw"][:n])))  # the harness logs heading in degrees
    wz = np.diff(yaw, prepend=yaw[:1]) / 0.02
    A_ = np.stack(A[:n]); da = np.diff(A_, axis=0, prepend=A_[:1])
    h_t = 0.44049 + float(pose[0])
    fell = bool((gz > -0.5).any())
    r = (W["alive"] + 1.0 * np.exp(-((pz - h_t) / 0.05) ** 2) - 1.0 * (vx ** 2 + vy ** 2) - 0.5 * wz ** 2
         - W["rate"] * (da ** 2).sum(1)) * 0.02
    term = np.zeros(n, np.float32)
    if fell:
        k = int(np.argmax(gz > -0.5)); n = max(8, k + 1)
        r = r[:n]; term = term[:n]; r[-1] += W["fall"]; term[-1] = 1.0
    gx_, gy_ = np.asarray(log["gx"][:n]), np.asarray(log["gy"][:n])
    cf = np.concatenate([np.zeros((n, 3)), np.stack([vx[:n], vy[:n], np.zeros(n)], 1), np.stack([np.zeros(n), np.zeros(n), wz[:n]], 1),
                         np.stack([gx_, gy_], 1), np.tile([0.0, 1.0, 0.0, 0.0], (n, 1)), np.zeros((n, 2))], 1)
    return dict(obs=np.stack(O[:n]), act=A_[:n], logp=np.array(LP[:n], np.float32), mu_ref=np.stack(MR[:n]),
                rew=r[:n].astype(np.float32), term=term[:n], cf=cf.astype(np.float32), kind="pose",
                fell=fell, lane_exit=False, done_ok=not fell, x=0.0, lat=0.0, head=0.0, aw=1.0, sat_run=0.0)


W_SAT_FREE = 3.0  # ticks over 80 % allowed before the torque penalty starts (the rule allows 5)


def _longest(mask):
    best = cur = 0
    for v in mask:
        cur = cur + 1 if v else 0
        best = max(best, cur)
    return best * 0.02


def _ckpt(pi, it):
    from fast_aux.ff_policy import FFAdapter
    if isinstance(pi, FFAdapter):
        return {"model": pi.net.state_dict(), "arch": "ff", "it": it}
    return {"model": pi.state_dict(), "it": it}


def _export(pi, ck, out_dir, base_pt):
    """TorchScript + deploy.yaml for a checkpoint: FF policies keep the base policy's deploy.yaml."""
    from fast_aux.ff_policy import FFAdapter, export
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    if isinstance(pi, FFAdapter):
        import copy, shutil
        export(copy.deepcopy(pi.net), str(out_dir / "final.pt"))
        dy = Path(base_pt).parent / "deploy.yaml"
        if dy.is_file():
            shutil.copy(dy, out_dir / "deploy.yaml")
    else:
        from fast_aux.export_student import export_student
        export_student(str(ck), str(out_dir))


def mlp(i, hs, o):
    L, d = [], i
    for h in hs:
        L += [nn.Linear(d, h), nn.ELU()]; d = h
    return nn.Sequential(*L, nn.Linear(d, o))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--init", default="runs/dagger/model_r5.pt")
    ap.add_argument("--base-pt", default="policy/final.pt")
    ap.add_argument("--run", default="ppo1")
    ap.add_argument("--minutes", type=float, default=50)
    ap.add_argument("--episodes", type=int, default=36, help="episodes per iteration")
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--mb", type=int, default=12, help="episodes per minibatch")
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--std", type=float, default=0.10)
    ap.add_argument("--critic-warmup", type=int, default=5)
    ap.add_argument("--anchor0", type=float, default=2.0)
    ap.add_argument("--anchor1", type=float, default=0.3)
    ap.add_argument("--anchor-iters", type=int, default=60)
    ap.add_argument("--save-every", type=int, default=10)
    ap.add_argument("--w-head", type=float, default=8.0)
    ap.add_argument("--w-lat", type=float, default=2.0)
    ap.add_argument("--w-lane", type=float, default=-3.0, help="terminal penalty for leaving the lane")
    ap.add_argument("--learner-threads", type=int, default=0, help="CPU threads for the update when there is no GPU")
    ap.add_argument("--kl-stop", type=float, default=0.03, help="stop an iteration's epochs above this KL")
    ap.add_argument("--kl-target", type=float, default=0.01, help="adaptive lr keeps KL within [target/2, 2*target]")
    ap.add_argument("--lr-min", type=float, default=1e-6)
    ap.add_argument("--mix", choices=("dash", "courses", "steer"), default="dash",
                    help="courses = driver-steered farm courses first; steer = turning at speed first")
    ap.add_argument("--steer-wz", type=float, default=4.0, help="yaw-rate tracking weight on steering segments")
    ap.add_argument("--steer-vx", type=float, default=0.6, help="speed tracking weight on steering segments")
    ap.add_argument("--steer-anchor", type=float, default=0.2, help="anchor scale on steering segments")
    ap.add_argument("--gamma", type=float, default=0.99)
    ap.add_argument("--lam", type=float, default=0.95)
    ap.add_argument("--leg-std", type=float, default=0.0, help=">0: exploration std of the 12 leg joints (wheels keep --std)")
    ap.add_argument("--w-fall", type=float, default=-10.0)
    ap.add_argument("--w-course-fall", type=float, default=-10.0)
    ap.add_argument("--w-finish", type=float, default=0.0, help="bonus for finishing a course")
    ap.add_argument("--w-sat", type=float, default=0.5)
    ap.add_argument("--w-sat-soft", type=float, default=0.0, help="penalty on torque ratio above 0.75")
    ap.add_argument("--bumps-vx", type=float, default=1.0, help="scale on the speed reward on bump courses")
    ap.add_argument("--course-anchor", type=float, default=1.0, help="scale on the anchor for course episodes")
    a = ap.parse_args()
    if a.learner_threads > 0:
        torch.set_num_threads(a.learner_threads)

    from fast_aux.export_student import export_student
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = ROOT / "runs" / "ppo" / a.run
    out.mkdir(parents=True, exist_ok=True)
    pi = _make(a.init).to(dev).train()
    critic = mlp(CF_DIM, (256, 256), 1).to(dev)
    std0 = torch.full((16,), a.std)
    if a.leg_std > 0:
        std0[[i for i in range(16) if i % 4 != 3]] = a.leg_std
    log_std = std0.log().to(dev).requires_grad_(True)
    opt = torch.optim.Adam([{"params": list(pi.parameters()) + [log_std], "lr": a.lr},
                            {"params": critic.parameters(), "lr": 3e-4}])
    W = dict(alive=0.5, vx=2.0, vy=1.0, wz=1.0, head=a.w_head, lat=a.w_lat, wob=0.05, sat=a.w_sat, rate=0.002, fall=a.w_fall,
             lane=a.w_lane, course_fall=a.w_course_fall, finish=a.w_finish, sat_soft=a.w_sat_soft, bumps_vx=a.bumps_vx)
    scen = {"courses": SCEN_COURSES, "steer": SCEN_STEER}.get(a.mix, SCEN)
    wts = np.array([s[2] for s in scen]); wts /= wts.sum()
    rng = np.random.default_rng(0)
    f = open(out / "metrics.csv", "w", newline=""); log = csv.writer(f)
    log.writerow(["it", "min", "steps", "ret", "falls", "lane_exits", "dash_done", "dash_x", "head", "anchor", "kl", "std", "lr"])
    t0 = time.time(); it = 0; gamma, lam, clip = a.gamma, a.lam, 0.2
    with ProcessPoolExecutor(max_workers=a.workers, initializer=_init, initargs=(a.init, a.base_pt)) as ex:
        while (time.time() - t0) / 60 < a.minutes:
            it += 1
            sd = {k: v.detach().cpu().numpy() for k, v in pi.state_dict().items()}  # numpy: no shared fds
            std = log_std.detach().exp().cpu().numpy()
            pick = rng.choice(len(scen), size=a.episodes, p=wts)
            def wfor(e, t):
                if e == "sched" and ";" in t:  # a steering segment
                    return dict(W, wz=a.steer_wz, vx=a.steer_vx, anchor_scale=a.steer_anchor)
                return dict(W, anchor_scale=a.course_anchor if e.startswith("course_") else 1.0)
            jobs = [dict(sd=sd, std=std, env_id=scen[k][0], trial=scen[k][1], seed=int(rng.integers(0, 10**6)),
                         w=wfor(scen[k][0], scen[k][1])) for k in pick]
            t_roll = time.time()
            eps = [e for e in ex.map(rollout, jobs) if e is not None]
            t_roll = time.time() - t_roll
            t_upd = time.time()
            # ---- GAE per episode on the GPU ----
            T = max(len(e["rew"]) for e in eps); B = len(eps)
            def pad(key, dim=None):
                arr = np.zeros((B, T) + ((dim,) if dim else ()), np.float32)
                for i, e in enumerate(eps):
                    arr[i, :len(e[key])] = e[key]
                return torch.from_numpy(arr).to(dev)
            obs, act, lp0, mref = pad("obs", 600), pad("act", 16), pad("logp"), pad("mu_ref", 16)
            rew, term, cf = pad("rew"), pad("term"), pad("cf", CF_DIM)
            mask = torch.zeros(B, T, device=dev)
            for i, e in enumerate(eps):
                mask[i, :len(e["rew"])] = 1.0
            aw = torch.tensor([float(e.get("aw", 1.0)) for e in eps], device=dev)
            with torch.no_grad():
                val = critic(cf).squeeze(-1) * mask
                adv = torch.zeros(B, T, device=dev); g = torch.zeros(B, device=dev)
                for t in reversed(range(T)):
                    nv = val[:, t + 1] if t + 1 < T else torch.zeros(B, device=dev)
                    nv = torch.where(mask[:, t + 1] > 0 if t + 1 < T else torch.zeros(B, dtype=torch.bool, device=dev), nv, val[:, t])  # bootstrap at a non-terminal episode end
                    nonterm = 1.0 - term[:, t]
                    delta = (rew[:, t] + gamma * nv * nonterm - val[:, t]) * mask[:, t]
                    g = delta + gamma * lam * nonterm * g * mask[:, t]
                    adv[:, t] = g
                ret = adv + val
                m = mask > 0
                adv = (adv - adv[m].mean()) / (adv[m].std() + 1e-8) * mask
            frac = min(1.0, it / a.anchor_iters)
            k_anchor = a.anchor0 + (a.anchor1 - a.anchor0) * frac
            train_pi = it > a.critic_warmup
            kls, ams = [], []
            stop = False
            lens = mask.sum(1).long()
            order = torch.argsort(lens)  # minibatches of similar-length episodes: little padding
            for _ in range(a.epochs):
                if stop:
                    break
                chunks = list(order.split(a.mb))
                for ci in torch.randperm(len(chunks)).tolist():
                    idx = chunks[ci]
                    Tm = int(lens[idx].max())
                    mu, _, _, _ = pi.forward_sequence(obs[idx, :Tm])
                    mk = mask[idx, :Tm]
                    sdv = log_std.exp()
                    lp = (-0.5 * ((act[idx, :Tm] - mu) / sdv) ** 2 - log_std - 0.5 * math.log(2 * math.pi)).sum(-1)
                    ratio = torch.exp((lp - lp0[idx, :Tm]) * mk)
                    A_ = adv[idx, :Tm]
                    pg = -(torch.min(ratio * A_, torch.clamp(ratio, 1 - clip, 1 + clip) * A_) * mk).sum() / mk.sum()
                    v = critic(cf[idx, :Tm]).squeeze(-1)
                    vl = (((v - ret[idx, :Tm]) ** 2) * mk).sum() / mk.sum()
                    am = ((((mu - mref[idx, :Tm]) ** 2).mean(-1)) * mk * aw[idx, None]).sum() / mk.sum()
                    loss = vl + ((pg + k_anchor * am) if train_pi else 0.0 * pg)
                    opt.zero_grad(set_to_none=True); loss.backward()
                    nn.utils.clip_grad_norm_(list(pi.parameters()) + list(critic.parameters()), 1.0); opt.step()
                    with torch.no_grad():
                        kls.append(float(((lp0[idx, :Tm] - lp) * mk).sum() / mk.sum())); ams.append(float(am))
                        log_std.clamp_(math.log(0.03), math.log(0.3))
                    if train_pi and kls[-1] > a.kl_stop:  # PPO early stop: this iteration has moved far enough
                        stop = True
                        break
            if train_pi:  # keep KL near 0.01
                mk_ = float(np.mean(kls))
                lr_now = opt.param_groups[0]["lr"]
                lr_now = (max(a.lr_min, lr_now / 1.5) if mk_ > 2 * a.kl_target
                          else (min(1e-4, lr_now * 1.5) if mk_ < 0.5 * a.kl_target else lr_now))
                opt.param_groups[0]["lr"] = lr_now
            t_upd = time.time() - t_upd
            print(f"[time] rollouts {t_roll:.0f} s, update {t_upd:.0f} s", flush=True)
            d_ = [e for e in eps if "dash" in e["kind"]]
            row = [it, round((time.time() - t0) / 60, 1), int(mask.sum()), round(float((rew * mask).sum() / B), 3),
                   sum(e["fell"] for e in eps), sum(e["lane_exit"] for e in eps),
                   f"{sum(e['done_ok'] for e in d_)}/{len(d_)}", round(float(np.mean([e["x"] for e in d_])) if d_ else 0, 1),
                   round(float(np.mean([e["head"] for e in eps])), 4), round(float(np.mean(ams)), 5), round(float(np.mean(kls)), 5),
                   round(float(log_std.exp().mean()), 3), f"{opt.param_groups[0]['lr']:.1e}"]
            log.writerow(row); f.flush()
            s_ = [e for e in eps if e["kind"] == "sched" and e.get("wz_err") is not None]
            if s_:
                print(f"   steer segments: n {len(s_)} falls {sum(e['fell'] for e in s_)} mean |wz err| "
                      f"{np.mean([e['wz_err'] for e in s_]):.3f} mean vx {np.mean([e['vx_turn'] for e in s_]):.2f}", flush=True)
            c_ = [e for e in eps if e["kind"].startswith("course_")]
            if c_:
                bykind = {}
                for e in c_:
                    k = e["kind"].replace("course_", "")
                    b = bykind.setdefault(k, [0, 0, 0, 0.0])
                    b[0] += 1; b[1] += int(e["done_ok"]); b[2] += int(e["fell"] or e["lane_exit"]); b[3] = max(b[3], e["sat_run"])
                print("   courses (n/finished/failed/max sat80 run s): "
                      + ", ".join(f"{k} {v[0]}/{v[1]}/{v[2]}/{v[3]:.2f}" for k, v in sorted(bykind.items())), flush=True)
            print(f"[it {it:3d}] {row[1]:5.1f} min steps {row[2]:6d} ret {row[3]:+.2f} falls {row[4]} lane_exits {row[5]} "
                  f"dashes done {row[6]} mean dash x {row[7]} head {row[8]} anchor {row[9]} kl {row[10]} std {row[11]} lr {row[12]}"
                  f"{'' if train_pi else ' (critic warm-up)'}", flush=True)
            if it % a.save_every == 0:
                ck = out / f"model_{it}.pt"; torch.save(_ckpt(pi, it), ck)
                _export(pi, ck, out / f"policy_{it}", a.base_pt); print(f"[ppo] saved {ck.name}", flush=True)
    ck = out / "model_last.pt"; torch.save(_ckpt(pi, it), ck)
    _export(pi, ck, out / "policy_last", a.base_pt)
    print(f"[ppo] done: {it} iterations in {(time.time() - t0) / 60:.1f} min -> {out / 'policy_last'}", flush=True)


if __name__ == "__main__":
    main()
