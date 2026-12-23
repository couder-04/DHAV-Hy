"""Closed-loop fine-tuning of the student's steer layer with evolution strategies (OpenAI-ES).

Only `steer.lin` (about 1,000 weights, starts at zero) is tuned; the rest of the network is frozen. Each
generation draws FRESH random seeds and a mixed scenario set (straight dashes with and without payload, turning,
turn on the spot, sidestep, curved driving, uneven ground, stairs, offset payload); all candidates of a generation
see the same seeds (paired comparison). A separate held-out seed set, never used for updates, decides which
weights are kept.

    python -m fast_aux.es_finetune --base runs/dagger/model_r4.pt \
        --base-pt fast_aux/candidates/r4/final.pt --gens 20 --workers 12
"""
import argparse
import json
import os
import sys
import time
import zlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_k, "1")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
from fast_aux.paths import SIM_REPO as _SIM, SUITE_REPO as ENVS_DIR, assets_dir, eval_module_name
ASSETS_DIR = assets_dir()

DASH = [("dash_standing", "dash"), ("dash_standing_payload", "dash")]
OTHER = [
    ("turn_at_speed", "ampp1_00", "track"),
    ("turn_at_speed", "ampp0_50", "track"),
    ("cmd_sweep_flat", "vxp0_00_vyp0_00_wzp1_00", "track"),
    ("cmd_sweep_flat", "vxp0_00_vyp0_00_wzm1_00", "track"),
    ("cmd_sweep_flat", "vxp0_00_vyp0_50_wzp0_00", "track"),
    ("cmd_sweep_flat", "vxp0_00_vym0_50_wzp0_00", "track"),
    ("cmd_sweep_flat", "vxp2_00_vyp0_00_wzp0_50", "track"),
    ("cmd_sweep_flat", "vxp2_00_vyp0_00_wzm0_50", "track"),
    ("terrain_sweep_uneven", "vxp4_25", "track"),
    ("stress_payload_com", "payload_com_p0_07_p0_00_p0_14", "track"),
    ("stress_payload_com", "payload_com_m0_07_p0_00_p0_14", "track"),
    ("stress_stairs", "stairs_p0_08", "stairs"),
]

_W = {}


def _make_model(base_ckpt: str):
    from fast_aux.model import StudentPolicy, load_expanding
    sd = torch.load(base_ckpt, map_location="cpu", weights_only=False)["model"]
    n = int(sd["integ.f1.weight"].shape[0]) if "integ.f1.weight" in sd else 0
    m = StudentPolicy(integ_dim=n)
    load_expanding(m, sd)
    m.eval()
    return m


def _init_worker(base_ckpt: str, base_pt: str):
    torch.set_num_threads(1)
    if str(ENVS_DIR) not in sys.path:
        sys.path.insert(0, str(ENVS_DIR))
    _W["model"] = _make_model(base_ckpt)
    _W["base_pt"] = base_pt


def _set_theta(theta: np.ndarray, scale: np.ndarray):
    lin = _W["model"].steer.lin
    n_in = lin.weight.shape[1]
    w = theta[: 8 * n_in].reshape(8, n_in) / scale[None, :]
    with torch.no_grad():
        lin.weight.copy_(torch.from_numpy(w.astype(np.float32)))
        lin.bias.copy_(torch.from_numpy(theta[8 * n_in:].astype(np.float32)))


def _max_run(mask: np.ndarray) -> float:
    r = b = 0
    for v in mask:
        r = r + 1 if v else 0
        b = max(b, r)
    return b * 0.02


def rollout(job: dict) -> dict:
    """One trial with the candidate steer weights; returns its reward and a few metrics."""
    from envsuite.config import load_config
    from envsuite.policy import load_policy
    from envsuite.run import effective_contract
    from envsuite.scenarios import get_env, resolve_trial, trial_terrain
    from envsuite.sim import build_model, run_trial, Robot, apply_hw_limits
    from envsuite.steplog import StepRecorder
    from envsuite.suites import get_profile, CommandLimits
    from envsuite.metrics_v12 import point_metrics

    _set_theta(job["theta"], job["scale"])
    m = _W["model"]
    cfg = load_config(ASSETS_DIR)
    prof = get_profile(None)
    p = load_policy(_W["base_pt"], seed=job["seed"])
    contract, _ = effective_contract(p.contract, prof, None)
    env = get_env(job["env_id"])
    t0 = next(t for t in env.trials if t.name == job["trial"])
    trial = resolve_trial(env, t0, CommandLimits(vx_max=8.0).scale(), mrs=8.0)
    model = build_model(cfg, env, trial.payload, profile=prof, joint_names=contract.joint_names,
                        terrain=trial_terrain(env, trial))
    c_hw = apply_hw_limits(contract, prof)
    rec = StepRecorder(model, Robot(model, c_hw), c_hw)
    st = [torch.zeros(1, m.hidden_dim)]

    def act(obs_np):
        with torch.no_grad():
            a, _, st[0] = m.forward_step(torch.from_numpy(np.asarray(obs_np, dtype=np.float32).reshape(1, 600)), st[0])
        return a[0].numpy().astype(np.float64)

    p.act = act
    ts = (job["seed"] * 7919 + zlib.crc32(f"{job['env_id']}/{trial.name}".encode())) & 0x7FFFFFFF
    log = run_trial(model, env, trial, p, contract, rng_seed=ts, profile=prof, recorder=rec)
    s = log.steps
    pm = point_metrics(env, trial, log)
    # a real fall (tilt or termination); a lane exit is not a fall, it just loses the completion bonus
    fell = (not bool(pm.get("survival"))) and log.termination != "lane_exit"
    sat = max(_max_run(s["tau_ratio"][:, j] > 0.8) for j in range(16))
    pos = s["base_pos"]
    kind = job["kind"]
    if kind == "dash":
        x, y = pos[:, 0], pos[:, 1]
        done = log.termination == "completed"
        wz = s["true_ang_vel_b"][:, 2]
        wob = float(np.sqrt(np.mean(wz[len(wz) // 5:] ** 2)))  # yaw-rate rms while driving (command is 0)
        r = (min(float(x.max()), 100.0) / 100.0 + (1.0 if done else 0.0) - 0.5 * float(np.mean(np.abs(y))) / 2.5
             - 0.5 * wob)
        info = dict(x=float(x[-1]), y=float(y[-1]), term=log.termination, wob=wob)
    elif kind == "stairs":
        r = 1.0 + min(float(pos[:, 0].max() - pos[0, 0]), 6.0) / 6.0
        info = dict(x=float(pos[-1, 0]), term=log.termination)
    else:
        meas = s["measure"].astype(bool) if "measure" in s else np.ones(len(pos), bool)
        cmd = s["cmd"][meas, :3]
        v = s["true_lin_vel_b"][meas]
        w = s["true_ang_vel_b"][meas]
        e = np.mean(np.abs(v[:, 0] - cmd[:, 0]) + np.abs(v[:, 1] - cmd[:, 1]) + 0.5 * np.abs(w[:, 2] - cmd[:, 2])) if meas.any() else 2.0
        r = 1.0 - float(e)
        info = dict(err=float(e), term=log.termination)
    r -= 2.0 * fell + (0.5 if sat > 0.1 else 0.0)
    return dict(cid=job["cid"], r=float(r), fell=fell, sat=sat, kind=kind, env_id=job["env_id"], **info)


def input_scale(base_ckpt: str, traj_file: str) -> np.ndarray:
    """Std of the steer layer's inputs (s1, s2, current frame) on stored dashes, so ES steps are well scaled."""
    m = _make_model(base_ckpt)
    tr = torch.load(traj_file, map_location="cpu", weights_only=False)
    xs = []
    for t in [t for t in tr if "dash_standing" in t["tag"]][:12] + tr[:: max(1, len(tr) // 20)][:20]:
        o = torch.from_numpy(t["obs"]).unsqueeze(0)
        with torch.no_grad():
            feat, cur = m.encode_frames(o[0])
            gi = torch.cat([feat, cur], dim=-1)
            s1 = torch.zeros(1, m.integ_dim)
            s2 = torch.zeros(1, m.integ_dim)
            rows = []
            for k in range(gi.shape[0]):
                s1, s2 = m.integ.step(gi[k:k + 1], s1, s2)
                rows.append(torch.cat([s1, s2, cur[k:k + 1]], dim=-1))
        xs.append(torch.cat(rows).numpy())
    return np.maximum(np.concatenate(xs).std(0), 1e-3)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="runs/dagger/model_r4.pt")
    ap.add_argument("--base-pt", default="fast_aux/candidates/r4/final.pt")
    ap.add_argument("--scale-data", default="runs/dagger/trajs_r4.pt")
    ap.add_argument("--scale-file", default="", help="precomputed input scales (.npy) instead of --scale-data")
    ap.add_argument("--out", default="runs/es")
    ap.add_argument("--export", default="runs/candidates/es_best")
    ap.add_argument("--gens", type=int, default=20)
    ap.add_argument("--pairs", type=int, default=16, help="antithetic pairs per generation")
    ap.add_argument("--sigma", type=float, default=0.02, help="perturbation size, in units of each input's std")
    ap.add_argument("--lr", type=float, default=0.01)
    ap.add_argument("--l2", type=float, default=0.002)
    ap.add_argument("--n-dash", type=int, default=2, help="dashes of each kind (unloaded, loaded) per generation")
    ap.add_argument("--n-other", type=int, default=4, help="other scenarios per generation")
    ap.add_argument("--val-every", type=int, default=4)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--resume", default="", help="theta .npy to start from")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    t_start = time.time()
    scale = np.load(args.scale_file) if args.scale_file else input_scale(args.base, args.scale_data)
    np.save(out / "scale.npy", scale)
    n_in = scale.shape[0]
    dim = 8 * n_in + 8
    theta = np.load(args.resume) if args.resume else np.zeros(dim)
    print(f"[ES] tuning {dim} weights; inputs {n_in}; sigma {args.sigma}, lr {args.lr}, {args.pairs} pairs", flush=True)

    # Held-out validation: fixed seeds well away from the training seed range, never used for updates
    val_jobs = [dict(env_id=e, trial=t, kind="dash", seed=900000 + s) for (e, t) in DASH for s in range(6)]
    val_jobs += [dict(env_id=e, trial=t, kind=k, seed=900100 + i) for i, (e, t, k) in enumerate(OTHER)]

    rng = np.random.default_rng(12345)
    m_adam = np.zeros(dim)
    v_adam = np.zeros(dim)
    best = dict(score=-1e9, gen=-1)
    hist = []

    def run_jobs(ex, cands, scen):
        jobs = []
        for cid, th in enumerate(cands):
            for sc in scen:
                jobs.append(dict(sc, theta=th, scale=scale, cid=cid))
        res = list(ex.map(rollout, jobs, chunksize=1))
        return res

    def validate(ex, th, tag):
        res = run_jobs(ex, [th], val_jobs)
        d = [r for r in res if r["kind"] == "dash"]
        o = [r for r in res if r["kind"] != "dash"]
        ok = sum(r["term"] == "completed" for r in d)
        score = float(np.mean([r["r"] for r in res]))
        summ = dict(tag=tag, score=score, dash_ok=f"{ok}/{len(d)}", falls=sum(r["fell"] for r in res),
                    sat_fail=sum(r["sat"] > 0.1 for r in res),
                    track_err=float(np.mean([r["err"] for r in o if "err" in r])),
                    wobble=float(np.mean([r["wob"] for r in d])),
                    dash_x=[round(r["x"], 1) for r in d], dash_y=[round(r["y"], 2) for r in d])
        print(f"[VAL {tag}] {json.dumps(summ)}", flush=True)
        return summ

    with ProcessPoolExecutor(max_workers=args.workers, initializer=_init_worker, initargs=(args.base, args.base_pt)) as ex:
        v0 = validate(ex, theta, "start")
        best = dict(score=v0["score"], gen=0)
        np.save(out / "theta_best.npy", theta)
        for g in range(1, args.gens + 1):
            tg = time.time()
            seeds = rng.integers(0, 800000, size=64)
            scen = [dict(env_id=e, trial=t, kind="dash", seed=int(seeds[i * args.n_dash + j]))
                    for i, (e, t) in enumerate(DASH) for j in range(args.n_dash)]
            pick = rng.choice(len(OTHER), size=args.n_other, replace=False)
            scen += [dict(env_id=OTHER[k][0], trial=OTHER[k][1], kind=OTHER[k][2], seed=int(seeds[40 + i])) for i, k in enumerate(pick)]
            eps = rng.standard_normal((args.pairs, dim))
            cands = [theta + args.sigma * e for e in eps] + [theta - args.sigma * e for e in eps]
            res = run_jobs(ex, cands, scen)
            # Rank candidates WITHIN each scenario, then average: every scenario (e.g. the loaded dash) counts
            # equally, however wide or narrow its raw reward spread is.
            R = np.zeros((len(cands), len(scen)))
            for i, r in enumerate(res):
                R[r["cid"], i % len(scen)] = r["r"]
            R[:, :] -= (args.l2 * np.array([np.sum(c ** 2) for c in cands]))[:, None]
            F = R.sum(1)
            u = np.zeros(len(cands))
            for j in range(len(scen)):
                rk = np.empty(len(cands))
                rk[np.argsort(R[:, j], kind="stable")] = np.arange(len(cands))
                u += rk / (len(cands) - 1) - 0.5
            u /= len(scen)
            grad = ((u[: args.pairs] - u[args.pairs:])[:, None] * eps).sum(0) / (2 * args.pairs * args.sigma)
            m_adam = 0.9 * m_adam + 0.1 * grad
            v_adam = 0.999 * v_adam + 0.001 * grad ** 2
            theta = theta + args.lr * (m_adam / (1 - 0.9 ** g)) / (np.sqrt(v_adam / (1 - 0.999 ** g)) + 1e-8)
            dashes = [r for r in res if r["kind"] == "dash"]
            line = dict(gen=g, F_mean=round(float(F.mean()), 3), F_max=round(float(F.max()), 3),
                        dash_done=f"{sum(r['term'] == 'completed' for r in dashes)}/{len(dashes)}",
                        falls=int(sum(r["fell"] for r in res)), theta_norm=round(float(np.linalg.norm(theta)), 3),
                        sec=round(time.time() - tg, 1))
            print(f"[GEN] {json.dumps(line)}", flush=True)
            hist.append(line)
            np.save(out / f"theta_g{g:03d}.npy", theta)
            if g % args.val_every == 0 or g == args.gens:
                v = validate(ex, theta, f"g{g}")
                if v["score"] > best["score"] and v["falls"] <= v0["falls"]:
                    best = dict(score=v["score"], gen=g)
                    np.save(out / "theta_best.npy", theta)
                    print(f"[ES] new best at gen {g}: {v['score']:.3f}", flush=True)

    # export the best (by held-out validation) as one ordinary network
    from fast_aux.model import StudentPolicy, load_expanding
    from fast_aux.export_student import export_student
    th = np.load(out / "theta_best.npy")
    m = _make_model(args.base)
    m.train()
    w = th[: 8 * n_in].reshape(8, n_in) / scale[None, :]
    with torch.no_grad():
        m.steer.lin.weight.copy_(torch.from_numpy(w.astype(np.float32)))
        m.steer.lin.bias.copy_(torch.from_numpy(th[8 * n_in:].astype(np.float32)))
    ck = out / "model_es_best.pt"
    torch.save({"model": m.state_dict(), "es_gen": best["gen"]}, ck)
    export_student(str(ck), args.export)
    print(f"[ES] done in {(time.time() - t_start) / 60:.1f} min; best gen {best['gen']} exported to {args.export}", flush=True)


if __name__ == "__main__":
    main()
