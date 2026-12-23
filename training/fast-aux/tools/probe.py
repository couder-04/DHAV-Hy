#!/usr/bin/env python
"""Run selected trials of one benchmark scenario in parallel, using the benchmark's own simulator code.

Much faster than the full suite while iterating. Each trial gets a fresh policy, so results can differ
slightly from a full run if the policy does not reset itself between trials.

  probe.py <policy dir> <scenario> [--trials a,b] [--seeds 0,1,2] [--mrs 4.0] [--save dir]
  probe.py <policy dir> custom --sched "1:0,0,0;6:8,0,0;3:8,0,0.5" (flat ground, duration:vx,vy,wz per segment)
  add --ground 0.8,0.02,0.01 to a custom run for other (sliding, torsional, rolling) ground friction.
  The benchmark plane uses condim 3, which silently ignores rolling friction, so this sets condim 6 on the plane.
"""
import argparse, os, sys, zlib
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_k, "1")
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fast_aux.paths import SUITE_REPO  # noqa: E402
sys.path.insert(0, str(SUITE_REPO))

JN = [f"{l}_{p}" for l in ("FL", "FR", "RL", "RR") for p in ("hip", "thigh", "calf", "wheel")]


def one(a):
    pol, env_id, name, seed, assets, mrs, save, sched, ground = a
    import torch
    torch.set_num_threads(1)
    from envsuite.config import load_config
    from envsuite.policy import load_policy
    from envsuite.run import effective_contract
    from envsuite.scenarios import get_env, resolve_trial, trial_terrain
    from envsuite.sim import build_model, run_trial, Robot, apply_hw_limits
    from envsuite.steplog import StepRecorder
    from envsuite.suites import get_profile, CommandLimits
    from envsuite.metrics_v12 import point_metrics
    cfg = load_config(assets)
    prof = get_profile(None)
    p = load_policy(str(Path(pol) / "final.pt"), seed=seed)
    contract, _ = effective_contract(p.contract, prof, None)
    if sched:
        from envsuite.scenarios import Segment, Trial
        env_id = "cmd_sweep_flat"
        env = get_env(env_id)
        segs = []
        for part in sched.split(";"):
            dur, c = part.split(":")
            vx, vy, wz = (float(v) for v in c.split(","))
            segs.append(Segment(float(dur), vx=vx, vy=vy, wz=wz, settle=0.0, label="s"))
        kw = {}
        if ground:
            from envsuite.terrain import Terrain
            kw["terrain"] = Terrain(plane_friction=tuple(float(v) for v in ground.split(",")))
        t0 = Trial(name, segs, meta={"cmd": [0.0, 0.0, 0.0]}, **kw)
    else:
        env = get_env(env_id)
        t0 = next(t for t in env.trials if t.name == name)
    lim = CommandLimits(vx_max=8.0)
    trial = resolve_trial(env, t0, lim.scale(), mrs=mrs)
    model = build_model(cfg, env, trial.payload, profile=prof, joint_names=contract.joint_names,
                        terrain=trial_terrain(env, trial))
    if sched and ground:
        import mujoco
        model.geom_condim[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "terrain_plane")] = 6
    c_hw = apply_hw_limits(contract, prof)
    rec = StepRecorder(model, Robot(model, c_hw), c_hw)
    ts = (seed * 7919 + zlib.crc32(f"{env_id}/{trial.name}".encode())) & 0x7FFFFFFF
    log = run_trial(model, env, trial, p, contract, rng_seed=ts, profile=prof, recorder=rec)
    s = log.steps
    pm = point_metrics(env, trial, log)
    ratio = s["tau_ratio"]
    runs = []
    for j in range(16):
        r = b = 0
        for v in ratio[:, j] > 0.8:
            r = r + 1 if v else 0
            b = max(b, r)
        runs.append(b * 0.02)
    jw = int(np.argmax(runs))
    row = dict(trial=name, seed=seed, term=log.termination, surv=pm.get("survival"), x=float(s["base_pos"][-1, 0]),
               y=float(s["base_pos"][-1, 1]), t=len(s["t"]) * 0.02, tilt=pm.get("peak_tilt_deg"), vx=pm.get("mean_vx_mps"),
               vy=pm.get("mean_vy_mps"), wz=pm.get("mean_wz_rads"), sat=pm.get("sat80_max_run_s"), satj=JN[jw],
               ok=bool(pm.get("sat80_gate_ok")), selfc=float(pm.get("self_collision_s") or 0.0),
               trunk=bool(pm.get("trunk_contact")), dash=(log.dash or {}).get("t_cross_s"),
               peakf=float(np.max(np.linalg.norm(s["wheel_contact_force"], axis=2))))
    if save:
        Path(save).mkdir(parents=True, exist_ok=True)
        keep = {k: v for k, v in s.items() if isinstance(v, np.ndarray) and k in (
            "t", "cmd", "base_pos", "true_rpy", "true_lin_vel_b", "true_ang_vel_b", "true_q", "true_dq", "action_target",
            "tau", "tau_ratio", "wheel_speed", "wheel_contact", "wheel_contact_force", "support_margin", "action_raw",
            "height_above_ground", "trunk_contact", "self_collision", "obs_ang_vel_b")}
        np.savez_compressed(Path(save) / f"{a[1]}__{name}__s{seed}.npz", **keep)
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("policy"); ap.add_argument("scenario")
    ap.add_argument("--trials", default=""); ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--mrs", type=float, default=4.0); ap.add_argument("--save", default="")
    ap.add_argument("--workers", type=int, default=14); ap.add_argument("--sched", default=""); ap.add_argument("--ground", default="")
    ap.add_argument("--assets", default=os.environ.get("ASSETS", ""))
    a = ap.parse_args()
    if not a.assets:  # the robot assets folder is the parent of the first xmls folder in the official repo
        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
        from fast_aux.paths import assets_dir
        a.assets = assets_dir()
    from envsuite.scenarios import get_env
    if a.sched:
        names = ["custom"]
    else:
        names = [t.name for t in get_env(a.scenario).trials]
    if a.trials:
        want = a.trials.split(",")
        names = [n for n in names if any(w in n for w in want)]
    jobs = [(a.policy, a.scenario, n, int(s), a.assets, a.mrs, a.save, a.sched, a.ground) for n in names for s in a.seeds.split(",")]
    with ProcessPoolExecutor(a.workers) as ex:
        rows = list(ex.map(one, jobs))
    print(f"{'trial':26s}{'s':>2s} {'term':12s}{'x':>7s}{'y':>6s}{'t':>6s}{'tilt':>6s}{'vx':>6s}{'sat80':>6s} {'joint':9s}{'self':>5s}{'peakN':>6s}{'dash':>7s}")
    bad = 0
    for r in rows:
        fail = (r["surv"] != 1) or (not r["ok"]) or r["selfc"] > 0 or r["trunk"]
        bad += fail
        fmt = lambda v, f: ("-" if v is None else format(v, f))
        print(f"{r['trial'][:25]:26s}{r['seed']:>2d} {r['term'][:11]:12s}{r['x']:7.2f}{r['y']:6.2f}{r['t']:6.2f}{fmt(r['tilt'],'6.1f')}{fmt(r['vx'],'6.2f')}{fmt(r['sat'],'6.2f')} {r['satj']:9s}{r['selfc']:5.2f}{r['peakf']:6.0f}{fmt(r['dash'],'7.2f')}{'  FAIL' if fail else ''}")
    print(f"failing runs: {bad} of {len(rows)}")


if __name__ == "__main__":
    main()
