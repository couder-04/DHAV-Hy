"""v3.0 Strict 2-Teacher Cylindrical-Wheel DAgger Collector (33-35 rad/s + B2 Push Fix).

Fixes all v27/v29 gaps:
  1. Strict 2-teacher (it060 + tm09_req36 ONLY) -> zero 3-teacher phase conflict.
  2. MC_medium & B2 push episodes set allow_fast_sprint=False so it060 owns 100% of rough/payload/push states!
  3. 24% dedicated B2 250N hip & brake pushes (RL/RR/com/FL/FR) under 32-36 rad/s (damp + vnl).
  4. 100% TRUE CYLINDRICAL WHEELS + dual 32-36 rad/s wheel randomization (50% damp / 50% vnl + 15% base_40).
  5. Organizers' flipped dyno curve + conservative braking (official, org_p50, org_p50_brk60, org_p85_brk60).
  6. 50/50 clean (0ms/0noise) vs realistic (10-30ms/1x-noise) sprints & turns for Isaac Sim parity.
  7. Zero-tolerance filter: discards ANY episode with fall OR self_contact > 0!
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from multiprocessing import get_context
from pathlib import Path

import numpy as np

PACK_DIR = Path(__file__).resolve().parent
MK9 = PACK_DIR.parent
INTER = MK9.parent

for p in (
    MK9 / "stage0",
    MK9 / "analysis",
    MK9 / "stage4",
    PACK_DIR,
):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from wheel_physics import sample_wheel_33_35  # noqa: E402

FAST_TEACHER = os.environ.get("FAST_TEACHER", str(MK9 / "combined" / "v22_sweep" / "tm09_req36.pt"))
STAB_TEACHER = os.environ.get("STAB_TEACHER", str(PACK_DIR / "teachers" / "mlp768_ppo_it060.pt"))
DEPLOY = os.environ.get("DAGGER_DEPLOY", str(MK9 / "release" / "combined_v1" / "deploy.yaml"))


def _sample_cmd(rng: np.random.Generator, m: str) -> tuple[tuple[float, float, float], float]:
    if m in ("stand", "stop"):
        return (0.0, 0.0, 0.0), float(rng.uniform(2.0, 4.0))
    if m == "cruise":
        return (float(rng.uniform(0.4, 4.5)), 0.0, 0.0), float(rng.uniform(2.5, 4.5))
    if m == "turn":
        wz = float(rng.choice([-1.0, 1.0]) * rng.uniform(0.5, 1.8))
        return (0.0, 0.0, wz), float(rng.uniform(2.5, 4.5))
    if m == "move_turn":
        v = float(rng.uniform(3.0, 5.0))
        wz = float(rng.choice([-1.0, 1.0]) * rng.uniform(0.5, 1.2))
        return (v, 0.0, wz), float(rng.uniform(2.5, 4.5))
    if m == "side":
        vy = float(rng.choice([-1.0, 1.0]) * rng.uniform(0.2, 1.2))
        return (0.0, vy, 0.0), float(rng.uniform(2.5, 4.0))
    if m == "reverse":
        return (float(-rng.uniform(0.3, 1.5)), 0.0, 0.0), float(rng.uniform(2.5, 4.0))
    v = float(rng.choice([5.5, 6.0, 7.0, 8.0, rng.uniform(5.2, 8.5)]))
    return (v, 0.0, 0.0), float(rng.uniform(4.0, 7.5))


def scenario(rng: np.random.Generator) -> dict:
    r = rng.random()
    seed = int(rng.integers(1_000_000_000))
    w_phys = sample_wheel_33_35(rng, lo=32.0, hi=36.0)
    if rng.random() < 0.15:
        w_phys = dict(wheel_v_nl=45.0, wheel_vnl_scale=1.0, wheel_b_w=0.03388889, wheel_w_max=40.0, wheel_mode="base")

    brake_profs = ["official", "org_p50", "org_p50_brk60", "org_p85_brk60"]

    # 1. 32% compound MC_medium worlds (100% it060 — allow_fast_sprint=False!)
    if r < 0.32:
        T = float(rng.uniform(14.0, 18.0))
        if rng.random() < 0.55:
            segs = [(0.0, 0.0, 0.0, 0.0), (1.8, float(rng.uniform(3.0, 5.0)), 0.0, 0.0)]
            if rng.random() < 0.45:
                segs.append((10.0, 0.0, 0.0, 0.0))
        else:
            segs = [(0.0, 0.0, 0.0, 0.0)]
            t = 1.8
            modes = ["stand", "cruise", "move_turn", "stop", "turn", "side", "reverse"]
            probs = np.array([0.14, 0.30, 0.16, 0.14, 0.12, 0.07, 0.07])
            while t < T:
                c, d = _sample_cmd(rng, modes[int(rng.choice(len(modes), p=probs))])
                segs.append((t, *c))
                t += d
        w = {
            "seed": seed,
            "mu": float(rng.uniform(0.40, 0.90)),
            "slope_deg": float(rng.uniform(-12.0, 12.0)),
            "side_deg": float(rng.uniform(-7.0, 7.0)) if rng.random() < 0.75 else 0.0,
            "c_r": float(rng.uniform(0.02, 0.12)),
            "jitter_ms": float(rng.uniform(0.0, 8.0)),
            "kp": float(rng.uniform(0.92, 1.08)),
            "kd": float(rng.uniform(0.92, 1.08)),
            "kt": float(rng.uniform(0.76, 1.02)),
            **w_phys,
        }
        if rng.random() < 0.75:
            w.update(obstacle_m=float(rng.uniform(0.015, 0.065)), obstacle_count=int(rng.integers(1, 7)))
        job: dict = dict(
            cmd=0.0, t=T, cmd_sched=segs, policy=STAB_TEACHER, deploy=DEPLOY, obs_noise=bool(rng.random() < 0.70),
            profile=str(rng.choice(brake_profs)),
            delay_ms=int(rng.integers(12, 31)) if rng.random() < 0.80 else 0, w=w, allow_fast_sprint=False,
        )
        if rng.random() < 0.85:
            job["payload"] = float(rng.uniform(2.0, 10.0))
        if rng.random() < 0.85:
            job.update(bumps=float(rng.uniform(0.015, 0.045)), bumps_x0=1.5)
        tp = float(rng.uniform(4.0, 9.0))
        site = str(rng.choice(["RL", "RR", "com", "FL", "FR"], p=[0.32, 0.32, 0.16, 0.10, 0.10]))
        job["pushes"] = [(tp, 0.0, float(rng.uniform(160.0, 255.0)) * float(rng.choice([-1.0, 1.0])), site, 0.1)]
        return job

    # 2. 24% dedicated B2 250N hip & brake pushes (100% it060 — targets v27's exact 2-4 remaining falls!)
    if r < 0.56:
        T = 15.0
        v = float(rng.uniform(3.5, 5.5))
        if rng.random() < 0.45:
            segs = [(0.0, 0.0, 0.0, 0.0), (1.8, v, 0.0, 0.0), (8.5, 0.0, 0.0, 0.0)]
            tp = float(rng.uniform(8.55, 9.8))
        else:
            segs = [(0.0, 0.0, 0.0, 0.0), (1.8, v, 0.0, 0.0)]
            tp = float(rng.uniform(5.0, 8.2))
        site = str(rng.choice(["RL", "RR", "com", "FL", "FR"], p=[0.35, 0.35, 0.14, 0.08, 0.08]))
        fy = float(rng.uniform(210.0, 275.0)) * float(rng.choice([-1.0, 1.0]))
        return dict(
            cmd=0.0, t=T, cmd_sched=segs, policy=STAB_TEACHER, deploy=DEPLOY, obs_noise=bool(rng.random() < 0.60),
            profile=str(rng.choice(brake_profs)), delay_ms=int(rng.choice([0, 0, 10, 15, 20, 25])),
            pushes=[(tp, 0.0, fy, site, 0.1)], allow_fast_sprint=False,
            w={"seed": seed, "mu": float(rng.uniform(0.45, 0.90)), "jitter_ms": float(rng.uniform(0.0, 5.0)) if rng.random() < 0.5 else 0.0, **w_phys},
        )

    # 3. 22% flat high-speed trot sprints & smooth transitions (50% clean 0ms/0noise, 50% realistic 10-30ms)
    if r < 0.78:
        T = 16.0
        v_hi = float(rng.choice([5.5, 6.0, 6.5, 7.0, 7.5, 8.0, 8.5, rng.uniform(5.2, 8.5)]))
        if rng.random() < 0.55:
            segs = [(0.0, 0.0, 0.0, 0.0), (1.4, v_hi, 0.0, 0.0), (11.5, 0.0, 0.0, 0.0)]
        else:
            segs = [(0.0, 0.0, 0.0, 0.0), (1.2, 4.0, 0.0, 0.0), (4.5, v_hi, 0.0, 0.0), (11.0, 3.2, 0.0, 0.0), (13.5, 0.0, 0.0, 0.0)]
        is_clean = rng.random() < 0.50
        return dict(
            cmd=0.0, t=T, cmd_sched=segs, policy=FAST_TEACHER, deploy=DEPLOY, obs_noise=(not is_clean),
            profile="official" if is_clean else str(rng.choice(brake_profs)),
            delay_ms=0 if is_clean else int(rng.choice([10, 15, 20, 25, 30])), allow_fast_sprint=True,
            w={"seed": seed, "mu": 0.80 if is_clean else float(rng.uniform(0.45, 1.05)), "jitter_ms": 0.0 if is_clean else float(rng.uniform(0.0, 5.0)), **w_phys},
        )

    # 4. 14% B6 yaw turns & spin-in-place
    if r < 0.92:
        T = 14.0
        mu = float(rng.choice([0.4, 0.8, 1.2, rng.uniform(0.4, 1.2)]))
        if rng.random() < 0.50:
            v = float(rng.uniform(3.2, 5.0))
            wz = float(rng.choice([-1.0, 1.0]) * rng.uniform(0.6, 1.2))
            segs = [(0.0, 0.0, 0.0, 0.0), (1.2, v, 0.0, 0.0), (4.0, v, 0.0, wz), (9.0, v, 0.0, -wz)]
        else:
            wz = float(rng.choice([-1.0, 1.0]) * rng.uniform(0.7, 1.6))
            segs = [(0.0, 0.0, 0.0, 0.0), (1.2, 0.0, 0.0, wz), (7.0, 0.0, 0.0, -wz), (11.5, 0.0, 0.0, 0.0)]
        is_clean = rng.random() < 0.45
        return dict(
            cmd=0.0, t=T, cmd_sched=segs, policy=FAST_TEACHER, deploy=DEPLOY, obs_noise=(not is_clean),
            profile="official" if is_clean else str(rng.choice(brake_profs)),
            delay_ms=0 if is_clean else int(rng.choice([10, 20, 25])), allow_fast_sprint=False,
            w={"seed": seed, "mu": mu, "jitter_ms": 0.0 if is_clean else float(rng.uniform(0.0, 5.0)), **w_phys},
        )

    # 5. 8% steep +-25 deg ramps & downhill-side
    T = 16.0
    slope = float(rng.choice([-25.0, -20.0, 25.0, 20.0, -15.0]))
    side = float(rng.choice([-8.0, 8.0])) if slope == -15.0 else 0.0
    segs = [(0.0, 0.0, 0.0, 0.0), (2.0, float(rng.uniform(0.5, 2.5)), 0.0, 0.0), (9.0, 0.0, 0.0, 0.0)]
    return dict(
        cmd=0.0, t=T, cmd_sched=segs, policy=FAST_TEACHER, deploy=DEPLOY, obs_noise=True,
        profile=str(rng.choice(brake_profs)), delay_ms=int(rng.choice([0, 10, 20])), allow_fast_sprint=False,
        w={"seed": seed, "mu": float(rng.uniform(0.75, 1.0)), "slope_deg": slope, "side_deg": side, **w_phys},
    )


def worker(arg: tuple) -> dict:
    i, out, student, beta, seed = arg
    import wv_eval as V
    from dual_teacher import DualTeacherV30

    rng = np.random.default_rng(seed * 100000 + i)
    sc = scenario(rng)
    allow_fast = bool(sc.pop("allow_fast_sprint", True))
    w = sc.get("w") or {}
    b_w = float(w.get("wheel_b_w", 0.03388889))
    vnl_scale = float(w.get("wheel_vnl_scale", 1.0))

    orig_build = V.build

    def patched_build(sc_in):
        m = orig_build(sc_in)
        for leg in V.LEGS:
            jid = m.joint(f"{leg}_wheel_joint").id
            m.dof_damping[m.jnt_dofadr[jid]] = b_w
        return m

    orig_safe_load = V.yaml.safe_load

    def patched_yaml_load(stream):
        dp = orig_safe_load(stream)
        if isinstance(dp, dict) and "actuator" in dp and "velocity_limit" in dp["actuator"]:
            vl = list(dp["actuator"]["velocity_limit"])
            for c in (3, 7, 11, 15):
                vl[c] = float(vl[c]) * vnl_scale
            dp["actuator"]["velocity_limit"] = vl
        return dp

    V.build = patched_build
    V.yaml.safe_load = patched_yaml_load
    try:
        pol = DualTeacherV30(
            FAST_TEACHER,
            STAB_TEACHER,
            student,
            beta=beta,
            allow_fast_sprint=allow_fast,
            seed=seed * 100000 + i + 1,
        )
        sc["tag"] = f"v30_{seed}_{i}"
        sc["policy_obj"] = pol
        res = V.rollout(sc)
    finally:
        V.build = orig_build
        V.yaml.safe_load = orig_safe_load

    sc_hits = int(res.get("self_steps", 0))
    fell = bool(res["fell"])
    if fell or sc_hits > 0:
        return dict(i=i, kept=False, fell=fell, sc=sc_hits, steps=0)

    obs = np.asarray(pol.obs, dtype=np.float16)
    act = np.asarray(pol.act, dtype=np.float32)
    drv = np.asarray(pol.drv, dtype=np.uint8)
    np.savez_compressed(Path(out) / f"ep_{i:05d}.npz", obs=obs, act=act, drv=drv)
    return dict(i=i, kept=True, fell=False, sc=0, steps=len(obs))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("n", type=int)
    ap.add_argument("beta", type=float)
    ap.add_argument("seed", type=int)
    ap.add_argument("workers", type=int)
    ap.add_argument("--student", default=None)
    a = ap.parse_args()

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    jobs = [(i, str(out), a.student, a.beta, a.seed) for i in range(a.n)]
    with get_context("spawn").Pool(a.workers) as pool:
        rows = pool.map(worker, jobs, chunksize=1)

    kept = sum(r["kept"] for r in rows)
    falls = sum(r["fell"] for r in rows)
    scs = sum(r["sc"] > 0 for r in rows)
    steps = sum(r["steps"] for r in rows)
    print(f"[collect_v30] {out}: kept={kept}/{a.n} (falls={falls}, sc={scs}), total_steps={steps}", flush=True)
    (out / "summary.json").write_text(json.dumps(dict(kept=kept, total=a.n, falls=falls, sc=scs, steps=steps), indent=2))


if __name__ == "__main__":
    main()
