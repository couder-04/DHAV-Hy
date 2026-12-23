"""Drift probe (DEV, organiser engine, p50): straight 100 m with wz=0 and vy=0 -> lateral offset and heading error at
x=100 m; plus 30 s standstill (cmd 0) -> creep distance and heading drift. wheel_wmax 33/35 only."""
from __future__ import annotations
import argparse, hashlib, io, json, os, sys
from concurrent.futures import ProcessPoolExecutor
from contextlib import redirect_stdout
from pathlib import Path
import numpy as np
sys.path.insert(0, "./work/probe/reference/diag")
MEDIUM_HW = dict(cmd_delay_ms=20.0, leg_kt=0.85, leg_vnl=0.92, brake_k=0.75, wheel_kt=0.90, obs_noise_mult=1.0, gyro_bias=0.02)

def run_one(job):
    import trace_engine as te
    out_dir, policy, deploy, w, v, wn = job
    tag = f"drift_w{int(w)}_v{v:g}_{wn}"
    traces = Path(out_dir) / "traces"; traces.mkdir(parents=True, exist_ok=True); os.environ["DIAG_OUT"] = str(traces)
    world = dict(MEDIUM_HW) if wn == "med" else {}
    world.update({"B0": dict(gyro_bias=0.0), "N0": dict(gyro_bias=0.0, obs_noise_mult=0.0)}.get(os.environ.get("DRIFT_IDEAL", ""), {}))
    world.update(wheel_wmax=float(w), seed=int(hashlib.md5(tag.encode()).hexdigest()[:6], 16))
    dur = 30.0 if v == 0 else 60.0
    spec = dict(policy=policy, deploy=deploy, tag=tag, category="drift", severity="medium", terrain="flat",
                cmd_sched=[[0, 0, 0, 0], [1.0, v, 0, 0]], duration_s=dur, checks={}, plant="p50", world=world, pushes=[])
    with redirect_stdout(io.StringIO()):
        row = te.run_scenario(spec)
    with np.load(traces / f"{tag}.npz") as tr:
        t, xy, yaw = tr["t"], tr["xy"] - tr["xy"][0], np.unwrap(tr["yaw"]); yaw = yaw - yaw[0]
        if v == 0:
            on = t >= 2.0
            out = dict(creep_m=float(np.abs(tr["lin"][on, 0]).sum() * float(np.median(np.diff(t)))),
                       disp_m=float(np.hypot(*(xy[-1] - xy[np.argmax(on)]))), yaw_drift_deg=float(np.degrees(yaw[-1] - yaw[np.argmax(on)])))
        else:
            hit = np.nonzero(xy[:, 0] >= 100.0)[0]; i = int(hit[0]) if len(hit) else len(t) - 1
            out = dict(x_m=float(xy[i, 0]), y_at100_m=float(xy[i, 1]), ymax_m=float(np.abs(xy[:i + 1, 1]).max()),
                       yaw_at100_deg=float(np.degrees(yaw[i])), yawmax_deg=float(np.degrees(np.abs(yaw[:i + 1]).max())),
                       t100=float(t[i] - 1.0) if len(hit) else float("nan"))
    os.remove(traces / f"{tag}.npz")
    return dict(tag=tag, w=w, v=v, world=wn, fell=bool(row["fell"]), sc=int(row["self_contact_steps"]), **out)

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--policy", required=True); ap.add_argument("--deploy", required=True)
    ap.add_argument("--out", required=True); ap.add_argument("--workers", type=int, default=20); a = ap.parse_args()
    jobs = [(a.out, a.policy, a.deploy, w, v, wn) for w in (33.0, 35.0) for v in (0.0, 2.0, 4.0, 7.0, 11.0) for wn in ("nom", "med")]
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        rows = list(pool.map(run_one, jobs))
    sha = hashlib.sha256(Path(a.policy).read_bytes()).hexdigest()[:16]
    Path(a.out).mkdir(parents=True, exist_ok=True)
    Path(a.out, "drift.json").write_text(json.dumps({"policy_sha256": sha, "rows": rows}, indent=1))
    for r in rows:
        if r["v"] == 0:
            print(f"{r['tag']:20s} creep={r['creep_m']:.3f}m disp={r['disp_m']:.3f}m yaw_drift={r['yaw_drift_deg']:+.2f}deg fell={r['fell']} sc={r['sc']}")
        else:
            print(f"{r['tag']:20s} t100={r['t100']:6.2f} y@100={r['y_at100_m']:+.2f}m max|y|={r['ymax_m']:.2f} yaw@100={r['yaw_at100_deg']:+.1f}deg max|yaw|={r['yawmax_deg']:.1f} fell={r['fell']} sc={r['sc']}")

if __name__ == "__main__":
    main()
