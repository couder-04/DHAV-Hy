"""Per-mode yaw-rate aliasing bias: mean(true yaw rate) - mean(supervisor sampled Euler yaw rate) in steady straight MID/HIGH. DEV."""
import hashlib, io, os, sys, json
from concurrent.futures import ProcessPoolExecutor
from contextlib import redirect_stdout
from pathlib import Path
import numpy as np
sys.path.insert(0, "./work/probe/reference/diag")
MEDIUM_HW = dict(cmd_delay_ms=20.0, leg_kt=0.85, leg_vnl=0.92, brake_k=0.75, wheel_kt=0.90, obs_noise_mult=1.0, gyro_bias=0.02)
OUT = Path(sys.argv[3]); IDEAL = sys.argv[4]
def one(job):
    import trace_engine as te
    pol, dep, w, v, wn = job
    tag = f"al_w{int(w)}_v{v:g}_{wn}"; tdir = OUT / "traces"; tdir.mkdir(parents=True, exist_ok=True); os.environ["DIAG_OUT"] = str(tdir)
    world = dict(MEDIUM_HW) if wn == "med" else {}
    world.update({"B0": dict(gyro_bias=0.0), "N0": dict(gyro_bias=0.0, obs_noise_mult=0.0)}.get(IDEAL, {}))
    world.update(wheel_wmax=float(w), seed=int(hashlib.md5(tag.encode()).hexdigest()[:6], 16))
    spec = dict(policy=pol, deploy=dep, tag=tag, category="drift", severity="medium", terrain="flat",
                cmd_sched=[[0, 0, 0, 0], [1.0, v, 0, 0]], duration_s=30.0, checks={}, plant="p50", world=world, pushes=[])
    with redirect_stdout(io.StringIO()):
        te.run_scenario(spec)
    tr = np.load(tdir / f"{tag}.npz"); keys = list(tr["router_keys"]); R = tr["router"]
    mode, xf = R[:, keys.index("mode")], R[:, keys.index("xf_w")]
    t = tr["t"]; dt = 0.02; yaw = np.unwrap(tr["yaw"]); g = tr["grav"].astype(float); wv = tr["ang"].astype(float)
    est = -(wv[:, 1] * g[:, 1] + wv[:, 2] * g[:, 2]) / np.maximum(0.25, g[:, 1] ** 2 + g[:, 2] ** 2)
    true = np.gradient(yaw, dt)
    res = {}
    for m in (1, 2):
        sel = (mode == m) & (xf >= 1.0) & (t > 3.0)
        # require 1 s continuous in mode before counting
        run = np.zeros(len(t)); c = 0
        for i in range(len(t)):
            c = c + 1 if ((mode[i] == m) and xf[i] >= 1.0) else 0; run[i] = c
        sel &= run > 50
        if sel.sum() > 100:
            res[m] = dict(n=int(sel.sum()), bias=float(true[sel].mean() - est[sel].mean()), true=float(true[sel].mean()), est=float(est[sel].mean()))
    os.remove(tdir / f"{tag}.npz")
    return tag, res
if __name__ == "__main__":
    pol, dep = sys.argv[1], sys.argv[2]
    jobs = [(pol, dep, w, v, wn) for w in (33, 35) for v in (4, 5.5, 7, 9, 11) for wn in ("nom", "med")]
    with ProcessPoolExecutor(int(sys.argv[5]) if len(sys.argv) > 5 else 10) as ex:
        rows = list(ex.map(one, jobs))
    json.dump(rows, open(OUT / "alias.json", "w"), indent=1)
    agg = {1: [], 2: []}
    for tag, res in rows:
        print(tag, {m: (r["n"], round(r["bias"], 4)) for m, r in res.items()})
        for m, r in res.items(): agg[m].append((r["n"], r["bias"]))
    for m, a in agg.items():
        if a:
            n = np.array([x[0] for x in a]); b = np.array([x[1] for x in a])
            print(f"mode {m}: cells {len(a)} weighted bias {np.sum(n*b)/n.sum():+.4f} rad/s  median {np.median(b):+.4f}  min {b.min():+.4f} max {b.max():+.4f}")
