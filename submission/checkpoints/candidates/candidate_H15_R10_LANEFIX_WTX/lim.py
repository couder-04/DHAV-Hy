"""Per-joint limit hits for a 100 m dash (DEV, organiser MuJoCo engine): fraction of policy ticks within 1 deg of the position
limit, at torque saturation (engine 'sat'), |dq| >= 95% of velocity limit, and longest continuous stay at the position stop."""
import hashlib, io, os, sys, json
from concurrent.futures import ProcessPoolExecutor
from contextlib import redirect_stdout
from pathlib import Path
import numpy as np
sys.path.insert(0, "./work/probe/reference/diag")
MEDIUM_HW = dict(cmd_delay_ms=20.0, leg_kt=0.85, leg_vnl=0.92, brake_k=0.75, wheel_kt=0.90, obs_noise_mult=1.0, gyro_bias=0.02)
LO = np.array([-0.8378, -1.7169, -2.8, -1e9] * 4); HI = np.array([0.8378, 2.5758, -0.86, 1e9] * 4)
VL = np.array([19.0315, 19.0315, 9.51575, 45.0] * 4)
def one(job):
    import trace_engine as te
    name, pol, dep, w, v, wn = job
    tag = f"lim_{name}_w{int(w)}_v{v:g}_{wn}"; tdir = Path("./work/ultra/eval3/LIM/traces"); tdir.mkdir(parents=True, exist_ok=True); os.environ["DIAG_OUT"] = str(tdir)
    world = dict(MEDIUM_HW) if wn == "med" else {}
    world.update(wheel_wmax=float(w), seed=int(hashlib.md5(tag.encode()).hexdigest()[:6], 16))
    spec = dict(policy=pol, deploy=dep, tag=tag, category="dash", severity="medium", terrain="flat",
                cmd_sched=[[0, 0, 0, 0], [1.0, v, 0, 0]], duration_s=26.0, checks={}, plant="p50", world=world, pushes=[])
    with redirect_stdout(io.StringIO()):
        row = te.run_scenario(spec)
    tr = np.load(tdir / f"{tag}.npz"); t = tr["t"]; xy = tr["xy"] - tr["xy"][0]
    hit = np.nonzero(xy[:, 0] >= 100.0)[0]; i1 = int(hit[0]) if len(hit) else len(t)
    sel = slice(int(1.5 / 0.02), i1)
    q, dq, sat = tr["q"][sel], tr["dq"][sel], tr["sat"][sel]
    tol = np.radians(1.0)
    at_lo = q <= LO + tol; at_hi = q >= HI - tol; at = at_lo | at_hi
    run = []
    for j in range(16):
        m = at[:, j]; best = c = 0
        for x in m:
            c = c + 1 if x else 0; best = max(best, c)
        run.append(best)
    os.remove(tdir / f"{tag}.npz")
    return dict(tag=tag, t100=float(t[i1] - 1.0) if len(hit) else None, n=int(q.shape[0]), at_lim=at.mean(0).tolist(), at_hi=at_hi.mean(0).tolist(),
                longest_ticks=run, sat=sat.mean(0).tolist(), vel=(np.abs(dq) >= 0.95 * VL).mean(0).tolist())
if __name__ == "__main__":
    P = {"R9": "./work/ultra/h13/XC50_D11", "KXB_R6": "./work/ultra/sup_test/KXB_R6_WTX"}
    jobs = [(n, f"{p}/final.pt", f"{p}/deploy.yaml", w, v, wn) for n, p in P.items() for (w, wn) in ((33, "nom"), (35, "nom"), (33, "med"), (35, "med")) for v in (11.0, 7.0)]
    with ProcessPoolExecutor(8) as ex:
        rows = list(ex.map(one, jobs))
    json.dump(rows, open("./work/ultra/eval3/LIM/lim.json", "w"), indent=1)
    J = [f"{l}_{k}" for l in ("FL", "FR", "RL", "RR") for k in ("hip", "thigh", "calf", "wheel")]
    for r in rows:
        pos = " ".join(f"{J[j]}:{100*r['at_lim'][j]:.1f}%/{r['longest_ticks'][j]}" for j in range(16) if r['at_lim'][j] > 0.0005)
        sat = " ".join(f"{J[j]}:{100*r['sat'][j]:.0f}%" for j in range(16) if r['sat'][j] > 0.02)
        vel = " ".join(f"{J[j]}:{100*r['vel'][j]:.1f}%" for j in range(16) if r['vel'][j] > 0.005)
        print(f"{r['tag']:28s} t100 {r['t100']}\n   POS(at stop % of ticks / longest run ticks): {pos or 'none'}\n   TORQUE sat: {sat or 'none'}\n   VEL>=95%: {vel or 'none'}")
