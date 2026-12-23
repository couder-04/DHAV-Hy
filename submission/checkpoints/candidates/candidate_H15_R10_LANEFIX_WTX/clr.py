"""MuJoCo cross-check of the Isaac findings: 100 m dash, wheel 33/35, nom/med -> geometric min clearance (cross-leg incl.
FL-RL wheel), self-contact steps, lane (max |y|), t100. DEV, organiser engine."""
import hashlib, io, os, sys, json
from concurrent.futures import ProcessPoolExecutor
from contextlib import redirect_stdout
from pathlib import Path
import numpy as np
sys.path.insert(0, "./work/probe/reference/diag")
MEDIUM_HW = dict(cmd_delay_ms=20.0, leg_kt=0.85, leg_vnl=0.92, brake_k=0.75, wheel_kt=0.90, obs_noise_mult=1.0, gyro_bias=0.02)
OUT = Path(sys.argv[1])
def one(job):
    import trace_engine as te
    name, pol, dep, w, v, wn, sd = job
    tag = f"clr_{name}_w{int(w)}_v{v:g}_{wn}_s{sd}"; tdir = OUT / "traces"; tdir.mkdir(parents=True, exist_ok=True); os.environ["DIAG_OUT"] = str(tdir)
    world = dict(MEDIUM_HW) if wn == "med" else {}
    world.update(wheel_wmax=float(w), seed=int(hashlib.md5(f"w{w}v{v}{wn}{sd}".encode()).hexdigest()[:6], 16))
    spec = dict(policy=pol, deploy=dep, tag=tag, category="dash", severity="medium", terrain="flat",
                cmd_sched=[[0, 0, 0, 0], [1.0, v, 0, 0]], duration_s=32.0, checks={}, plant="p50", world=world, pushes=[])
    with redirect_stdout(io.StringIO()):
        row = te.run_scenario(spec)
    tr = np.load(tdir / f"{tag}.npz"); xy = tr["xy"] - tr["xy"][0]; t = tr["t"]
    hit = np.nonzero(xy[:, 0] >= 100.0)[0]; i = int(hit[0]) if len(hit) else len(t) - 1
    os.remove(tdir / f"{tag}.npz")
    return dict(name=name, tag=tag, t100=float(t[i] - 1.0) if len(hit) else None, ymax=float(np.abs(xy[:i + 1, 1]).max()), y100=float(xy[i, 1]),
                clr=row.get("min_clearance_m"), sc=int(row["self_contact_steps"]), pairs=row.get("self_pairs"), fell=bool(row["fell"]))
if __name__ == "__main__":
    P = {"R9": "./work/ultra/h13/XC50_D11", "KXB_R6": "./work/ultra/sup_test/KXB_R6_WTX"}
    jobs = [(n, f"{p}/final.pt", f"{p}/deploy.yaml", w, v, wn, sd) for n, p in P.items() for w in (33, 35) for v in (11.0,) for wn in ("nom", "med") for sd in (0, 1)]
    with ProcessPoolExecutor(int(sys.argv[2])) as ex:
        rows = list(ex.map(one, jobs))
    json.dump(rows, open(OUT / "clr.json", "w"), indent=1)
    for r in rows:
        print(f"{r['tag']:34s} t100 {r['t100']} max|y| {r['ymax']:.2f} y100 {r['y100']:+.2f} clr {r['clr']} sc {r['sc']} fell {r['fell']} pairs {r['pairs']}")
