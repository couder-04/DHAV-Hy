"""Fast 7-case bench_std HIL smoke proxy reporting falls, self-contacts, knee/roll/pitch collisions, dwell, mech hits, hip splay, stride & speed."""
import argparse, os, sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import numpy as np

BUNDLE = Path("/workspace/eval_bundle")
for p in (str(BUNDLE), str(BUNDLE / "official_bench_package"), str(BUNDLE / "diag")):
    if p not in sys.path:
        sys.path.insert(0, p)

# dhav1w.xml joint limits: hip [-0.8378, 0.8378], thigh [-1.7169, 2.5758], calf [-2.80, -0.86]
J_LO = np.array([-0.8378, -1.7169, -2.80, -1e9] * 4, dtype=np.float64)
J_HI = np.array([ 0.8378,  2.5758, -0.86,  1e9] * 4, dtype=np.float64)
LEG = [i for i in range(16) if i % 4 != 3]
HIP = [0, 4, 8, 12]
NAMES = [
    "FL_hip", "FL_thigh", "FL_calf", "FL_wheel",
    "FR_hip", "FR_thigh", "FR_calf", "FR_wheel",
    "RL_hip", "RL_thigh", "RL_calf", "RL_wheel",
    "RR_hip", "RR_thigh", "RR_calf", "RR_wheel",
]

def _stride_min_from_q(q: np.ndarray) -> float:
    # Planar ipsilateral wheel separation from dhav1w.xml (hip X +/-0.2235, thigh 0.25, calf-wheel 0.2209)
    hx, l1, l2 = 0.2235, 0.25, 0.2209
    mins = []
    for th_f, cf_f, th_r, cf_r in ((1, 2, 9, 10), (5, 6, 13, 14)):
        qtf, qcf, qtr, qcr = q[:, th_f], q[:, cf_f], q[:, th_r], q[:, cf_r]
        xf = hx - l1 * np.sin(qtf) - l2 * np.sin(qtf + qcf)
        zf = -l1 * np.cos(qtf) - l2 * np.cos(qtf + qcf)
        xr = -hx - l1 * np.sin(qtr) - l2 * np.sin(qtr + qcr)
        zr = -l1 * np.cos(qtr) - l2 * np.cos(qtr + qcr)
        mins.append(float(np.hypot(xf - xr, zf - zr).min()))
    return min(mins) if mins else 0.0

def _run_one(args):
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    import torch
    torch.set_num_threads(1)
    pol, dep, name, terrain, sched, dur, world, pushes = args
    tr_dir = Path(os.environ["SMOKE_TRACES"])
    os.environ["DIAG_OUT"] = str(tr_dir)
    import trace_engine
    job = {
        "policy": str(pol), "deploy": str(dep), "tag": name,
        "category": "smoke", "severity": "medium", "terrain": terrain,
        "cmd_sched": sched, "duration_s": float(dur), "world": world,
        "pushes": pushes or [], "checks": {}, "v0": 0.0, "plant": "p50",
    }
    r = trace_engine.run_scenario(job)
    tr = np.load(tr_dir / f"{name}.npz")
    t, lin, grav, xy, sat, sc, knee, q = tr["t"], tr["lin"], tr["grav"], tr["xy"], tr["sat"], tr["sc"], tr["knee"], tr["q"]
    max_dwell_ms, max_j = 0.0, ""
    for j in LEG:
        run_l = mx = 0
        for v in (sat[:, j] > 0.5):
            if v: run_l += 1; mx = max(mx, run_l)
            else: run_l = 0
        if mx * 20.0 > max_dwell_ms:
            max_dwell_ms, max_j = mx * 20.0, NAMES[j]
    # Mechanical stop proximity across all 12 leg joints (0.02 rad tolerance inside hard stop)
    hit_mask = ((q[:, LEG] <= J_LO[LEG] + 0.02) | (q[:, LEG] >= J_HI[LEG] - 0.02))
    mech_hit_pct = float(hit_mask.mean(axis=0).max() * 100.0) if len(q) else 0.0
    hip_splay_max = float(np.abs(q[:, HIP]).max()) if len(q) else 0.0
    stride_min_m = _stride_min_from_q(q) if len(q) else 0.0
    m = t >= 2.5 if (t >= 2.5).any() else np.ones(len(t), dtype=bool)
    vx_mean = float(lin[m, 0].mean()) if m.any() else 0.0
    vx_peak = float(lin[:, 0].max()) if len(lin) else 0.0
    lane_max = float(np.abs(xy[:, 1]).max()) if len(xy) else 0.0
    dist_x = float(xy[-1, 0]) if len(xy) else 0.0
    knee_min = float(knee.min()) if len(knee) else 0.0
    roll_max = float(np.degrees(np.max(np.abs(np.arctan2(grav[:, 1], -grav[:, 2]))))) if len(grav) else 0.0
    pitch_max = float(np.degrees(np.max(np.abs(np.arctan2(-grav[:, 0], np.hypot(grav[:, 1], -grav[:, 2])))))) if len(grav) else 0.0
    return {
        "name": name, "fell": bool(r.get("fell", False)),
        "sc": int(np.sum(sc > 0)), "knee_min": knee_min, "roll": roll_max, "pitch": pitch_max,
        "dwell_ms": int(round(max_dwell_ms)), "dwell_j": max_j,
        "mech_hit_pct": mech_hit_pct, "hip_splay_max": hip_splay_max, "stride_min_m": stride_min_m,
        "vx_mean": vx_mean, "vx_peak": vx_peak, "lane_m": lane_max, "dist_x": dist_x,
    }

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    ap.add_argument("--delay-ms", type=float, default=25.0)
    args = ap.parse_args()
    d = Path(args.dir)
    pol, dep = d / "final.pt", d / "deploy.yaml"
    tr_dir = d / "smoke_traces"
    tr_dir.mkdir(parents=True, exist_ok=True)
    os.environ["SMOKE_TRACES"] = str(tr_dir)
    w_base = {"wheel_wmax": 35.0, "cmd_delay_ms": args.delay_ms, "obs_noise_mult": 1.0, "seed": 7}
    jobs = [
        (pol, dep, "std_hold_5", "flat", [[0.0,0,0,0],[2.0,5.0,0,0]], 14.0, w_base, []),
        (pol, dep, "std_dash100", "flat", [[0.0,0,0,0],[2.0,10.0,0,0]], 16.0, w_base, []),
        (pol, dep, "std_dash100_steer", "flat", [[0.0,0,0,0],[2.0,10.0,0,0],[6.0,10.0,0,0.25],[8.0,10.0,0,-0.25],[10.0,10.0,0,0]], 16.0, w_base, []),
        (pol, dep, "std_regear_7", "flat", [[0.0,0,0,0],[2.0,7.0,0,0],[8.0,2.0,0,0],[12.0,7.0,0,0]], 18.0, w_base, []),
        (pol, dep, "std_hold_7", "flat", [[0.0,0,0,0],[2.0,7.0,0,0]], 14.0, w_base, []),
        (pol, dep, "std_push_5", "flat", [[0.0,0,0,0],[1.5,5.0,0,0]], 10.0, w_base, [{"t":4.5,"fx":0,"fy":250.0,"fz":0,"site":"FL","dur":0.1}]),
        (pol, dep, "std_rough_6", "uneven", [[0.0,0,0,0],[2.0,6.0,0,0]], 14.0, w_base, []),
    ]
    rows = []
    with ProcessPoolExecutor(max_workers=7) as ex:
        futs = [ex.submit(_run_one, j) for j in jobs]
        for f in as_completed(futs):
            rows.append(f.result())
    rows.sort(key=lambda r: [j[2] for j in jobs].index(r["name"]))
    print(f"=== SMOKE PROXY ({d.name}, delay={args.delay_ms:.0f}ms) ===")
    sc_tot = sum(r["sc"] > 0 for r in rows)
    fell_tot = sum(r["fell"] for r in rows)
    knee_low_tot = sum(r["knee_min"] < 0.12 for r in rows)
    dw_tot = sum(r["dwell_ms"] > 100 for r in rows)
    mech_tot = sum(r["mech_hit_pct"] > 0.0 for r in rows)
    splay_tot = sum(r["hip_splay_max"] > 0.15 for r in rows)
    stride_tot = sum(r["stride_min_m"] < 0.24 for r in rows)
    for r in rows:
        print(
            f"  {r['name']:18s} fell={str(r['fell']):5s} sc={r['sc']:3d} knee={r['knee_min']:.3f}m "
            f"mech={r['mech_hit_pct']:4.1f}% hip={r['hip_splay_max']:.3f} str={r['stride_min_m']:.3f}m "
            f"dwell={r['dwell_ms']:4d}ms({r['dwell_j']:8s}) v_m={r['vx_mean']:4.2f} v_pk={r['vx_peak']:4.2f} lane={r['lane_m']:4.2f}m x={r['dist_x']:5.1f}m"
        )
    print(
        f"TOTAL: fell={fell_tot}/7  sc_runs={sc_tot}/7  knee<0.12={knee_low_tot}/7  "
        f"mech>0={mech_tot}/7  hip>0.15={splay_tot}/7  stride<0.24={stride_tot}/7  dwell>100ms={dw_tot}/7"
    )

if __name__ == "__main__":
    main()
