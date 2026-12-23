#!/usr/bin/env python3
"""Measure a standing-start launch in standalone MuJoCo, and what it costs afterwards.

    python scripts/launch_eval.py <policy.pt> --out DIR [--cmd 3.5] [--dash] [--procs 4]

Each scenario: settle at zero command, step to the command at t = 1 s, run on for 7 s.
Everything is timed from the go signal, on the whole-robot COM. A launch only counts
if the robot is still upright and self-contact free when the run ends.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
DT = 0.02
LEVELS = (1.0, 2.0, 2.5, 2.8, 3.0)
FLAT = ROOT / "xterra_loco/mjlab/assets/dhav1w/xmls/scene_flat.xml"
UNEVEN = ROOT / "xterra_loco/mjlab/assets/dhav1w/xmls/scene_uneven.xml"
GO = 1.0

SCENARIOS = {
    "nominal":       dict(),
    "10kg_z10":      dict(payload=10.0, z=0.10),
    "10kg_z14":      dict(payload=10.0, z=0.14),
    "grip_0.5":      dict(mu=0.5),
    "grip_1.0":      dict(mu=1.0),
    "push_left":     dict(push=250.0, sign=1.0),
    "push_right":    dict(push=250.0, sign=-1.0),
    "uneven":        dict(scene=UNEVEN),
    "go_at_spawn":   dict(go=0.0),
    "armed":         dict(go=1.8, arm=1.0),
}


def rollout(policy: Path, s: dict, cmd: float, seconds: float, trace: Path) -> np.ndarray:
    go = s.get("go", GO)
    a = [sys.executable, str(ROOT / "scripts/sim2sim_mujoco_dhav1w.py"), "--model", str(s.get("scene", FLAT)),
         "--policy", str(policy), "--cmd-vel", str(cmd), "0", "0", "--duration", str(seconds + go),
         "--go-at", str(go), "--trace-out", str(trace)]
    if s.get("arm"):
        a += ["--arm-at", str(s["arm"])]
    if s.get("payload"):
        a += ["--payload-kg", str(s["payload"]), "--payload-com-z", str(s.get("z", 0.10))]
    if s.get("mu"):
        a += ["--wheel-friction", str(s["mu"])]
    if s.get("push"):
        a += ["--push-force-n", str(s["push"]), "--push-dir", "0", str(s["sign"]), "0",
              "--push-start-s", str(go + 0.3), "--push-dur-s", "0.1"]
    r = subprocess.run(a, capture_output=True, text=True, timeout=1800,
                       env={**os.environ, "OMP_NUM_THREADS": "1"})
    if not trace.exists():
        raise RuntimeError(r.stdout[-600:] + r.stderr[-600:])
    return np.loadtxt(trace, delimiter=",", skiprows=1)


def metrics(tr: np.ndarray, go: float) -> dict:
    t0 = tr[:, 0]
    # Trace times are float32: 1.8 is stored as 1.79999995, so an exact lookup started
    # the armed launch one 20 ms sample late (T to 2.8 read 0.50 for a true 0.52 on c3).
    i0 = int(np.searchsorted(t0, go - 1e-4))
    a = tr[i0:]
    t = a[:, 0] - a[0, 0]
    x, z, v, pitch = a[:, 13], a[:, 14], a[:, 15], a[:, 5]
    out = {"t_to": {}, "z_rest": float(z[0]), "z_min": float(z.min()),
           "pitch_up_deg": float(-pitch.min()), "pitch_dn_deg": float(pitch.max()),
           "self_contact_ticks": int((a[:, 24] > 0).sum()), "vmax": float(v.max()), "v_at_go": float(v[0])}
    for L in LEVELS:
        i = np.flatnonzero(v >= L)
        out["t_to"][str(L)] = float(t[i[0]]) if len(i) else None
    for T in (0.5, 1.0, 2.0, 3.0):
        j = int(np.searchsorted(t, T - 1e-4))
        out[f"x_{T:g}s"] = float(x[j] - x[0]) if j < len(t) else None
    tail = t > t[-1] - 1.5
    out["v_end"] = float(v[tail].mean())
    # 100 m takes (100 + D)/v_end, so D is the launch's whole cost in distance.
    out["deficit_m"] = float(np.max(out["v_end"] * t - (x - x[0])))
    az = np.gradient(np.gradient(z, DT), DT)
    early = t < 1.0
    support = 1.0 + az / 9.81
    out["air_frac_1s"] = float((support[early] < 0.15).mean())
    out["support_peak"] = float(support[early].max())
    jerk = np.gradient(np.gradient(v, DT), DT)
    out["jerk_rms"] = float(np.sqrt((jerk[early] ** 2).mean()))
    front = a[:, 9:11].sum(1)
    k = np.ones(5) / 5
    fs = np.convolve(front, k, "same") / np.convolve(a[:, 9:13].sum(1), k, "same").clip(1.0)
    out["front_share_min"] = float(fs[3:50].min())
    # Straightness: a 100 m dash is measured along the lane, not along the path walked.
    bx, by = a[:, 1] - a[0, 1], a[:, 8] - a[0, 8]
    out["lateral_m"] = float(by[-1])
    out["heading_drift_deg"] = float(np.degrees(np.arctan2(by[-1], bx[-1])))
    out["forward_m"] = float(bx[-1])
    # Fell: trunk near the ground, or past the 70 degree hardware cut-off.
    tilt = np.abs(pitch)
    out["fell"] = bool(a[:, 2].min() < 0.16 or tilt.max() > 70.0)
    out["tilt_max_deg"] = float(tilt.max())
    return out


def row(n: str, m: dict) -> str:
    tt = " ".join(f"{(m['t_to'][str(L)] if m['t_to'][str(L)] is not None else float('nan')):5.2f}" for L in LEVELS)
    x1 = m["x_1s"] if m["x_1s"] is not None else float("nan")
    return (f"{n:12s} {tt} | x1s {x1:4.2f} vend {m['v_end']:4.2f} D {m['deficit_m']:4.2f} air {m['air_frac_1s']:4.2f} "
            f"front>= {m['front_share_min']:4.2f} up {m['pitch_up_deg']:4.1f} dn {m['pitch_dn_deg']:4.1f} "
            f"comz {m['z_rest']:.3f}->{m['z_min']:.3f} drift {m['heading_drift_deg']:+5.1f} self {m['self_contact_ticks']:3d} {'FELL' if m['fell'] else 'ok'}")


def plot(traces: dict, path: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.6))
    for n, (tr, go) in traces.items():
        a = tr[int(np.searchsorted(tr[:, 0], go - 1e-4)):]
        t = a[:, 0] - a[0, 0]
        k = t < 2.5
        ax[0].plot(t[k], a[k, 15], label=n, lw=1.2)
        ax[1].plot(t[k], a[k, 14], lw=1.2)
        ax[2].plot(t[k], a[k, 5], lw=1.2)
    for x, y in zip(ax, ("COM speed (m/s)", "COM height (m)", "pitch, nose-up < 0 (deg)")):
        x.set_ylabel(y); x.set_xlabel("time since go (s)"); x.grid(alpha=0.3)
    ax[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=130)


def dash(policy: Path, cmd: float, out: Path) -> dict:
    tr = rollout(policy, {}, cmd, 45.0, out / "dash.csv")
    a = tr[int(np.searchsorted(tr[:, 0], GO - 1e-4)):]
    # Along the start lane (x), as a dash is timed, and along the path for comparison.
    s = a[:, 13] - a[0, 13]
    p = np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(a[:, 13]), np.diff(a[:, 8])))])
    i, j = int(np.searchsorted(s, 100.0)), int(np.searchsorted(p, 100.0))
    return {"cmd": cmd, "t_100m_lane": float(a[i, 0] - a[0, 0]) if i < len(s) and s[i] >= 100.0 else None,
            "t_100m_path": float(a[j, 0] - a[0, 0]) if j < len(p) else None, "reached_m": float(s.max()),
            "lateral_m": float(a[-1, 8] - a[0, 8]), "self_contact_ticks": int((a[:, 24] > 0).sum()),
            "fell": bool(a[:, 2].min() < 0.16), "avg_speed": float(s.max() / (a[-1, 0] - a[0, 0]))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("policy", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--cmd", type=float, default=3.5)
    ap.add_argument("--seconds", type=float, default=7.0)
    ap.add_argument("--procs", type=int, default=4)
    ap.add_argument("--only", nargs="*", default=None)
    ap.add_argument("--dash", action="store_true")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    names = a.only or list(SCENARIOS)

    def job(n):
        s = SCENARIOS[n]
        tr = rollout(a.policy, s, a.cmd, a.seconds, a.out / f"trace_{n}.csv")
        return n, tr, s.get("go", GO)

    res, traces = {}, {}
    with cf.ThreadPoolExecutor(a.procs) as ex:
        for n, tr, go in ex.map(job, names):
            res[n] = metrics(tr, go)
            traces[n] = (tr, go)
    print(" " * 13 + " ".join(f"{L:5.1f}" for L in LEVELS) + "   seconds to reach m/s, from go", flush=True)
    for n in names:
        print(row(n, res[n]), flush=True)
    if a.dash:
        res["dash"] = dash(a.policy, a.cmd, a.out)
        print("dash", res["dash"], flush=True)
    json.dump(res, open(a.out / "metrics.json", "w"), indent=1)
    plot(traces, a.out / "launch.png")


if __name__ == "__main__":
    main()
