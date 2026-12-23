#!/usr/bin/env python3
"""Measure what the policy really does in standalone MuJoCo.

    python scripts/gait_eval.py <export_dir> --out DIR [--speeds 1 2 3 3.5 4 4.5 5] [--seconds 16] [--dash]

For each command: sim2sim rollout from standing on flat, then from per-tick wheel
normal forces compute duty factor, stride frequency, footfall phase lags, flight
fraction, and steady speed from true displacement (not the command, not one
velocity sample). Writes metrics.json and a footfall diagram.
"""
from __future__ import annotations

import argparse, json, os, subprocess, sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
SCENE = ROOT / "xterra_loco/mjlab/assets/dhav1w/xmls/scene_flat.xml"
LEGS = ("FL", "FR", "RL", "RR")
DT = 0.02
F_ON = 5.0


def rollout(policy: Path, v: float, seconds: float, trace: Path, video: Path | None):
    cmd = [sys.executable, str(ROOT / "scripts/sim2sim_mujoco_dhav1w.py"), "--model", str(SCENE),
           "--policy", str(policy), "--cmd-vel", str(v), "0", "0", "--duration", str(seconds),
           "--trace-out", str(trace)]
    if video:
        cmd += ["--video-out", str(video)]
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=1500,
                       env={**os.environ, "MUJOCO_GL": os.environ.get("MUJOCO_GL", "egl")})
    if not trace.exists():
        raise RuntimeError(r.stdout[-800:] + r.stderr[-800:])


def analyse(tr: np.ndarray, tail_s: float) -> dict:
    t, x, z, vf = tr[:, 0], tr[:, 1], tr[:, 2], tr[:, 3]
    y, fn = tr[:, 8], tr[:, 9:13]
    n = int(tail_s / DT)
    seg = fn[-n:] > F_ON
    # True path speed, tail window.
    path = np.hypot(np.diff(x[-n:]), np.diff(y[-n:])).sum()
    out = {"speed_mps": float(path / ((n - 1) * DT)), "speed_peak_1s": 0.0,
           "body_v_mean": float(vf[-n:].mean()), "min_height": float(z.min()),
           "end_height": float(z[-n:].mean()), "fell": bool(z.min() < 0.12)}
    w = int(1.0 / DT)
    ds = np.hypot(np.diff(x), np.diff(y))
    out["speed_peak_1s"] = float(np.convolve(ds, np.ones(w), "valid").max() / (w * DT))
    out["duty"] = {l: float(seg[:, i].mean()) for i, l in enumerate(LEGS)}
    out["flight_frac"] = float((seg.sum(1) == 0).mean())
    out["contacts_mean"] = float(seg.sum(1).mean())
    # Direct touchdown timing, debounced: a gap under 60 ms is chatter, not a swing.
    def touchdowns(sig):
        idx = np.flatnonzero(np.diff(sig.astype(int)) == 1) + 1
        off = np.flatnonzero(np.diff(sig.astype(int)) == -1) + 1
        keep = [i for i in idx if not ((off < i) & (off >= i - 3)).any()]
        return np.array(keep)
    td = [touchdowns(seg[:, i]) for i in range(4)]
    def fore_lead(fore, hind):
        """Signed ms from the nearest fore touchdown to hind; + means fore lands first."""
        if len(td[fore]) < 3 or len(td[hind]) < 3:
            return None
        d = [(td[hind][np.abs(td[hind] - q).argmin()] - q) * DT * 1000.0 for q in td[fore]]
        return float(np.median(d))
    out["fore_lead_ms"] = {"FL>RR": fore_lead(0, 3), "FR>RL": fore_lead(1, 2)}
    # Spectral gait analysis: robust to contact chatter, which breaks touchdown counting.
    c = seg.astype(float) - seg.mean(axis=0)
    spec = np.fft.rfft(c * np.hanning(len(c))[:, None], axis=0)
    freqs = np.fft.rfftfreq(len(c), DT)
    band = (freqs >= 0.8) & (freqs <= 6.0)
    power = (np.abs(spec) ** 2).sum(axis=1)
    out["stride_hz"], out["lag_cycles"] = 0.0, {}
    if band.any() and power[band].max() > 0 and (seg.sum(1).mean() < 3.6):
        k = np.flatnonzero(band)[int(np.argmax(power[band]))]
        out["stride_hz"] = float(freqs[k])
        out["rhythmicity"] = float(power[k] / power[band].sum())
        def lag(i, j):  # phase of j behind i, cycles
            return float((-np.angle(spec[k, j] * np.conj(spec[k, i])) / (2 * np.pi)) % 1.0)
        l = out["lag_cycles"] = {"FL>RR": lag(0, 3), "FR>RL": lag(1, 2), "FL>FR": lag(0, 1),
                                 "RL>RR": lag(2, 3), "RR>RL": lag(3, 2), "RR>FR": lag(3, 1),
                                 "RR>FL": lag(3, 0)}
        near = lambda x, t, tol: min(abs(x - t), 1 - abs(x - t)) < tol
        if out["rhythmicity"] < 0.25:
            out["gait"] = "arrhythmic"
        elif near(l["FL>FR"], 0.5, 0.12) and near(l["FL>RR"], 0.0, 0.15) and near(l["FR>RL"], 0.0, 0.15):
            out["gait"] = "trot"
        elif near(l["RR>RL"], 0.1, 0.15) and near(l["RR>FR"], 0.5, 0.15) and near(l["RR>FL"], 0.6, 0.15):
            out["gait"] = "gallop"
        elif near(l["FL>FR"], 0.0, 0.15) and near(l["RL>RR"], 0.0, 0.15):
            out["gait"] = "bound"
        else:
            out["gait"] = "other"
    else:
        out["gait"] = "rolling" if out["contacts_mean"] >= 3.6 else "arrhythmic"
    return out


def footfall_plot(traces: dict, path: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(len(traces), 1, figsize=(9, 1.25 * len(traces)), sharex=False, squeeze=False)
    for ax, (v, tr) in zip(axes[:, 0], traces.items()):
        fn = tr[:, 9:13][-100:]
        for i in range(4):
            on = fn[:, i] > F_ON
            s = [(k * DT, DT) for k in np.flatnonzero(on)]
            ax.broken_barh(s, (3 - i - 0.4, 0.8), color="#2563eb")
        ax.set_yticks(range(4), LEGS[::-1], fontsize=7)
        ax.set_ylabel(f"{v} m/s", fontsize=8)
        ax.set_xlim(0, 2)
        ax.tick_params(axis="x", labelsize=7)
    axes[-1, 0].set_xlabel("time in last 2 s of run (s); blue = wheel on ground", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=130)


def dash(policy: Path, v: float, out: Path) -> dict:
    tr = out / f"dash_{v}.csv"
    rollout(policy, v, 45.0, tr, None)
    a = np.loadtxt(tr, delimiter=",", skiprows=1)
    s = np.cumsum(np.hypot(np.diff(a[:, 1]), np.diff(a[:, 8])))
    z = a[:, 2]
    i = int(np.searchsorted(s, 100.0))
    res = {"cmd": v, "reached_m": float(s[-1]), "fell": bool(z.min() < 0.12),
           "avg_speed": float(s[-1] / a[-1, 0])}
    res["t_100m"] = float(a[i, 0]) if i < len(s) else None
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("export_dir", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--speeds", type=float, nargs="+", default=[1, 2, 3, 3.5, 4, 4.5, 5])
    ap.add_argument("--seconds", type=float, default=14.0)
    ap.add_argument("--tail", type=float, default=6.0)
    ap.add_argument("--video", action="store_true")
    ap.add_argument("--dash", action="store_true")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    policy = a.export_dir / "final.pt"
    res, traces = {}, {}
    for v in a.speeds:
        trf = a.out / f"trace_{v}.csv"
        rollout(policy, v, a.seconds, trf, a.out / f"cmd_{v}.mp4" if a.video else None)
        tr = np.loadtxt(trf, delimiter=",", skiprows=1)
        traces[v] = tr
        res[str(v)] = analyse(tr, a.tail)
        m = res[str(v)]
        print(f"cmd {v:3.1f}: speed {m['speed_mps']:.2f} peak1s {m['speed_peak_1s']:.2f} gait {m['gait']:7s} "
              f"f {m['stride_hz']:.2f} Hz diag {m['lag_cycles'].get('FL>RR', -1):.2f}/{m['lag_cycles'].get('FR>RL', -1):.2f} pair {m['lag_cycles'].get('FL>FR', -1):.2f} flight {m['flight_frac']:.2f} contacts {m['contacts_mean']:.1f} "
              f"height {m['end_height']:.2f} fell {m['fell']}", flush=True)
    if a.dash:
        best = max(res, key=lambda k: res[k]["speed_mps"] if not res[k]["fell"] else 0)
        res["dash"] = dash(policy, float(best), a.out)
        print("dash", res["dash"], flush=True)
    json.dump(res, open(a.out / "metrics.json", "w"), indent=1)
    footfall_plot(traces, a.out / "footfall.png")
