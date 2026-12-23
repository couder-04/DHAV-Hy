"""Hidden gate course (plan file 00, rule S3): run ONLY at a gate, never to pick checkpoints or tune anything.

A field-like 100 m course in the CPU evaluator, a new layout per seed. Gate seeds start at 100 (selection uses
0-2, reporting 3-5), so nothing is ever selected on these layouts.

  ground   five 26 m patches across the lane, each its own friction (0.35-1.1) and grass-like unevenness
           (1.0-2.0 cm bumps on a 0.25 m lattice); organisers' contact (condim 6, rolling friction) in the default
           engine (copykit.orgsim), so speeds and falls are in the organisers' physics
  obstacles sparse boxes 5-10 cm high, 0.3-0.6 m long, 0.4-1.5 m wide, every 8-16 m, anywhere in the lane
  dash     1 s stand, full stick with the human-like driver, stop for 6 s after the 100 m mark. Full stick is the
           policy's own declared top forward command (deploy.yaml `commands.vx_max`, else the largest `lin_vel_x`),
           as a remote control mapped to the policy's range would give; `--vx` overrides, the value is recorded;
           a 250 N x 0.1 s side push at a random time 4-8 s after the go, random side;
           every second seed carries 10 kg with the centre of mass shifted (x, y in +-7 cm, z 7-21 cm)
  stand    13 s at zero command with four 250 N x 0.1 s side pushes (+y, -y, +y, -y; the suite's standing test);
           every second seed with the 10 kg payload

Reported: falls k/n with the exact 95 % upper bound on the fall rate (copykit.stats), lane exits, 100 m time,
stop distance, termination reasons. 60 seeds (120 runs) by default: 0 falls in 60 dashes bounds the rate at 4.9 %.

  $PY -m copykit.gate_course --policy <export>/final.pt --out <dir> [--n 60] [--workers 12]
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from copykit import probes as P
from copykit.stats import fmt as ffmt

GATE_SEED0 = 100
HW = 2.5


def _bumps(rng, length, width, max_h, cell=0.25, res=0.05, ramp=1.0, step=0.005):
    """Uniform-random bumps on a `cell` lattice, bilinear to `res`, quantised to `step`, ramped in at both ends."""
    ncx, ncy = int(round(length / cell)) + 1, int(round(width / cell)) + 1
    coarse = rng.choice(np.arange(0.0, max_h + 1e-9, step), size=(ncy, ncx))
    nx, ny = int(round(length / res)) + 1, int(round(width / res)) + 1
    xs, ys = np.linspace(0, ncx - 1, nx), np.linspace(0, ncy - 1, ny)
    ix, iy = np.minimum(xs.astype(int), ncx - 2), np.minimum(ys.astype(int), ncy - 2)
    tx, ty = (xs - ix)[None, :], (ys - iy)[:, None]
    c = coarse
    H = ((1 - ty) * ((1 - tx) * c[iy][:, ix] + tx * c[iy][:, ix + 1]) + ty * ((1 - tx) * c[iy + 1][:, ix] + tx * c[iy + 1][:, ix + 1]))
    xm = np.linspace(0.0, length, nx)
    H *= np.clip(np.minimum(xm, length - xm) / ramp, 0.0, 1.0)[None, :]
    return H


def field_layout(seed: int) -> dict:
    """The course for one gate seed: five ground patches (x0, x1, mu, heights) and obstacles (x0, x1, y0, y1, h)."""
    rng = np.random.default_rng(50_000 + seed)
    edges = np.linspace(1.0, 131.0, 6)
    patches = []
    for i in range(5):
        max_h = float(rng.choice([0.010, 0.015, 0.020]))
        mu = float(rng.uniform(0.35, 1.1))
        patches.append((float(edges[i]), float(edges[i + 1]), mu,
                        _bumps(rng, float(edges[i + 1] - edges[i]), 2 * (HW + 1.0), max_h)))
    obstacles, x = [], 8.0
    while x < 95.0:
        L, W, h = float(rng.uniform(0.3, 0.6)), float(rng.uniform(0.4, 1.5)), float(rng.uniform(0.05, 0.10))
        yc = float(rng.uniform(-HW + W / 2, HW - W / 2))
        obstacles.append((x, x + L, yc - W / 2, yc + W / 2, h))
        x += float(rng.uniform(8.0, 16.0))
    return {"patches": patches, "obstacles": obstacles}


def field_ground(seed: int) -> dict:
    """The course for the organisers' engine (copykit.orgsim.build_model)."""
    lay = field_layout(seed)
    return {"hfields": [(x0, x1, -HW - 1.0, HW + 1.0, H, mu) for x0, x1, mu, H in lay["patches"]],
            "boxes": [(x0, x1, y0, y1, h, 0.8) for x0, x1, y0, y1, h in lay["obstacles"]]}


def field_terrain(seed: int):
    """The same course for the team suite engine (old numbers only)."""
    from envsuite.scenarios import HF_PLANE_Z
    from envsuite.terrain import Box, HField, Terrain
    lay = field_layout(seed)
    boxes = [Box(-3.0, 130.0, -HW - 0.05, -HW, top=0.001, bottom=-0.05, name="lane_left"),
             Box(-3.0, 130.0, HW, HW + 0.05, top=0.001, bottom=-0.05, name="lane_right")]
    hfs = [HField(x0, x1, -HW - 1.0, HW + 1.0, H, friction=mu, name=f"patch{i}")
           for i, (x0, x1, mu, H) in enumerate(lay["patches"])]
    boxes += [Box(x0, x1, y0, y1, top=h, bottom=-0.05, friction=0.8, name=f"obstacle{k}")
              for k, (x0, x1, y0, y1, h) in enumerate(lay["obstacles"])]
    return Terrain(boxes=boxes, hfields=hfs, plane_z=HF_PLANE_Z, plane_friction=0.6)


def declared_vx_max(policy: str) -> float | None:
    import yaml
    f = Path(policy).parent / "deploy.yaml"
    if not f.exists():
        return None
    d = yaml.safe_load(open(f))
    v = (d.get("commands") or {}).get("vx_max")
    if v is not None:
        return float(v)
    found = []
    def walk(o):
        if isinstance(o, dict):
            for k, x in o.items():
                if k == "lin_vel_x" and isinstance(x, (list, tuple)) and len(x) == 2:
                    found.append(float(x[1]))
                walk(x)
        elif isinstance(o, list):
            for x in o:
                walk(x)
    walk(d)
    return max(found) if found else None


def jobs(n: int, vx: float = 7.0) -> list[dict]:
    J = []
    for s in range(GATE_SEED0, GATE_SEED0 + n):
        rng = np.random.default_rng(70_000 + s)
        pay = (s % 2) == 1
        pos = (float(rng.uniform(-0.07, 0.07)), float(rng.uniform(-0.07, 0.07)), float(0.07 + rng.uniform(0.0, 0.14)))
        t_push = 1.0 + float(rng.uniform(4.0, 8.0))
        side = float(rng.choice([-1.0, 1.0]))
        J.append(dict(test="G_gate", seed=s, payload=pay, payload_pos=pos, dash=True, driver="human", field_seed=s,
                      segs=[(1.0, 0, 0, "stand"), (30.0, vx, 0, "go"), (6.0, 0, 0, "stop")],
                      pushes=[(t_push, (0.0, side * 250.0, 0.0), 0.1)]))
        J.append(dict(test="J_gate", seed=s, payload=pay, payload_pos=pos, segs=[(13.0, 0, 0, "stand")],
                      pushes=[(2.0, (0.0, 250.0, 0.0), 0.1), (4.5, (0.0, -250.0, 0.0), 0.1),
                              (7.0, (0.0, 250.0, 0.0), 0.1), (9.5, (0.0, -250.0, 0.0), 0.1)]))
    return J


def summary(rows: list[dict]) -> dict:
    out = {}
    for kind, name in (("G_gate", "dash"), ("J_gate", "stand")):
        R = [r for r in rows if r["test"] == kind]
        if not R:
            continue
        k = sum(bool(r["fell"]) for r in R)
        d = {"runs": len(R), "falls": k, "falls_str": ffmt(k, len(R)),
             "falls_loaded": sum(bool(r["fell"]) for r in R if r["payload"]),
             "terminations": dict(collections.Counter(r["term"] for r in R))}
        if kind == "G_gate":
            ex = sum(bool(r.get("lane_exit")) or r["term"] == "lane_exit" for r in R)
            fin = [r["t_100"] for r in R if r.get("t_100") == r.get("t_100") and r.get("t_100") is not None]
            d.update(lane_exits=ex, lane_exits_str=ffmt(ex, len(R)),
                     finished=len(fin), t100_median=float(np.median(fin)) if fin else None,
                     stop_dist_median=float(np.median([r["stop_dist"] for r in R if "stop_dist" in r])) if any("stop_dist" in r for r in R) else None)
            bad = [r for r in R if r["fell"] or r["term"] == "lane_exit" or r.get("lane_exit")]
            d["failed_seeds"] = [(r["seed"], r["term"]) for r in bad]
        else:
            d["creep_median_m"] = float(np.median([r["creep_m"] for r in R if "creep_m" in r])) if any("creep_m" in r for r in R) else None
        out[name] = d
    out["all"] = {"runs": len(rows), "falls": sum(bool(r["fell"]) for r in rows),
                  "falls_str": ffmt(sum(bool(r["fell"]) for r in rows), len(rows))}
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", required=True)
    ap.add_argument("--n", type=int, default=60)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--vx", type=float, default=None, help="full-stick forward command; default: the policy's declared maximum")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    vx = a.vx if a.vx is not None else declared_vx_max(a.policy)
    if vx is None:
        raise SystemExit("no declared top forward command in deploy.yaml next to the policy: pass --vx")
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=a.workers, initializer=P._init, initargs=(os.path.abspath(a.policy),)) as ex:
        rows = list(ex.map(P.run, jobs(a.n, vx), chunksize=1))
    (out / "rows.json").write_text(json.dumps(rows))
    S = summary(rows)
    S["seconds"] = round(time.time() - t0)
    S["policy"] = os.path.abspath(a.policy)
    S["full_stick_vx"] = vx
    S["full_stick_source"] = "--vx" if a.vx is not None else "deploy.yaml"
    (out / "summary.json").write_text(json.dumps(S, indent=1))
    print(json.dumps(S, indent=1))


if __name__ == "__main__":
    main()
