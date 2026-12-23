#!/usr/bin/env python3
"""LAPTOP. Self-contact and joint-limit check from a run's logged joint angles.

Replays the angles through the robot's collision shapes (the MJCF's, same sizes as the URDF's) and measures the distance
between every pair of shapes that belong to different, non-adjacent bodies. Distance < 0 = interpenetration = on the real
robot the parts would hit each other. Relative geometry depends only on the joint angles, so base pose and ground are not needed.

Input: a step log (*.npz, 50 Hz, key q) or a probe file from run_policy.py --probe-q (1 kHz, has base pose and wheel positions,
which also gives a geometry check against Isaac). Output: a dict (also written next to the input as *.selfcontact.json).
Joint-limit use is reported too (a hard stop hit is a hardware risk of its own).
"""
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
_G = {}


def _setup(jn):
    m = mujoco.MjModel.from_xml_path(str(ROOT / "assets/xmls/dhav1w.xml"))
    geoms = [g for g in range(m.ngeom) if m.geom_contype[g] and m.geom_group[g] == 3]
    far, adj = [], []
    for i, a in enumerate(geoms):
        for b in geoms[i + 1:]:
            ba, bb = m.geom_bodyid[a], m.geom_bodyid[b]
            if ba == bb:
                continue
            (adj if (m.body_parentid[ba] == bb or m.body_parentid[bb] == ba) else far).append((a, b))
    adr = [m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, nm)] for nm in jn]
    wb = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f"{l}_wheel") for l in ("FL", "FR", "RL", "RR")]
    return m, far, adj, adr, wb


def _work(args):
    jn, q, pos, quat, wheel = args
    m, far, adj, adr, wb = _setup(jn)
    dat = mujoco.MjData(m)
    ft = np.zeros(6)
    Df = np.zeros((len(q), len(far))); Da = np.zeros((len(q), len(adj))); we = np.zeros((len(q), 4))
    for k in range(len(q)):
        dat.qpos[:] = 0; dat.qpos[3:7] = [1, 0, 0, 0]
        for a_, v in zip(adr, q[k]):
            dat.qpos[a_] = v
        if pos is not None:
            dat.qpos[0:3] = pos[k]; dat.qpos[3:7] = quat[k]
        mujoco.mj_kinematics(m, dat)
        if wheel is not None:
            we[k] = np.linalg.norm(dat.xpos[wb] - wheel[k], axis=1)
        for j, (a, b) in enumerate(far):
            Df[k, j] = mujoco.mj_geomDistance(m, dat, a, b, 0.5, ft)
        for j, (a, b) in enumerate(adj):
            Da[k, j] = mujoco.mj_geomDistance(m, dat, a, b, 0.5, ft)
    return Df, Da, we


def analyse(npz, stride=1, workers=8, write=True, t_max=None):
    """t_max: analyse only steps before this time (the fall); the frames after a fall are a tumbling robot, not the gait."""
    d = np.load(npz)
    probe = "wheel" in d.files
    jn = [str(x) for x in d["joint_names"]] if probe else None
    keep = np.arange(len(d["t"]))[::stride]
    if t_max is not None:
        keep = keep[d["t"][keep] < t_max]
    t = d["t"][keep]; q = d["q"][keep]
    if jn is None:
        from core import policy as _p  # noqa: F401  (only to fail early if the package is missing)
        jn = [mujoco.mj_id2name(mujoco.MjModel.from_xml_path(str(ROOT / "assets/xmls/dhav1w.xml")), mujoco.mjtObj.mjOBJ_JOINT, i)
              for i in range(1, 17)]
    pos = d["pos"][keep] if probe else None
    quat = d["quat"][keep] if probe else None
    wheel = d["wheel"][keep] if probe else None
    m, far, adj, _, _ = _setup(jn)
    n = len(q); chunks = np.array_split(np.arange(n), max(1, min(workers, n // 50 or 1)))
    jobs = [(jn, q[c], None if pos is None else pos[c], None if quat is None else quat[c], None if wheel is None else wheel[c]) for c in chunks]
    with Pool(len(jobs)) as pl:
        res = pl.map(_work, jobs)
    Df = np.vstack([r[0] for r in res]); Da = np.vstack([r[1] for r in res]); we = np.vstack([r[2] for r in res])
    name = lambda g: mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g)  # noqa: E731
    mn = Df.min(1); kk = int(mn.argmin()); pf = far[int(Df[kk].argmin())]
    rep = {"file": str(npz), "rate_hz": "1000 (every physics step)" if probe and stride == 1 else f"{(1000 if probe else 50) / stride:g}",
           "steps": int(n), "far_pairs": len(far), "adjacent_pairs": len(adj),
           "far_min_distance_m": float(mn.min()), "far_min_at_t": float(t[kk]), "far_min_pair": [name(pf[0]), name(pf[1])],
           "far_steps_with_overlap": int((mn < 0).sum()), "far_steps_under_5mm": int((mn < 0.005).sum())}
    order = np.argsort(Df.min(0))[:6]
    rep["far_closest_pairs"] = [[name(far[i][0]), name(far[i][1]), float(Df[:, i].min())] for i in order]
    rep["far_pairs_that_overlap"] = [[name(far[i][0]), name(far[i][1]), float(Df[:, i].min()), int((Df[:, i] < 0).sum())]
                                     for i in np.where((Df < 0).any(0))[0]]
    base = Da[0]
    rep["adjacent_pairs_overlapping_in_run"] = [[name(adj[i][0]), name(adj[i][1]), float(Da[:, i].min()), int((Da[:, i] < 0).sum())]
                                                for i in np.where((Da < 0).any(0))[0]]
    # adjacent pairs whose overlap GROWS during the run beyond the fixed model overlap (a moving part pushing into its neighbour)
    rep["adjacent_overlap_growth_m"] = float((np.maximum(0.0, -Da).max(0) - np.maximum(0.0, -base)).max())   # penetration beyond the first step's; distances beyond the 0.5 m search cutoff are not overlap
    if probe:
        rep["geometry_check_wheel_pos_error_m"] = {"max": float(we.max()), "median": float(np.median(we))}
    # joint limits (MJCF ranges); wheels excluded
    m_ = mujoco.MjModel.from_xml_path(str(ROOT / "assets/xmls/dhav1w.xml"))
    lim = {}
    for i, nm in enumerate(jn):
        if "wheel" in nm:
            continue
        r = m_.jnt_range[mujoco.mj_name2id(m_, mujoco.mjtObj.mjOBJ_JOINT, nm)]
        col = q[:, i]
        lim[nm] = {"min": float(col.min()), "max": float(col.max()), "range": [float(r[0]), float(r[1])],
                   "frac_within_1deg_of_limit": float(np.mean((col <= r[0] + 0.0175) | (col >= r[1] - 0.0175)))}
    rep["joint_limits"] = lim
    rep["joints_touching_limit"] = sorted(k for k, v in lim.items() if v["frac_within_1deg_of_limit"] > 0)
    if write:
        Path(npz).with_suffix(".selfcontact.json").write_text(json.dumps(rep, indent=1))
    return rep


if __name__ == "__main__":
    sys.path.insert(0, str(ROOT))
    r = analyse(sys.argv[1], stride=int(sys.argv[2]) if len(sys.argv) > 2 else 1)
    print(json.dumps({k: v for k, v in r.items() if k not in ("joint_limits",)}, indent=1))
