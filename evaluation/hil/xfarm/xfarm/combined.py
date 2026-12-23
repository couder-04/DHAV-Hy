"""Combined robust evaluation: one table and one score from three test pipelines.

Sources, per policy
  E  envsuite ``results.json`` (suite v1.2.2 or later): ordered gate, maximum
     reliable speed (MRS), stress points at 2.0 m/s, 100 m dash, hardware load.
  O  the starter kit's own sweep (an ``orgcheck`` folder: ``orgcheck.json``,
     ``flat/runs.csv``, ``terrain/runs.csv``): the reference physics.
  R  sprint stress (``sprint`` command below): envsuite's simulator, but the
     stress conditions at sprint speed (default 3.0 m/s), plus a combined worst
     case, wheel-damping error and leg joint friction. Works for any policy
     envsuite can load (TorchScript / rsl_rl / ONNX folder with deploy.yaml).

Gate (all must hold; reasons are listed)
  E gate passes; O has no fall in the flat sweep; every in-range R point
  (everything except ``combined_worst``) survives on every seed.

Score, 0-100 (each term is 0-1; a missing source drops its term and the
weights are renormalised; the row is then marked ``partial``)
  speed      0.40  0.5 * min(1, reliable / CEIL) + 0.5 * min(1, dash_speed / CEIL)
                   reliable = min over E and O of the speed REACHED at the end of
                   the forward chain from 2.0 m/s up (team doc: the 2.0 -> 4.0
                   sweep; low-speed tracking counts under tracking), not the
                   command itself; dash_speed = 100 m / time, 0 if any dash run
                   does not cross or the dash ran at the vx_max fallback (no
                   MRS in envsuite); CEIL = 3.44 m/s = free
                   wheel speed (40 rad/s x 0.086 m)
  robust     0.25  0.5 * mean + 0.5 * min of retention over E in-range stress
                   points and all R points; retention = survival x min(1, vx / cmd)
  tracking   0.15  0.5 * O track_lin_exp + 0.5 * max(0, 1 - e / 0.10),
                   e = mean |vx - c| / c over every E forward point up to
                   max(2.0, chain end): low-speed overshoot is a tracking error
  terrain    0.10  0.5 * O terrain alive fraction + 0.5 * E terrain-sweep survival
  efficiency 0.10  mean of 1 / (1 + O CoT) and 1 / (1 + E hardware load index)
Ranking: gate pass, then incomplete (a source is missing: not a pass), then
FAIL; inside each group by score.

Checks (``checks`` column): O headline numbers recomputed from runs.csv; E MRS
recomputed from mrs_table; E survival / torque / speed recomputed from the 50 Hz
step logs when ``logs/`` exists; any speed above CEIL x 1.05 is flagged (legs
pushing or a simulator exploit: check it is possible on the real robot).

usage
  combined_eval.py sprint --policy DIR --out sprint.json [--vx 3.0] [--seeds 0,1,2] [--points a,b] [--workers 2]
  combined_eval.py table --entry NAME:ENVSUITE_DIR:ORGCHECK_DIR:SPRINT_JSON [...] [--csv OUT] [--json OUT]
     (any of the three paths may be '-' when that source is missing)
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
import zlib
from dataclasses import replace
from pathlib import Path

WHEEL_RADIUS_M = 0.086
WHEEL_SPEED_RADS = 40.0
CEIL = WHEEL_RADIUS_M * WHEEL_SPEED_RADS  # 3.44 m/s free wheel speed
MRS_TOL = 0.10                            # same 10 % rule as the envsuite MRS chain
SPEED_CHAIN_FROM = 2.0                    # reliable-speed chain starts here (team doc: the 2.0 -> 4.0 sweep)
SURVIVE = ("timeout", "completed")        # envsuite trial endings that are not a fall
WEIGHTS = {"speed": 0.40, "robust": 0.25, "tracking": 0.15, "terrain": 0.10, "efficiency": 0.10}

# --- SPRINT POINTS: name -> (kind, value, gated) ---
SPRINT_POINTS = {
    "nominal": (None, None, True),
    "voltage_0.9": ("stress", {"voltage": 0.9}, True),
    "kt_0.9": ("stress", {"kt": 0.9}, True),
    "cmd_delay_20ms": ("stress", {"cmd_delay_leg_s": 0.02, "cmd_delay_wheel_s": 0.01}, True),
    "cmd_delay_40ms": ("stress", {"cmd_delay_leg_s": 0.04, "cmd_delay_wheel_s": 0.02}, True),
    "obs_delay_20ms": ("stress", {"obs_delay_s": 0.02}, True),
    "friction_0.6": ("mu", 0.6, True),
    "friction_0.3": ("mu", 0.3, True),
    "push_0.75": ("push", 0.75, True),
    "push_1.1": ("push", 1.1, True),
    "payload_5kg": ("payload", 5.0, True),
    "payload_10kg": ("payload", 10.0, True),
    "rolling_0.03": ("rolling", 0.03, True),
    "wheel_kd_x0.5": ("wheel_kd", 0.5, True),
    "wheel_kd_x2": ("wheel_kd", 2.0, True),
    "leg_friction_0.5nm": ("leg_friction", 0.5, True),
    # 90 % battery, 30 / 15 ms command delay, 20 ms sensor delay, mu 0.4, +10 kg, 1.1 m/s pushes
    "combined_worst": ("combined", None, False),
}
PUSH_TIMES = (4.0, 6.5, 9.0)
PAYLOAD_COM_Z = 0.07


# ----------------------------------------------------------------------------- sprint (R)
POLICY_NAMES = ("final.pt", "policy.pt", "policy.onnx", "policy.py")


def find_policy(path) -> tuple[str, str | None]:
    """A policy file, or a folder holding one (also ``policy/``); plus the deploy.yaml next to it."""
    path = Path(path).expanduser()
    if path.is_dir():
        for d in (path, path / "policy"):
            for n in POLICY_NAMES:
                if (d / n).is_file():
                    path = d / n
                    break
            if path.is_file():
                break
        else:
            raise FileNotFoundError(f"no {'/'.join(POLICY_NAMES)} in {path}")
    dep = path.parent / "deploy.yaml"
    return str(path), (str(dep) if dep.is_file() else None)


def _trial(name: str, kind, val, vx: float):
    from envsuite.scenarios import Payload, Push, Segment, Stress, Trial
    from envsuite.terrain import Terrain

    sched = [Segment(1.0, settle=0.0, label="stand"), Segment(2.0, vx=0.5 * vx, settle=0.0, label="ramp"),
             Segment(10.0, vx=vx, settle=1.0, label="sprint")]
    kw: dict = {}

    def pushes(dv):
        return [Push((0.0, 1.0 if i % 2 == 0 else -1.0, 0.0), t=t, dv=float(dv), label=f"lateral {dv:g} m/s")
                for i, t in enumerate(PUSH_TIMES)]

    if kind == "stress":
        kw["stress"] = Stress(**val)
    elif kind == "mu":
        kw["terrain"] = Terrain(plane_friction=(float(val), 0.02, 0.0))
    elif kind == "rolling":
        kw["terrain"] = Terrain(plane_friction=(1.0, 0.02, float(val) * WHEEL_RADIUS_M))
    elif kind == "push":
        kw["pushes"] = pushes(val)
    elif kind == "payload":
        kw["payload"] = Payload(float(val), (0.0, 0.0, PAYLOAD_COM_Z))
    elif kind == "combined":
        kw["stress"] = Stress(voltage=0.9, cmd_delay_leg_s=0.03, cmd_delay_wheel_s=0.015, obs_delay_s=0.02)
        kw["terrain"] = Terrain(plane_friction=(0.4, 0.02, 0.0))
        kw["payload"] = Payload(10.0, (0.0, 0.0, PAYLOAD_COM_Z))
        kw["pushes"] = pushes(1.1)
    meta = {"axis": "sprint", "point": name, "cmd": [vx, 0.0, 0.0], "inside_training_range": True}
    return Trial(f"sprint_{name}", sched, meta=meta, **kw)


def _sprint_one(task: tuple) -> dict:
    """One (point, seed) trial. Runs in a worker process: loads the policy itself."""
    policy, name, seed, vx, suite = task
    import mujoco
    import numpy as np

    import envsuite
    from envsuite.config import load_config
    from envsuite.contract import WHEEL_MASK
    from envsuite.metrics_v12 import point_metrics
    from envsuite.run import check_policy_rate, effective_contract
    from envsuite.scenarios import get_env, trial_terrain
    from envsuite.sim import Robot, apply_hw_limits, build_model, run_trial
    from envsuite.steplog import StepRecorder
    from envsuite.suites import get_profile

    t0 = time.time()
    profile = get_profile(suite)
    pol_file, deploy = find_policy(policy)
    pol = envsuite.load_policy(pol_file, deploy=deploy)
    contract, _ = effective_contract(pol.contract, profile, None)
    check_policy_rate(contract, profile)
    env = get_env("stress_voltage")  # nominal ground; each trial sets its own conditions
    kind, val, gated = SPRINT_POINTS[name]
    trial = _trial(name, kind, val, vx)
    c = contract
    if kind == "wheel_kd":
        c = replace(contract, damping=np.where(WHEEL_MASK, np.asarray(contract.damping) * val, contract.damping))
    model = build_model(load_config(), env, trial.payload, profile=profile, joint_names=c.joint_names,
                        terrain=trial_terrain(env, trial))
    if kind == "leg_friction":
        for j, jn in enumerate(c.joint_names):
            if not WHEEL_MASK[j]:
                jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jn)
                model.dof_frictionloss[model.jnt_dofadr[jid]] = float(val)
    c_hw = apply_hw_limits(c, profile)
    rec = StepRecorder(model, Robot(model, c_hw), c_hw)
    trial_seed = (seed * 7919 + zlib.crc32(f"sprint/{name}".encode())) & 0x7FFFFFFF
    tl = run_trial(model, env, trial, pol, c, rng_seed=trial_seed, profile=profile, recorder=rec)
    pm = point_metrics(env, trial, tl)
    return {"point": name, "seed": seed, "gated": gated, "vx_cmd": vx, "termination": tl.termination,
            **{k: pm.get(k) for k in ("survival", "mean_vx_mps", "mean_abs_vx_err", "peak_tilt_deg",
                                      "sat80_max_run_s", "sat80_gate_ok", "yaw_drift_deg", "lateral_drift_m",
                                      "self_collision_s", "trunk_contact", "nan", "cot", "peak_vx_mps")},
            "wall_s": round(time.time() - t0, 1)}


def run_sprint(policy: str, out: Path, vx: float = 3.0, seeds=(0, 1, 2), points=None,
               suite: str | None = None, workers: int = 1, log=print) -> dict:
    """Run the sprint stress points with envsuite's simulator (no video); write and return the JSON.
    ``workers`` > 1 runs the (point, seed) trials in parallel processes (about 0.5 GB each)."""
    import envsuite
    from envsuite.suites import get_profile

    tasks = [(str(policy), n, s, float(vx), suite) for n in (points or SPRINT_POINTS) for s in seeds]
    t0 = time.time()
    rows = []

    def done(row):
        rows.append(row)
        log(f"  [sprint/{row['point']} seed {row['seed']}] {row['termination']:<12s} vx={row['mean_vx_mps']} "
            f"sat80={row['sat80_max_run_s']}s ({row['wall_s']}s)")

    if workers <= 1:
        for t in tasks:
            done(_sprint_one(t))
    else:
        import multiprocessing as mp
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn")) as ex:
            for row in ex.map(_sprint_one, tasks):
                done(row)
    order = {n: i for i, n in enumerate(SPRINT_POINTS)}
    rows.sort(key=lambda r: (order[r["point"]], r["seed"]))
    doc = {"kind": "sprint_stress", "policy": str(policy), "vx_cmd": vx, "seeds": list(seeds),
           "suite_version": get_profile(suite).version, "envsuite_version": envsuite.__version__,
           "workers": workers, "wall_s": round(time.time() - t0, 1), "rows": rows}
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(doc, indent=1), encoding="utf-8")
    return doc


# ----------------------------------------------------------------------------- helpers
def _f(x):
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def _truthy(v) -> bool:
    return str(v).strip().lower() in ("true", "1", "yes")


def _mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


def mrs_chain(points: dict[float, tuple[bool, float | None]], tol: float = MRS_TOL,
              reached: bool = False) -> float:
    """Last command of the ascending chain where every point survives and |vx - c| / c <= tol.
    ``reached``: return the mean speed actually reached at that command instead (a policy
    that plateaus at 3.06 m/s passes a 3.4 command inside the 10 % band; this returns 3.06)."""
    mrs, got = 0.0, 0.0
    for c in sorted(points):
        ok, vx = points[c]
        if not (ok and vx is not None and abs(vx - c) / c <= tol + 1e-9):
            break
        mrs, got = c, vx
    return got if reached else mrs


# ----------------------------------------------------------------------------- E (envsuite)
def envsuite_block(run_dir: Path) -> dict:
    res = json.loads((Path(run_dir) / "results.json").read_text(encoding="utf-8"))
    s = res.get("selection") or {}
    g = s.get("gate") or {}
    reasons = g.get("reasons") or []
    kinds: dict[str, int] = {}
    for r in reasons:
        k = r.split(" at ")[0]
        kinds[k] = kinds.get(k, 0) + 1
    dash = s.get("dash") or {}
    t = _f(dash.get("time_100m_s"))
    used = s.get("mrs_used_for_dash_and_turn") or {}
    dash_fallback = bool(used.get("fallback")) if isinstance(used, dict) else False
    # the dash counts only when it ran at the policy's own MRS, not at the vx_max fallback
    dash_speed = 100.0 / t if (t and dash.get("crossed_all") and not dash_fallback) else 0.0
    sc = res.get("scenarios") or {}
    stress = []
    for env_id, blk in sc.items():
        if not env_id.startswith("stress_"):
            continue
        for seed_pts in blk.get("points") or []:
            for p in seed_pts:
                if (p.get("meta") or {}).get("inside_training_range"):
                    c = (p.get("cmd") or [0])[0] or 0.0
                    vx = _f(p.get("mean_vx_mps")) or 0.0
                    stress.append((p.get("survival") or 0) * (min(1.0, max(0.0, vx) / c) if c > 0 else 1.0))
    terr = [p.get("survival") or 0 for e, b in sc.items() if e.startswith("terrain_sweep")
            for sp in b.get("points") or [] for p in sp]
    mrs = _f(s.get("max_reliable_speed_mps")) or 0.0
    table = s.get("mrs_table") or {}
    pts = {_f(c): (bool(v.get("survival")), _f(v.get("mean_vx_mps"))) for c, v in table.items() if _f(c)}
    fine = {c: v for c, v in pts.items() if c >= SPEED_CHAIN_FROM - 1e-9}
    reached = mrs_chain(fine, reached=True) if fine else 0.0
    upto = max(SPEED_CHAIN_FROM, mrs_chain(fine) if fine else 0.0)
    chain_err = [_f(v.get("rel_err")) for c, v in table.items() if _f(c) and _f(c) <= upto + 1e-9]
    return {"suite": res.get("suite_version"), "gate_pass": bool(g.get("pass")),
            "gate_n_reasons": g.get("n_reasons", len(reasons)), "gate_kinds": kinds,
            "mrs": mrs, "mrs_reached": reached, "robust_speed": _f(s.get("robust_speed_mps")), "dash_speed": dash_speed,
            "dash_time_s": t, "dash_crossed": bool(dash.get("crossed_all")), "dash_fallback": dash_fallback,
            "degradation": _f(s.get("degradation")), "hw_load": _f(s.get("hardware_load_index")),
            "top_speed": _f(s.get("nominal_top_speed_mps")), "cot": _f(s.get("nominal_cot")),
            "stress_retention": stress, "terrain_survival": _mean(terr),
            "track_rel_err": _mean(chain_err), "mrs_table": table, "_res": res, "_dir": str(run_dir)}


def check_envsuite(e: dict) -> list[str]:
    out = []
    table = e["mrs_table"]
    pts = {_f(c): (bool(v.get("survival")), _f(v.get("mean_vx_mps"))) for c, v in table.items() if _f(c)}
    if pts:
        m = mrs_chain(pts)
        if abs(m - e["mrs"]) > 1e-6:
            out.append(f"E MRS {e['mrs']} != recomputed {m}")
    if e["gate_pass"] != (e["gate_n_reasons"] == 0):
        out.append("E gate flag disagrees with its reason count")
    logs = Path(e["_dir"]) / "logs"
    if logs.is_dir():
        out += _check_steplogs(logs, e["_res"])
    return out


def _check_steplogs(logs: Path, res: dict) -> list[str]:
    """Survival, longest > 80 % torque run and mean forward speed, from the 50 Hz logs."""
    import numpy as np

    bad = {"survival": 0, "sat80": 0, "mean_vx": 0}
    n = 0
    for f in sorted(logs.glob("*.npz")):
        z = np.load(f, allow_pickle=False)
        meta = json.loads(str(z["meta"]))
        rep = {p["trial"]: p for p in res["scenarios"][meta["env_id"]]["points"][meta["seed"]]}
        dt = float(meta.get("policy_dt", 0.02))
        for i, tr in enumerate(meta["trials"]):
            m = z["trial_index"] == i
            p = rep.get(tr["name"])
            if p is None or not m.any():
                continue
            n += 1
            bad["survival"] += int(tr["termination"] in SURVIVE) != p.get("survival")
            ratio = z["tau_ratio"][m] > 0.8
            best = 0
            for j in range(ratio.shape[1]):
                cur = 0
                for x in ratio[:, j]:
                    cur = cur + 1 if x else 0
                    best = max(best, cur)
            bad["sat80"] += abs(best * dt - (p.get("sat80_max_run_s") or 0)) > dt + 1e-3
            seg = z["seg"][m].astype(int)
            meas = z["measure"][m] & (seg == seg.max())
            rep_vx = p.get("mean_vx_mps")
            fell = tr["termination"] not in SURVIVE
            if fell and rep_vx == 0.0:
                pass  # fell before the final (measured) segment: envsuite reports 0.0 by design
            elif meas.any() and rep_vx is not None:
                windows = [meas]
                if meta["env_id"].startswith("dash"):  # the dash averages its go segment (or the whole run)
                    allm = z["measure"][m]
                    windows += [allm] + [allm & (seg == k) for k in sorted(set(seg[allm].tolist()))]
                got = [float(z[k][m][:, 0][w].mean()) for w in windows if w.any()
                       for k in ("true_lin_vel_b", "true_lin_vel_w")]
                bad["mean_vx"] += min(abs(g - rep_vx) for g in got) > 0.01
    return [f"E step logs: {k} mismatch in {v}/{n} trials" for k, v in bad.items() if v]


# ----------------------------------------------------------------------------- O (starter-kit sweep)
def _runs(p: Path) -> list[dict]:
    return list(csv.DictReader(p.open())) if p.exists() else []


def org_block(d: Path) -> dict:
    d = Path(d)
    head = json.loads((d / "orgcheck.json").read_text(encoding="utf-8")) if (d / "orgcheck.json").exists() else {}
    flat, terr = _runs(d / "flat" / "runs.csv"), _runs(d / "terrain" / "runs.csv")
    fwd = {}
    for r in flat:
        c = _f(r.get("cmd_vx"))
        if r.get("axis") == "forward" and c and c >= SPEED_CHAIN_FROM - 1e-9:
            fwd[c] = (not _truthy(r.get("fell")) and (_f(r.get("alive_frac")) or 0) >= 1.0, _f(r.get("vx_mean")))
    return {"head": head, "flat": flat, "terrain": terr, "mrs": mrs_chain(fwd) if fwd else None,
            "mrs_reached": mrs_chain(fwd, reached=True) if fwd else None,
            "falls": sum(_truthy(r.get("fell")) for r in flat),
            "terrain_falls": sum(_truthy(r.get("fell")) for r in terr) if terr else None,
            "track_lin_exp": _mean([_f(r.get("track_lin_exp")) for r in flat]),
            "cot": _mean([_f(r.get("cot")) for r in flat]),
            "terrain_alive": _mean([_f(r.get("alive_frac")) for r in terr]) if terr else None,
            "vx_max_achieved": max((_f(r.get("vx_mean")) for r in flat if r.get("axis") == "forward"
                                    and not _truthy(r.get("fell")) and (_f(r.get("cmd_vx")) or 0) > 0
                                    and _f(r.get("vx_mean")) is not None), default=None)}


def check_org(o: dict) -> list[str]:
    h, out = o["head"], []
    pairs = [("org_falls", o["falls"], 0), ("org_runs", len(o["flat"]), 0),
             ("org_vx_max_achieved", o["vx_max_achieved"], 1e-3), ("org_cot", o["cot"], 0.01),
             ("org_track_lin_exp", o["track_lin_exp"], 1e-3)]
    if o["terrain"]:
        pairs += [("org_terrain_falls", o["terrain_falls"], 0), ("org_terrain_runs", len(o["terrain"]), 0)]
    for k, mine, tol in pairs:
        v = h.get(k)
        if v is None or mine is None:
            continue
        if abs(float(v) - float(mine)) > tol + 1e-9:
            out.append(f"O {k} {v} != recomputed {round(float(mine), 4)}")
    return out


# ----------------------------------------------------------------------------- R (sprint)
def sprint_block(path: Path) -> dict:
    doc = json.loads(Path(path).read_text(encoding="utf-8"))
    by: dict[str, list[dict]] = {}
    for r in doc["rows"]:
        by.setdefault(r["point"], []).append(r)
    pts = {}
    for name, rs in by.items():
        c = rs[0]["vx_cmd"]
        surv = all(r.get("survival") == 1 for r in rs)
        vx = _mean([_f(r.get("mean_vx_mps")) for r in rs])
        pts[name] = {"gated": rs[0]["gated"], "survival": surv, "vx": vx,
                     "retention": _mean([(r.get("survival") or 0) * min(1.0, max(0.0, _f(r.get("mean_vx_mps")) or 0.0) / c)
                                         for r in rs]),
                     "sat80_ok": all(r.get("sat80_gate_ok") for r in rs),
                     "yaw_drift_deg": max((_f(r.get("yaw_drift_deg")) or 0.0) for r in rs),
                     "self_collision": any((_f(r.get("self_collision_s")) or 0) > 0 or r.get("trunk_contact")
                                           for r in rs)}
    return {"vx_cmd": doc["vx_cmd"], "points": pts}


# ----------------------------------------------------------------------------- combine
def combine(name: str, e: dict | None, o: dict | None, r: dict | None) -> dict:
    gate, checks, terms = [], [], {}
    if e:
        if not e["gate_pass"]:
            top = sorted(e["gate_kinds"].items(), key=lambda kv: -kv[1])[:3]
            gate.append("E gate: " + "; ".join(f"{k} x{v}" for k, v in top))
        checks += check_envsuite(e)
    if o:
        if o["falls"]:
            gate.append(f"O flat sweep: {o['falls']} fall(s)")
        checks += check_org(o)
    if r:
        for p, v in r["points"].items():
            if v["gated"] and not v["survival"]:
                gate.append(f"R sprint {p}: fell")
        nom = r["points"].get("nominal")
        if nom and not nom["sat80_ok"]:
            gate.append("R sprint nominal: torque > 80 % for > 0.1 s")
    # physical plausibility
    for label, v in (("E MRS", e and e["mrs"]), ("E top speed", e and e["top_speed"]),
                     ("O vx achieved", o and o["vx_max_achieved"])):
        if v and v > CEIL * 1.05:
            checks.append(f"{label} {v:.2f} m/s > free-wheel speed {CEIL:.2f}: legs pushing or a sim exploit")

    # speed
    mrs = [x for x in (e and e["mrs_reached"], o and o["mrs_reached"]) if x is not None]
    reliable = min(mrs) if mrs else None
    if reliable is not None:
        parts = [min(1.0, reliable / CEIL)]
        if e:
            parts.append(min(1.0, e["dash_speed"] / CEIL))
        terms["speed"] = sum(parts) / len(parts)
    # robustness
    ret = list(e["stress_retention"]) if e else []
    if r:
        ret += [v["retention"] for v in r["points"].values() if v["retention"] is not None]
    if ret:
        terms["robust"] = 0.5 * (sum(ret) / len(ret)) + 0.5 * min(ret)
    # tracking
    tr = []
    if o and o["track_lin_exp"] is not None:
        tr.append(o["track_lin_exp"])
    if e and e["track_rel_err"] is not None:
        tr.append(max(0.0, 1.0 - e["track_rel_err"] / MRS_TOL))
    if tr:
        terms["tracking"] = sum(tr) / len(tr)
    # terrain
    te = [x for x in ((o and o["terrain_alive"]), (e and e["terrain_survival"])) if x is not None]
    if te:
        terms["terrain"] = sum(te) / len(te)
    # efficiency
    ef = []
    if o and o["cot"] is not None:
        ef.append(1.0 / (1.0 + o["cot"]))
    if e and e["hw_load"] is not None:
        ef.append(1.0 / (1.0 + e["hw_load"]))
    if ef:
        terms["efficiency"] = sum(ef) / len(ef)

    wsum = sum(WEIGHTS[k] for k in terms)
    score = 100.0 * sum(WEIGHTS[k] * v for k, v in terms.items()) / wsum if wsum else 0.0
    rp = (r or {}).get("points", {})
    return {
        "policy": name, "gate": "FAIL" if gate else ("pass" if (e and o and r) else "incomplete"),
        "score": round(score, 1), "missing": ",".join(k for k, v in (("E", e), ("O", o), ("R", r)) if not v),
        **{f"t_{k}": (round(terms[k], 3) if k in terms else None) for k in WEIGHTS},
        "reliable_speed": reliable, "mrs_E": e and e["mrs"], "mrs_O": o and o["mrs"],
        "dash_s": e and e["dash_time_s"], "robust_speed_E": e and e["robust_speed"],
        "O_falls": o and o["falls"], "O_terrain_falls": o and o["terrain_falls"],
        "O_vx_achieved": o and o["vx_max_achieved"], "O_cot": o and (round(o["cot"], 3) if o["cot"] else None),
        "R_sprint_vx": rp.get("nominal", {}).get("vx"), "R_worst_retention": (round(min(
            v["retention"] for v in rp.values()), 3) if rp else None),
        "R_combined_worst_survives": rp.get("combined_worst", {}).get("survival"),
        "R_yaw_drift_deg": rp.get("nominal", {}).get("yaw_drift_deg"),
        "E_suite": e and e["suite"],
        "gate_reasons": " | ".join(gate), "checks": " | ".join(checks) or "ok",
    }


def table(entries: list[tuple[str, str, str, str]]) -> list[dict]:
    rows = []
    for name, ed, od, rj in entries:
        e = envsuite_block(Path(ed)) if ed not in ("", "-") else None
        o = org_block(Path(od)) if od not in ("", "-") else None
        r = sprint_block(Path(rj)) if rj not in ("", "-") else None
        rows.append(combine(name, e, o, r))
    rows.sort(key=lambda x: ({"pass": 0, "incomplete": 1, "FAIL": 2}[x["gate"]], -x["score"]))
    for i, x in enumerate(rows, 1):
        x["rank"] = i
    return rows


def render(rows: list[dict]) -> str:
    cols = ["rank", "policy", "gate", "missing", "score", "t_speed", "t_robust", "t_tracking", "t_terrain", "t_efficiency",
            "reliable_speed", "mrs_E", "mrs_O", "dash_s", "O_falls", "R_sprint_vx", "R_worst_retention"]
    fmt = lambda v: "-" if v is None else (f"{v:.3g}" if isinstance(v, float) else str(v))
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    lines += ["| " + " | ".join(fmt(r.get(c)) for c in cols) + " |" for r in rows]
    for r in rows:
        if r["gate_reasons"] or r["checks"] != "ok":
            lines.append(f"- {r['policy']}: gate: {r['gate_reasons'] or 'pass'}; checks: {r['checks']}")
    return "\n".join(lines)


# ----------------------------------------------------------------------------- CLI
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("sprint", help="run the sprint stress points (R) for one policy")
    s.add_argument("--policy", required=True)
    s.add_argument("--out", required=True)
    s.add_argument("--vx", type=float, default=3.0)
    s.add_argument("--seeds", default="0,1,2")
    s.add_argument("--points", default="", help=f"comma list from: {', '.join(SPRINT_POINTS)}")
    s.add_argument("--suite", default=None)
    s.add_argument("--workers", type=int, default=1, help="parallel processes (about 0.5 GB each)")
    t = sub.add_parser("table", help="combine E / O / R into one ranked table")
    t.add_argument("--entry", action="append", required=True, help="NAME:ENVSUITE_DIR:ORGCHECK_DIR:SPRINT_JSON")
    t.add_argument("--csv")
    t.add_argument("--json")
    a = ap.parse_args(argv)
    if a.cmd == "sprint":
        run_sprint(a.policy, Path(a.out), vx=a.vx, seeds=tuple(int(x) for x in a.seeds.split(",")),
                   points=[p for p in a.points.split(",") if p] or None, suite=a.suite, workers=a.workers)
        return 0
    ents = []
    for spec in a.entry:
        parts = spec.split(":")
        if len(parts) != 4:
            ap.error(f"--entry needs NAME:E:O:R, got {spec!r}")
        ents.append(tuple(parts))
    rows = table(ents)
    print(render(rows))
    if a.csv:
        with open(a.csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    if a.json:
        Path(a.json).write_text(json.dumps(rows, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
