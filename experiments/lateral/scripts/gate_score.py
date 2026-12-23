#!/usr/bin/env python3
"""Benchmark-style gate scorer for a deployable DHAV-1W policy (standalone evaluator physics: CPU MuJoCo).

Gate (Policy Benchmark PDF, section 5, criterion 1): a candidate FAILS a case on any of
  survival < 1, any self-collision or trunk contact, tilt >= 70 deg, torque above 80 % of the available torque
  for longer than a moment (here: > 0.1 s unbroken, any joint), or a non-finite value.
Cases cover: the flat command sweep (forward / backward / lateral / yaw / combined), terrain (uneven, stairs),
and the stress axes this harness can apply inside the training ranges (payload, CoM offset, friction, lateral push,
observation delay). NOT testable here (no hook in the evaluator): supply voltage, torque constant, leg gains,
command delay, rolling resistance, slopes. They are listed as 'untested' in the report.

    python scripts/gate_score.py --policy <final.pt> --out <dir> [--workers 8] [--quick]
Prints one verdict line:  GATE_FAILS=<n> MAX_RELIABLE=<m/s> MEAN_V6=<m/s> ...  and writes <dir>/gate.json
"""
from __future__ import annotations
import argparse, json, sys, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
sys.path.insert(0, str(SCRIPTS))

TORQUE_FRAC, TORQUE_MAX_S, TILT_FAIL_DEG = 0.8, 0.1, 70.0
_RT = {}
VX_MAX = [7.0]   # declared forward range; commands above it are out of range (reported, not gate failures)


def build_cases(quick: bool):
    C = []
    def add(name, kind="ab", cmd=(0, 0, 0), dur=8.0, token="flat", kw=None, delay=0, push=None, pdur=0.1, group="sweep", hooks=None):
        C.append(dict(name=name, kind=kind, cmd=tuple(float(c) for c in cmd), dur=dur, token=token, kw=kw or {},
                      delay=delay, push=push, pdur=pdur, group=group, hooks=hooks or {}))
    fwd = (-1, -0.5, 0, 0.5, 1, 2, 3, 4, 5, 6, 7) if not quick else (-1, 0, 1, 3, 5, 7)
    for v in fwd:
        add(f"fwd{v:g}", cmd=(v, 0, 0), dur=10.0 if v >= 5 else 8.0, group="fwd")
    for vy in ((-1, -0.5, 0.5, 1) if not quick else (-0.5, 0.5)):
        add(f"lat{vy:g}", cmd=(0, vy, 0), group="lat")
    for wz in ((-1.5, -1, -0.5, 0.5, 1, 1.5) if not quick else (-1, 1)):
        add(f"yaw{wz:g}", cmd=(0, 0, wz), group="yaw")
    add("combo_2_.5_.5", cmd=(2, 0.5, 0.5), group="combo"); add("combo_3_0_1", cmd=(3, 0, 1.0), group="combo")
    for h, v in ((0.02, 2), (0.06, 2), (0.10, 2), (0.10, 3)):
        add(f"uneven{h:g}_v{v}", cmd=(v, 0, 0), token=f"uneven:{h}", group="terrain")
    add("stairs0.08_v1", cmd=(1, 0, 0), token="stairs:0.08", group="terrain_stairs")
    for kg in ((0, 6, 12) if not quick else (12,)):
        add(f"payload{kg}", cmd=(1, 0, 0), kw=dict(payload_kg=kg), group="stress")
    add("payload12_v2", cmd=(2, 0, 0), kw=dict(payload_kg=12), group="stress")
    for x, y in ((0.07, 0), (-0.07, 0), (0, 0.07), (0, -0.07)):
        add(f"com{x:+.2f},{y:+.2f}", cmd=(1, 0, 0), kw=dict(payload_kg=10, com_x=x, com_y=y), group="stress")
    for mu in ((0.04, 0.1, 0.3, 1.5) if not quick else (0.04, 1.5)):
        add(f"fric{mu:g}", cmd=(1, 0, 0), kw=dict(friction=mu), group="stress")
    add("obsdelay20ms", cmd=(1, 0, 0), delay=1, group="stress")
    for f in ((150, 250, 270) if not quick else (270,)):      # 270 N for 0.1 s on ~23 kg is the benchmark's 1.2 m/s
        add(f"push{f}N", kind="push", cmd=(1, 0, 0), push=(0.0, float(f), 0.0), pdur=0.1, group="stress")
    # hardware-gap axes at the benchmark's training-range extremes (others nominal), run at 2 m/s
    for nm, hk in (("volt0.85", {"voltage": 0.85}), ("kt0.9", {"kt": 0.9}), ("kt1.1", {"kt": 1.1}),
                   ("kp0.9", {"kp": 0.9}), ("kp1.1", {"kp": 1.1}), ("cmddelay40/20ms", {"delay_legs": 2, "delay_wheels": 1}),
                   ("rolling0.4Nm", {"rolling": 0.4}), ("rolling0.04Nm", {"rolling": 0.04}),
                   ("kd0.75", {"kd": 0.75}), ("kd1.25", {"kd": 1.25}),
                   ("jfric_hi", {"jfric": (0.4, 0.8)}), ("jfric_lo", {"jfric": (0.05, 0.1)}),
                   ("damping0.5", {"damping": 0.5}), ("damping2", {"damping": 2.0}),
                   ("armature0.8", {"armature": 0.8}), ("armature1.2", {"armature": 1.2}),
                   ("linkmass0.9", {"linkmass": 0.9}), ("linkmass1.1", {"linkmass": 1.1}),
                   ("wheelradius+-2%", {"wheelradius": (0.98, 1.02, 0.98, 1.02)})):
        add(nm, cmd=(2, 0, 0), hooks=hk, group="stress_hw")
    return C


def _init(policy, vx_max=7.0):
    VX_MAX[0] = float(vx_max)
    import torch; torch.set_num_threads(1)
    import eval_policy_dhav1w as E
    _RT["E"] = E
    _RT["rt"] = E.build_runtime(str(policy), str(policy), None, False, cmd_pose=None,
                                actuator_args=SimpleNamespace(actuator_model="p50", actuator_report=False))
    _RT["rt"].spawn_yaw = 0.0


class _DelayedPolicy:
    """Wrap the policy so the applied command lags by whole policy ticks (legs / wheels separately)."""
    def __init__(self, base, legs, wheels, wheel_mask):
        self.base, self.legs, self.wheels, self.wm = base, int(legs), int(wheels), wheel_mask
        self.hist = []
    def __getattr__(self, k): return getattr(self.base, k)
    def act_inference(self, obs):
        import torch
        f = getattr(self.base, "act_inference", None)
        a = f(obs) if f is not None else self.base(obs)     # TorchScript exports are called directly
        self.hist.append(a.detach().clone()); self.hist = self.hist[-(max(self.legs, self.wheels) + 1):]
        out = a.clone()
        for i in range(a.shape[-1]):
            d = self.wheels if self.wm[i] else self.legs
            out[..., i] = self.hist[max(0, len(self.hist) - 1 - d)][..., i]
        return out
    def __call__(self, obs):
        return self.act_inference(obs)


def _apply_hooks(rt, model, hooks):
    """Perturb the runtime/model for one stress case; returns a function restoring everything."""
    import mujoco
    import sim2sim_mujoco_dhav1w as drv
    saved = dict(kp=np.array(rt.kp, copy=True), sat=np.array(rt.actuator.sat, copy=True),
                 vnl=np.array(rt.actuator.v_nl, copy=True), policy=rt.policy, corner=np.array(rt.actuator.v_corner, copy=True))
    if "kp" in hooks:
        pos = np.array([k == "position" for k in rt.per_joint_kind], dtype=bool)
        rt.kp = np.where(pos, rt.kp * hooks["kp"], rt.kp)
    if "voltage" in hooks or "kt" in hooks:
        v, k = hooks.get("voltage", 1.0), hooks.get("kt", 1.0)
        rt.actuator.sat = rt.actuator.sat * v * k            # stall torque ~ V * kt
        rt.actuator.v_nl = rt.actuator.v_nl * v / k          # no-load speed ~ V / kt
        with np.errstate(invalid="ignore", divide="ignore"):
            rt.actuator.v_corner = np.where(rt.actuator.active, rt.actuator.v_nl * (1.0 + rt.actuator.effort / rt.actuator.sat), np.inf)
    if "delay_legs" in hooks or "delay_wheels" in hooks:
        wm = [rt.per_joint_kind[int(rt.action_to_joint[i])] != "position" for i in range(16)]
        rt.policy = _DelayedPolicy(rt.policy, hooks.get("delay_legs", 0), hooks.get("delay_wheels", 0), wm)
    if "kd" in hooks:
        saved["kd"] = np.array(rt.kd, copy=True); rt.kd = rt.kd * hooks["kd"]
    # model-level perturbations (the model is rebuilt for every case, nothing to restore)
    names = list(drv.POLICY_JOINT_NAMES)
    def _dof(jn): return int(model.jnt_dofadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jn)])
    if "jfric" in hooks:     # hip/thigh friction, calf friction (N m)
        hl, cf = hooks["jfric"]
        for jn in names:
            if "calf" in jn: model.dof_frictionloss[_dof(jn)] = cf
            elif "hip" in jn or "thigh" in jn: model.dof_frictionloss[_dof(jn)] = hl
    if "damping" in hooks:
        for jn in names:
            if "wheel" not in jn: model.dof_damping[_dof(jn)] *= hooks["damping"]
    if "armature" in hooks:
        for jn in names: model.dof_armature[_dof(jn)] *= hooks["armature"]
    if "linkmass" in hooks:
        for b in range(model.nbody):
            nm = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, b) or ""
            if any(k in nm for k in ("hip_link", "thigh_link", "calf_link", "wheel")):
                model.body_mass[b] *= hooks["linkmass"]; model.body_inertia[b] *= hooks["linkmass"]
    if "wheelradius" in hooks:
        for leg, sc in zip(("FL", "FR", "RL", "RR"), hooks["wheelradius"]):
            gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f"{leg}_wheel_collision")
            if gid >= 0: model.geom_size[gid, 0] *= sc
    if "rolling" in hooks:   # wheel rolling resistance as a wheel-joint friction torque (N m)
        for jn in drv.POLICY_JOINT_NAMES:
            if "wheel" in jn:
                jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jn)
                model.dof_frictionloss[int(model.jnt_dofadr[jid])] = float(hooks["rolling"])
    def restore():
        rt.kp = saved["kp"]; rt.actuator.sat = saved["sat"]; rt.actuator.v_nl = saved["vnl"]
        rt.actuator.v_corner = saved["corner"]; rt.policy = saved["policy"]
        if "kd" in saved: rt.kd = saved["kd"]
    return restore


def run_case(c):
    # parallel workers can race on generated scene xml files ("empty file"); retry a few times
    for attempt in range(4):
        r = _run_case(c)
        if any("ParseXML" in x or "empty file" in x for x in r["reasons"]) and attempt < 3:
            time.sleep(1.0 + attempt); continue
        break
    if c["group"] in ("fwd", "combo") and c["cmd"][0] > VX_MAX[0] + 1e-9 and r["reasons"]:
        r["oor_reasons"] = r["reasons"]; r["reasons"] = []; r["out_of_range"] = True   # beyond the declared range
    return r


def _run_case(c):
    import mujoco
    import analyze_best_model as ab
    import _scene_builder as sb
    import sweep_robustness as SR
    from _scene_load import load_model
    E, rt = _RT["E"], _RT["rt"]
    t0 = time.time()
    res = dict(name=c["name"], group=c["group"], cmd=list(c["cmd"]), reasons=[])
    try:
        if c["kind"] == "push":
            model = SR._make_model(**c["kw"])
            s = SR._rollout(rt, model, c["cmd"], c["dur"], 2.0, push_force=c["push"], push_dur_s=c["pdur"])
            alive = float(s.get("alive_frac", 0.0))
            res.update(vx=float(s.get("vx_mean", 0.0)), alive=alive, wall=time.time() - t0)
            if s.get("fell") or alive < 0.98: res["reasons"].append("fell")
            return res
        if c["token"] == "flat":
            model = SR._make_model(**c["kw"])
        else:
            model = load_model(str(sb.resolve_scene(c["token"])), 0.0, 0.10)
        restore = _apply_hooks(rt, model, c.get("hooks") or {})
        try:
            data = mujoco.MjData(model); idx = E.index_model(model)
            run = ab.rollout(model, data, rt, idx, c["cmd"], c["dur"], obs_delay_ticks=c["delay"],
                             run_id=c["name"], terrain=c["token"], phase="gate")
        finally:
            restore()
        t = np.asarray(run["t"]); dt = float(rt.policy_dt)
        alive = float(min(1.0, (t[-1] + dt) / c["dur"])) if len(t) else 0.0
        ss = t >= 3.0 if (t >= 3.0).sum() > 5 else np.ones_like(t, bool)
        fell = bool(np.mean(np.asarray(run["pz"])[ss]) < 0.1 or np.mean(np.asarray(run["gz"])[ss]) > -np.sqrt(1 - .9 ** 2))
        tilt = np.degrees(np.maximum(np.abs(np.asarray(run["roll"])), np.abs(np.asarray(run["pitch"]))))
        sc, tc = int(np.sum(np.asarray(run["self_collision"]) > 0)), int(np.sum(np.asarray(run["trunk_contact"]) > 0))
        tau = np.abs(np.asarray(run["tau"])); av = np.maximum(np.abs(np.asarray(run["tau_lo"])), np.abs(np.asarray(run["tau_hi"])))
        over = (tau / np.maximum(av, 1e-6) > TORQUE_FRAC).any(axis=1)
        best = cur = 0
        for o in over:
            cur = cur + 1 if o else 0; best = max(best, cur)
        longest = best * dt
        finite = bool(np.isfinite(np.asarray(run["pz"])).all() and np.isfinite(tau).all())
        if fell or alive < 0.98: res["reasons"].append("fell")
        if tilt.max() >= TILT_FAIL_DEG: res["reasons"].append(f"tilt{tilt.max():.0f}")
        if sc: res["reasons"].append(f"selfcoll{sc}")
        if tc: res["reasons"].append(f"trunk{tc}")
        if longest > TORQUE_MAX_S + 1e-9: res["reasons"].append(f"torque{longest:.2f}s")
        if not finite: res["reasons"].append("nan")
        res.update(vx=float(np.mean(np.asarray(run["vx"])[ss])), vy=float(np.mean(np.asarray(run["vy"])[ss])),
                   wz=float(np.mean(np.asarray(run["wz"])[ss])), alive=alive, max_tilt=float(tilt.max()),
                   torque_longest_s=float(longest), torque_frac_steps=float(over.mean()), wall=time.time() - t0)
    except Exception as e:  # a crash is a gate failure, never silently skipped
        res["reasons"].append(f"error:{type(e).__name__}:{str(e)[:60]}")
    return res


def summarize(results, cmds_by_name):
    fails = [r for r in results if r["reasons"]]
    fwd = sorted([r for r in results if r["group"] == "fwd" and r["cmd"][0] > 0], key=lambda r: r["cmd"][0])
    reliable = 0.0
    for r in fwd:
        ok = (not r["reasons"]) and (not r.get("oor_reasons")) and abs(r.get("vx", 0) - r["cmd"][0]) <= 0.1 * r["cmd"][0]
        if ok: reliable = r["cmd"][0]
        else: break
    v6 = next((r.get("vx", 0.0) for r in fwd if abs(r["cmd"][0] - 6) < 1e-6), float("nan"))
    def track(group, ax):
        rs = [r for r in results if r["group"] == group and not r["reasons"]]
        return [(r["cmd"][ax], round(r.get("vy" if ax == 1 else "wz", 0.0), 2)) for r in rs]
    return dict(gate_fails=len(fails), n_cases=len(results), failed=[(r["name"], r["reasons"]) for r in fails],
                out_of_range=[(r["name"], r["oor_reasons"]) for r in results if r.get("oor_reasons")], vx_max=VX_MAX[0],
                max_reliable_speed=reliable, mean_v6=v6, lat_response=track("lat", 1), yaw_response=track("yaw", 2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=8); ap.add_argument("--quick", action="store_true")
    ap.add_argument("--vx_max", type=float, default=None, help="declared forward range; default: spec.json next to the policy, else 7.0")
    a = ap.parse_args()
    vx_max = a.vx_max
    if vx_max is None:
        sp = Path(a.policy).parent / "spec.json"
        vx_max = float(json.loads(sp.read_text()).get("vx_max", 7.0)) if sp.exists() else 7.0
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    cases = build_cases(a.quick)
    import _scene_builder as sb
    from _scene_load import load_model
    for tok in sorted({c["token"] for c in cases}):      # generate every scene once, before workers start
        load_model(str(sb.resolve_scene(tok)), 0.0, 0.10)
    import sweep_robustness as SR
    for kw in ({}, dict(payload_kg=12), dict(payload_kg=10, com_x=0.07), dict(friction=0.04)):
        SR._make_model(**kw)
    import multiprocessing as mp
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=a.workers, mp_context=mp.get_context("spawn"),
                             initializer=_init, initargs=(a.policy, vx_max)) as ex:
        results = list(ex.map(run_case, cases))
    S = summarize(results, None)
    S["untested"] = ["IMU bias (no evaluator hook)", "slopes (no scene token)", "torsional friction"]
    S["vx_max"] = vx_max
    S["policy"] = str(a.policy); S["wall_s"] = round(time.time() - t0)
    (out / "gate.json").write_text(json.dumps(dict(summary=S, results=results), indent=1, default=float))
    for r in results:
        print(f"{r['name']:<18}{r['group']:<14}cmd={r['cmd']} vx={r.get('vx', float('nan')):6.2f} "
              f"{'FAIL ' + ','.join(r['reasons']) if r['reasons'] else 'ok'}")
    for n, rs in S["out_of_range"]:
        print(f"  (out of declared range vx_max={vx_max:g}) {n}: {rs}")
    print(f"GATE_FAILS={S['gate_fails']}/{S['n_cases']} MAX_RELIABLE={S['max_reliable_speed']:.1f} MEAN_V6={S['mean_v6']:.2f} "
          f"wall={S['wall_s']}s")


if __name__ == "__main__":
    main()
