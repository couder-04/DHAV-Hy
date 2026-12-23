"""Probes F-J (plan file 00, section 1) in the CPU evaluator, on top of its own trial runner.

F  hands-off long dash   : straight full-stick command for 30 s from a 1 s standing start; 0 and 10 kg
                           -> heading-rate bias (true yaw), lateral offset at 100 m, falls
G  driven dash           : 100 m from a 1 s standing start with a lane driver, then a stop command for 6 s
                           (a) the suite's driver, (b) a "human" driver: 0.2 s delay, gain error, 0.35 rad/s limit
                           -> 100 m time, lane exits (|y| > 2.5 m), falls, mean |driver yaw command|, stopping distance
H  yaw step at speed     : hold v, then a yaw-rate step for 2 s, at v = 1, 2, 4, 6 m/s and steps 0.1 / 0.2 / 0.35
                           -> steady gain (last 1 s), rise time to 63 %, overshoot, falls
I  command switches      : 7->0, 7->3, 3->7, 6->turn 0.3, stop-go-stop, with and without 10 kg
                           -> falls, peak pitch, stopping distance
J  standing              : 10 s at zero command, then a 250 N side push for 0.2 s, then 3 s
                           -> falls, creep (horizontal drift while standing)

Local settings as for copykit.gap_probe (PROBE_ROOT, ROBOT_ASSETS_DIR, PROBE_TOOLS). Seeds 0-2 select, 3-5 report.

  $PY -m copykit.probes --policy <export>/final.pt --tests FGHIJ --out <dir> [--seeds 0,1,2] [--workers 6]
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

FALL = ("tilt", "base_height", "trunk_contact", "sim_unstable")
LANE_HALF = 2.5
_H = {}
# Physics engine: "org" = the organisers' starter-kit simulator (copykit.orgsim, default since 14 Nov: the team
# suite has no wheel rolling resistance and reads ~0.8 m/s fast at top speed); "suite" = the team suite (old numbers).
ENGINE = os.environ.get("PROBE_ENGINE", "org")


def _init(policy_path: str):
    if ENGINE == "org":
        from copykit import orgsim
        _H["rt"] = orgsim.load_policy(policy_path)
        return
    os.environ["PROBE_POLICIES"] = f"p={policy_path}"
    sys.path.insert(0, os.environ["PROBE_TOOLS"])
    import gait_probe as G
    G._init()
    _H["G"] = G


class HumanDriver:
    """0.2 s reaction delay, a gain error drawn per run, and the stick limited to 0.35 rad/s."""

    def __init__(self, seed: int, delay_steps: int = 10):
        rng = np.random.default_rng(1000 + seed)
        self.gain = float(rng.uniform(0.8, 1.2))
        self.buf = [0.0] * delay_steps

    def __call__(self, y, yaw, wz_max=1.0, **kw):
        want = float(np.clip(-0.3 * y, -0.35, 0.35))
        err = (want - yaw + math.pi) % (2 * math.pi) - math.pi
        cmd = float(np.clip(1.5 * self.gain * err, -0.35, 0.35))
        self.buf.append(cmd)
        return self.buf.pop(0)


def _simulate_org(job: dict):
    from copykit import orgsim
    j = dict(job)
    if job.get("driver") == "human":
        j["_driver_fn"] = HumanDriver(int(job["seed"]))
    elif job.get("driver"):
        j["_driver_fn"] = orgsim.suite_driver
    if job.get("plane_friction") is not None:
        raise SystemExit("plane_friction is a suite-engine test option")
    return orgsim.run_job(_H["rt"], j)


def run(job: dict) -> dict:
    if ENGINE == "org":
        log = _simulate_org(job)
    else:
        log = _simulate_suite(job)
    return analyse(job, log)


def _simulate_suite(job: dict):
    G = _H["G"]
    from envsuite.run import effective_contract
    from envsuite.scenarios import Payload, Push, Segment, Trial, get_env, resolve_trial, trial_terrain
    import envsuite.sim as SIM
    from envsuite.sim import Robot, apply_hw_limits, build_model, run_trial
    from envsuite.steplog import StepRecorder
    from envsuite.suites import CommandLimits
    from dataclasses import replace

    cfg, prof = G._W["cfg"], G._W["prof"]
    p = G._policy("p")
    contract, _ = effective_contract(p.contract, prof, None)
    seed = int(job["seed"])
    segs = [Segment(float(d), vx=float(vx), wz=float(wz), settle=0.0, label=lab) for d, vx, wz, lab in job["segs"]]
    pushes = [Push(force=tuple(f), duration=float(dur), t=float(t)) for t, f, dur in job.get("pushes", [])]
    payload = Payload(mass=10.0, pos=tuple(job.get("payload_pos", (0.0, 0.0, 0.07)))) if job.get("payload") else None
    terrain = None
    if job.get("field_seed") is not None:                  # hidden gate course (copykit.gate_course)
        from copykit.gate_course import field_terrain
        terrain = field_terrain(int(job["field_seed"]))
    elif job.get("plane_friction") is not None:            # (sliding, torsional, rolling) on a flat plane
        from envsuite.terrain import Terrain
        terrain = Terrain(plane_friction=tuple(float(x) for x in job["plane_friction"]))
    base = "dash_standing" if job.get("dash") else "cmd_sweep_flat"
    env = get_env(base)
    if job.get("dash"):
        env = replace(env, command_mode="absolute", extra={**env.extra, "driver": bool(job.get("driver"))})
    t0 = Trial(job["test"], segs, pushes=pushes, payload=payload, terrain=terrain, meta={"cmd": [segs[1].vx if len(segs) > 1 else 0.0, 0.0, 0.0],
                                                                        "wz_max": 1.0})
    trial = resolve_trial(env, t0, CommandLimits(vx_max=8.0).scale(), mrs=8.0)
    model = build_model(cfg, env, trial.payload, profile=prof, joint_names=contract.joint_names,
                        terrain=trial_terrain(env, trial))
    c_hw = apply_hw_limits(contract, prof)
    rec = StepRecorder(model, Robot(model, c_hw), c_hw)
    orig_driver = SIM.driver_yaw_rate
    if job.get("driver") == "human":
        SIM.driver_yaw_rate = HumanDriver(seed)
    try:
        log = run_trial(model, env, trial, p, contract, rng_seed=seed, profile=prof, recorder=rec)
    finally:
        SIM.driver_yaw_rate = orig_driver
    return log


def analyse(job: dict, log) -> dict:
    s = log.steps
    t = np.asarray(s["t"], dtype=float)
    out = {k: v for k, v in job.items() if k != "segs"}
    out.update(term=log.termination, fell=log.termination in FALL, t_end=float(t[-1]) if len(t) else 0.0)
    if len(t) < 5:
        return out
    pos = np.asarray(s["base_pos"], dtype=float)
    v = np.asarray(s["true_lin_vel_b"], dtype=float)
    w = np.asarray(s["true_ang_vel_b"], dtype=float)
    rpy = np.asarray(s["true_rpy"], dtype=float)
    cmd = np.asarray(s["cmd"], dtype=float)
    yaw = np.unwrap(rpy[:, 2])
    out["peak_pitch_deg"] = float(np.degrees(np.abs(rpy[:, 1]).max()))
    if job.get("trace"):
        np.savez(job["trace"], t=t, pos=pos, v=v, w=w, rpy=rpy, cmd=cmd,
                 act=np.asarray(s["action_raw"], dtype=float), q=np.asarray(s["obs_q"], dtype=float))
    kind = job["test"][0]
    if kind in "ABCDL":
        _abcd(job, s, t, pos, v, w, out)
    elif kind in "FG":
        i0 = min(int(np.searchsorted(t, job["segs"][0][0])), len(t) - 1)   # trial may end before the stand is over
        dx = pos[:, 0] - pos[i0, 0]
        hit = np.nonzero(dx >= 100.0)[0]
        j = int(hit[0]) if hit.size else len(t) - 1
        out.update(t_100=float(t[j] - t[i0]) if hit.size else float("nan"), y_100=float(pos[j, 1] - pos[i0, 1]),
                   y_max=float(np.abs(pos[i0:j + 1, 1] - pos[i0, 1]).max()),
                   lane_exit=bool(np.abs(pos[i0:j + 1, 1] - pos[i0, 1]).max() > LANE_HALF),
                   vx_mean=float(v[i0:j + 1, 0].mean()))
        moving = (t > t[i0] + 3.0) & (np.arange(len(t)) <= j)
        if moving.sum() > 50:
            out["yaw_rate_bias"] = float((yaw[moving][-1] - yaw[moving][0]) / (t[moving][-1] - t[moving][0]))
        if kind == "G":
            out["driver_effort"] = float(np.abs(cmd[i0:j + 1, 2]).mean())
            stop = np.nonzero((cmd[:, 0] == 0.0) & (t > t[i0] + 1.0))[0]
            if stop.size:
                k = stop[0]
                still = np.nonzero(np.abs(v[k:, 0]) < 0.1)[0]
                out["stop_dist"] = float(np.hypot(*(pos[k + (still[0] if still.size else len(t) - 1 - k), :2] - pos[k, :2])))
                out["stop_time"] = float(t[k + still[0]] - t[k]) if still.size else float("nan")
    elif kind == "H":
        t_step = sum(sg[0] for sg in job["segs"][:-2])
        wz = job["segs"][-2][2]
        m = (t >= t_step) & (t < t_step + 2.0)
        r = w[m, 2]
        tt = t[m] - t_step
        if r.size > 50:
            steady = float(r[tt >= 1.0].mean())
            out["gain"] = steady / wz
            above = np.nonzero(r >= 0.63 * steady)[0] if steady > 0 else np.array([])
            out["rise_s"] = float(tt[above[0]]) if above.size else float("nan")
            out["overshoot"] = float(r.max() / steady - 1.0) if steady > 0.05 else float("nan")   # only for a real response
    elif kind == "I":
        zero = np.nonzero((cmd[:, 0] == 0.0) & (t > 2.0))[0]
        if zero.size:
            k = zero[0]
            still = np.nonzero(np.abs(v[k:, 0]) < 0.1)[0]
            out["stop_dist"] = float(np.hypot(*(pos[k + (still[0] if still.size else len(t) - 1 - k), :2] - pos[k, :2])))
    elif kind == "J":
        m = t < 10.0
        out["creep_m"] = float(np.hypot(*(pos[m][-1, :2] - pos[m][0, :2])))
    return out


SPEEDS_A = [1.0, 2.0, 2.5, 3.0, 3.25, 3.5, 3.75, 4.0, 4.25, 4.5, 5.0, 5.5, 6.0, 7.0]


def _cmd_segs(v, wz=0.0, stand=0.1, ramp=2.0, hold=9.0):
    """gap_probe's schedule: a short stand, ramp at half command, then hold; measured from 3 s into the hold."""
    return [(stand, 0, 0, "stand"), (ramp, 0.5 * v, 0.5 * wz, "ramp"), (hold, v, wz, "cmd")]


def _max_run(mask):
    best = cur = 0
    for m in mask:
        cur = cur + 1 if m else 0
        best = max(best, cur)
    return best * 0.02


def _abcd(job, s, t, pos, v, w, out):
    """Tests A-D metrics, as gap_probe / gait_probe report them (window from 3 s into the hold)."""
    stand, ramp = job["segs"][0][0], job["segs"][1][0]
    i0 = min(int(np.searchsorted(t, stand)), len(t) - 1)
    out["vx_peak"] = float(v[:, 0].max())
    win = t >= stand + ramp + 3.0
    if win.sum() < 50:
        win = t >= stand + ramp
    if win.sum() < 25:
        out.update(vx_ach=float("nan"), n_win=int(win.sum()))
        return
    q = np.asarray(s["obs_q"], dtype=float)[win]
    ratio = np.asarray(s["tau_ratio"], dtype=float)[win]
    dq = np.asarray(s["true_dq"], dtype=float)[win]
    thigh, calf, wheel = [1, 5, 9, 13], [2, 6, 10, 14], [3, 7, 11, 15]
    leg = [i for i in range(16) if i not in wheel]
    qt = q[:, thigh] - q[:, thigh].mean(axis=0)
    stroke = float(np.mean(np.percentile(qt, 95, axis=0) - np.percentile(qt, 5, axis=0)))
    freq = float("nan")
    if len(qt) >= 100 and stroke > 0.03:
        spec = (np.abs(np.fft.rfft(qt * np.hanning(len(qt))[:, None], axis=0)) ** 2).sum(axis=1)
        f = np.fft.rfftfreq(len(qt), 0.02)
        band = (f >= 0.5) & (f <= 12.0)
        freq = float(f[band][np.argmax(spec[band])])
    out.update(n_win=int(win.sum()), vx_ach=float(v[win, 0].mean()), vx_std=float(v[win, 0].std()),
               vy=float(v[win, 1].mean()), wz_ach=float(w[win, 2].mean()), stroke=stroke, freq=freq,
               wheel_rad_s=float(np.abs(dq[:, wheel]).mean()),
               run80_leg=_max_run((ratio[:, leg] > 0.8).any(axis=1)), run80_any=_max_run((ratio > 0.8).any(axis=1)),
               y_end=float(pos[-1, 1] - pos[i0, 1]), x_end=float(pos[-1, 0] - pos[i0, 0]))


def jobs(tests: str, seeds, speeds=None) -> list[dict]:
    J = []
    for s in seeds:
        if "A" in tests:
            J += [dict(test="A_flat", vx=v, seed=s, segs=_cmd_segs(v)) for v in (speeds or SPEEDS_A)]
        if "B" in tests:
            J += [dict(test="B_turn", vx=v, wz=w, seed=s, segs=_cmd_segs(v, w)) for v in (1.0, 2.0, 3.0, 4.0, 5.0, 6.0) for w in (0.3, 0.6)]
        if "C" in tests:
            J += [dict(test="C_bump", vx=v, bump=h, seed=s, segs=_cmd_segs(v)) for h in (0.05, 0.10) for v in (2.0, 3.0, 4.0, 5.0)]
        if "L" in tests:   # strafe (vy) and strafe while moving; segs carry vy as a 5th element
            for vx, vy in ((0.0, 0.3), (0.0, -0.3), (0.0, 0.5), (0.0, -0.5), (1.0, 0.4), (1.0, -0.4), (2.0, 0.3), (2.0, -0.3)):
                J.append(dict(test="L_strafe", vx=vx, vy_cmd=vy, seed=s,
                              segs=[(0.1, 0, 0, "stand", 0.0), (2.0, 0.5 * vx, 0, "ramp", 0.5 * vy), (9.0, vx, 0, "cmd", vy)]))
        if "D" in tests:
            J += [dict(test="D_payload", vx=v, payload=True, seed=s, segs=_cmd_segs(v)) for v in (2.0, 3.0, 4.0, 5.0)]
        if "F" in tests:
            for pl in (False, True):
                J.append(dict(test="F_handsoff", seed=s, payload=pl, dash=False, driver=False,
                              segs=[(1.0, 0, 0, "stand"), (30.0, 7.0, 0, "go")]))
        if "G" in tests:
            for drv in ("suite", "human"):
                for pl in (False, True):
                    J.append(dict(test="G_driven", seed=s, payload=pl, dash=True, driver=drv,
                                  segs=[(1.0, 0, 0, "stand"), (30.0, 7.0, 0, "go"), (6.0, 0, 0, "stop")]))
        if "H" in tests:
            for v in (1.0, 2.0, 4.0, 6.0):
                for wz in (0.1, 0.2, 0.35):
                    J.append(dict(test="H_yawstep", seed=s, v=v, wz=wz,
                                  segs=[(0.1, 0, 0, "stand"), (2.0, v / 2, 0, "ramp"), (3.0, v, 0, "hold"),
                                        (2.0, v, wz, "step"), (2.0, v, 0, "after")]))
        if "I" in tests:
            seqs = {"7to0": [(0.1, 0, 0, "s"), (2.0, 3.5, 0, "r"), (4.0, 7.0, 0, "a"), (4.0, 0, 0, "b")],
                    "7to3": [(0.1, 0, 0, "s"), (2.0, 3.5, 0, "r"), (4.0, 7.0, 0, "a"), (4.0, 3.0, 0, "b")],
                    "3to7": [(0.1, 0, 0, "s"), (2.0, 1.5, 0, "r"), (3.0, 3.0, 0, "a"), (4.0, 7.0, 0, "b")],
                    "6turn": [(0.1, 0, 0, "s"), (2.0, 3.0, 0, "r"), (3.0, 6.0, 0, "a"), (3.0, 6.0, 0.3, "b")],
                    "stopgo": [(0.1, 0, 0, "s"), (3.0, 3.0, 0, "a"), (2.0, 0, 0, "b"), (3.0, 5.0, 0, "c"), (3.0, 0, 0, "d")]}
            for name, sg in seqs.items():
                for pl in (False, True):
                    J.append(dict(test=f"I_{name}", seed=s, payload=pl, segs=sg))
        if "J" in tests:
            for pl in (False, True):
                for force in (100.0, 250.0):      # 0.2 s side push: ~0.9 and ~2.2 m/s on 23 kg (training kicks <= 0.6 m/s)
                    J.append(dict(test=f"J_stand{int(force)}", seed=s, payload=pl, segs=[(13.2, 0, 0, "stand")],
                                  pushes=[(10.0, (0.0, force, 0.0), 0.2)]))
    return J


def summary(rows: list[dict]) -> dict:
    out = {}
    def grp(prefix):
        return [r for r in rows if r["test"].startswith(prefix)]
    F = grp("F_")
    if F:
        out["F"] = {"falls": sum(r["fell"] for r in F),
                    "yaw_bias_0kg": float(np.nanmean([r.get("yaw_rate_bias", np.nan) for r in F if not r["payload"]])),
                    "yaw_bias_10kg": float(np.nanmean([r.get("yaw_rate_bias", np.nan) for r in F if r["payload"]])),
                    "y100_0kg": float(np.nanmean([abs(r.get("y_100", np.nan)) for r in F if not r["payload"]])),
                    "y100_10kg": float(np.nanmean([abs(r.get("y_100", np.nan)) for r in F if r["payload"]]))}
    Gd = grp("G_")
    if Gd:
        for drv in ("suite", "human"):
            g = [r for r in Gd if r["driver"] == drv]
            out[f"G_{drv}"] = {"falls": sum(r["fell"] for r in g), "lane_exits": sum(bool(r.get("lane_exit")) for r in g),
                               "t_100": float(np.nanmean([r.get("t_100", np.nan) for r in g])),
                               "effort": float(np.nanmean([r.get("driver_effort", np.nan) for r in g])),
                               "stop_dist": float(np.nanmean([r.get("stop_dist", np.nan) for r in g]))}
    H = grp("H_")
    if H:
        out["H"] = {"falls": sum(r["fell"] for r in H)}
        for v in (1.0, 2.0, 4.0, 6.0):
            h = [r for r in H if r["v"] == v and not r["fell"]]
            out["H"][f"gain_{v:g}"] = float(np.nanmean([r.get("gain", np.nan) for r in h])) if h else None
            out["H"][f"overshoot_{v:g}"] = float(np.nanmean([r.get("overshoot", np.nan) for r in h])) if h else None
    I = grp("I_")
    if I:
        out["I"] = {"falls": sum(r["fell"] for r in I), "peak_pitch_deg": float(max(r.get("peak_pitch_deg", 0) for r in I)),
                    "stop_dist_7to0": float(np.nanmean([r.get("stop_dist", np.nan) for r in I if r["test"] == "I_7to0"]))}
    Js = grp("J_")
    if Js:
        out["J"] = {"falls_100N": sum(r["fell"] for r in Js if r["test"] == "J_stand100"),
                    "falls_250N": sum(r["fell"] for r in Js if r["test"] == "J_stand250"),
                    "falls": sum(r["fell"] for r in Js), "creep_m": float(max(r.get("creep_m", 0) for r in Js))}
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", required=True)
    ap.add_argument("--tests", default="FGHIJ", help="any of ABCDFGHIJ; A-D are gap_probe's tests in this engine")
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--speeds", default=None, help="comma list for test A (default 1-7 m/s grid)")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    sp = [float(x) for x in a.speeds.split(",")] if a.speeds else None
    J = jobs(a.tests, [int(x) for x in a.seeds.split(",")], speeds=sp)
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=a.workers, initializer=_init, initargs=(os.path.abspath(a.policy),)) as ex:
        rows = list(ex.map(run, J, chunksize=1))
    (out / "rows.json").write_text(json.dumps(rows))
    abcd = [r for r in rows if r["test"][0] in "ABCD"]
    if abcd:                                  # the scorecard's --ad input (same fields as gap_probe's probe_rows.json)
        (out / "probe_rows.json").write_text(json.dumps(abcd))
    S = summary(rows)
    S["seconds"] = round(time.time() - t0)
    (out / "summary.json").write_text(json.dumps(S, indent=1))
    print(json.dumps(S, indent=1))


if __name__ == "__main__":
    main()
