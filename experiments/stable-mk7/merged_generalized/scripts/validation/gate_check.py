"""MK8_Stable deployability gate: the organisers' review criteria as pass/fail tests in the CPU evaluator physics
(gauntlet.py: CPU MuJoCo 2 kHz, cylinder wheels, real self-collision geometry, DC-motor law, the policy's deploy.yaml).

    python gate_check.py POLICY.pt DEPLOY.yaml OUT.json

Every threshold below cites the criterion it checks. A checkpoint is acceptable only if every line passes.
"""

from __future__ import annotations

import json
import sys
from multiprocessing import get_context
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import compliance as CP  # noqa: E402  (each module patches its own copy of gauntlet.rollout at import)
import pushtest as PT  # noqa: E402
import stoptest as ST  # noqa: E402

NOMINAL_H, H_DROP = 0.44049, 0.02


def h_target(v):
    return NOMINAL_H - H_DROP * min(1.0, abs(v) / 3.0)


def T(name, cmd, t=10.0, **kw):
    """The robot stands for 1 s, then the command arrives as a step (organisers: no sudden motion when a command is given)."""
    return ("c", dict(name=name, kind="track", cmd=cmd, t_max=t + 1.0, cmd_at=1.0, **kw))


SCEN = [
    T("stand_10s", (0.0, 0.0, 0.0), 10.0),
    T("vx_0.5", (0.5, 0.0, 0.0)), T("vx_1", (1.0, 0.0, 0.0)), T("vx_2", (2.0, 0.0, 0.0)), T("vx_3", (3.0, 0.0, 0.0), 12.0),
    T("vx_-0.5", (-0.5, 0.0, 0.0), 8.0),
    T("vx_2_mu0.4", (2.0, 0.0, 0.0), 10.0, mu=0.4), T("vx_2_10kg", (2.0, 0.0, 0.0), 10.0, payload=10.0, payload_z=0.14, payload_x=0.07, payload_y=0.07),
    T("vx_1.5_curb8", (1.5, 0.0, 0.0), 10.0, curb=0.08, curb_at=4.0),
    T("vy_0.3_static", (0.0, 0.3, 0.0), 8.0), T("vy_-0.3_static", (0.0, -0.3, 0.0), 8.0), T("vy_0.2_at_0.5", (0.5, 0.2, 0.0), 8.0),
    T("wz_0.5_static", (0.0, 0.0, 0.5), 8.0), T("wz_0.5_static_mu1.2", (0.0, 0.0, 0.5), 8.0, mu=1.2),
    T("wz_0.5_at_2", (2.0, 0.0, 0.5), 8.0), T("wz_0.5_at_2_mu1.2", (2.0, 0.0, 0.5), 8.0, mu=1.2),
    ("p", PT.S("push_3x_com_1.5s", [(2.0, 0, 250.0, "com"), (3.5, 0, 250.0, "com"), (5.0, 0, 250.0, "com")])),
    ("p", PT.S("push_3x_com_alt_1.5s", [(2.0, 0, 250.0, "com"), (3.5, 0, -250.0, "com"), (5.0, 0, 250.0, "com")])),
    ("p", PT.S("push_front_hip", [(2.0, 0, 250.0, "FL")])),
    ("p", PT.S("push_rear_hip", [(2.0, 0, 250.0, "RL")])),
    ("p", PT.S("push_3x_rear_hip_1.5s", [(2.0, 0, 250.0, "RL"), (3.5, 0, 250.0, "RL"), (5.0, 0, 250.0, "RL")])),
    ("p", PT.S("push_front_fwd", [(2.0, 250.0, 0, "FL")])),
    ("p", PT.S("push_moving1.5_3x_rear_hip", [(3.0, 0, 250.0, "RL"), (4.5, 0, 250.0, "RL"), (6.0, 0, 250.0, "RL")], cmd=(1.5, 0.0, 0.0))),
    ("p", PT.S("push_moving3_2x_com", [(4.0, 0, 250.0, "com"), (5.5, 0, -250.0, "com")], cmd=(3.0, 0.0, 0.0), t=9.0)),
    ("s", dict(name="stop_from3_abrupt", kind="stop", cmd=(3.0, 0.0, 0.0), stop_at_x=12.0, stop_to=0.0, ramp=0.0, after_s=5.0, t_max=20.0)),
    ("s", dict(name="stop_from3_abrupt_10kg", kind="stop", cmd=(3.0, 0.0, 0.0), stop_at_x=12.0, stop_to=0.0, ramp=0.0, after_s=5.0, t_max=20.0,
               payload=10.0, payload_z=0.14)),
]


def run_one(job):
    kind, pol, dep, sc = job
    G = {"c": CP.G, "p": PT.G, "s": ST.G}[kind]
    return kind, G.rollout((pol, dep, dict(sc)))


def check(res):
    """Returns a list of (test, criterion, value, threshold, ok)."""
    out = []
    add = lambda t, crit, v, thr, ok: out.append((t, crit, v, thr, bool(ok)))
    for name, (kind, r) in res.items():
        add(name, "no fall", r["fell"], "none", r["fell"] is None)
        add(name, "no self-contact (s)", r["self_contact_s"], "0", r["self_contact_s"] == 0.0)
        if kind == "c":
            c = r["c"]
            cmd = next(s for k, s in SCEN if s["name"] == name)["cmd"]
            vx, vy, wz = cmd
            add(name, "knee >= 0.08 m (whole run)", c["knee_min_all"], ">=0.08", c["knee_min_all"] >= 0.08)
            add(name, "same-side wheels >= 0.26 m", c["ss_min_all"], ">=0.26", c["ss_min_all"] >= 0.26)
            add(name, "left-right wheels >= 0.24 m", c["lr_min_all"], ">=0.24", c["lr_min_all"] >= 0.24)
            add(name, "legs > 80 % torque share", r["sat80_leg"], "<=0.05", r["sat80_leg"] <= 0.05)
            if "curb" in name:
                continue
            ht = h_target(vx)
            add(name, "height near stance (steady)", c["z_mean"], f"{ht:.3f}+-0.03", abs(c["z_mean"] - ht) <= 0.03)
            add(name, "height steady (std)", c["z_std"], "<=0.01", c["z_std"] <= 0.01)
            stepping = abs(vy) > 0.05 or (abs(wz) > 0.05 and abs(vx) < 0.3)
            lim = 0.30 if stepping else 0.15
            add(name, "hip side joint near 0", c["abad_absmax"], f"<={lim}", c["abad_absmax"] <= lim)
            add(name, "no big pitch (steady)", c["pitch_mean"], "|.|<=5 deg", abs(c["pitch_mean"]) <= 5.0)
            add(name, "no big roll (whole run)", c["roll_peak"], "<=8 deg", c["roll_peak"] <= 8.0)
            add(name, "front wheels ahead of CoM", c["fw_ahead_min"], ">=0.20 m", c["fw_ahead_min"] >= 0.20)
            add(name, "rear wheels not behind hips", c["rw_vs_hip"], ">=-0.12 m", c["rw_vs_hip"] >= -0.12)
            if stepping:
                # stepping moves the legs on purpose: a smooth 6 cm lift (knee ~0.35 rad) in a 0.25 s swing has a theoretical peak of
                # 2 A (pi / T)^2 ~ 110 rad/s^2 and rms ~ 40 (stepgait.py, C1-continuous trajectories); the limits allow that, not more
                add(name, "smooth stepping joints (steady)", c["ddq_rms"], "<=50 rad/s^2", c["ddq_rms"] <= 50.0)
                add(name, "no violent stepping (peak)", c["ddq_peak"], "<=180 rad/s^2", c["ddq_peak"] <= 180.0)
            else:
                add(name, "smooth joints (steady)", c["ddq_rms"], "<=5 rad/s^2", c["ddq_rms"] <= 5.0)
                add(name, "no violent start (peak)", c["ddq_peak"], "<=40 rad/s^2", c["ddq_peak"] <= 40.0)
            if name.startswith("stand"):
                add(name, "no drift at zero command (10 s)", c["drift_xy"], "<=0.05 m", c["drift_xy"] is not None and c["drift_xy"] <= 0.05)
            if abs(vx) > 0.05:
                tol = max(0.10, 0.05 * abs(vx))
                want = min(vx, 2.7) if vx > 0 else vx                    # rolling top speed ~2.8 m/s (wheel no-load 3.44)
                add(name, "tracks vx", c["vx"], f"{want:.2f}+-{tol:.2f}" if vx < 2.9 else ">=2.7", (c["vx"] >= 2.7) if vx >= 2.9 else abs(c["vx"] - want) <= tol)
            if abs(vy) > 0.05:
                add(name, "tracks vy (>= 70 %)", c["vy"], f"{0.7 * vy:+.2f}", c["vy"] * vy >= 0.7 * vy * vy)
            else:
                add(name, "no sideways drift", c["vy"], "|.|<=0.05", abs(c["vy"]) <= 0.05)
            if abs(wz) > 0.05:
                add(name, "tracks yaw (>= 80 %)", c["wz"], f"{0.8 * wz:+.2f}", c["wz"] * wz >= 0.8 * wz * wz)
            else:
                add(name, "no yaw on a pure command", c["wz"], "|.|<=0.02", abs(c["wz"]) <= 0.02)
        elif kind == "p" and not any(abs(v) > 0 for v in next(s for k, s in SCEN if s["name"] == name)["cmd"]):
            add(name, "stance recovered (joint err)", r["final_stance_err"], "<=0.08 rad", r["final_stance_err"] is not None and r["final_stance_err"] <= 0.08)
            ep = r["end_pose"]
            add(name, "stance width recovered", min(ep["left_right_front"], ep["left_right_rear"]), ">=0.37 m",
                min(ep["left_right_front"], ep["left_right_rear"]) >= 0.37)
            add(name, "knee margin during pushes", r["clearance"]["knee"], ">=0.05 m", r["clearance"]["knee"] >= 0.05)
        elif kind == "p":
            add(name, "knee margin during pushes", r["clearance"]["knee"], ">=0.05 m", r["clearance"]["knee"] >= 0.05)
        elif kind == "s":
            add(name, "stop pitch", r["post_peak_pitch_deg"], "<=10 deg", r["post_peak_pitch_deg"] <= 10.0)
    return out


def main():
    pol, dep, out = sys.argv[1], sys.argv[2], Path(sys.argv[3])
    jobs = [(k, pol, dep, sc) for k, sc in SCEN]
    with get_context("spawn").Pool(min(18, len(jobs))) as pool:
        res_list = pool.map(run_one, jobs)
    res = {sc["name"]: r for (k, sc), r in zip(SCEN, res_list)}
    rows = check(res)
    n_ok = sum(r[4] for r in rows)
    out.write_text(json.dumps({"policy": pol, "passed": n_ok, "total": len(rows), "all_pass": n_ok == len(rows),
                               "rows": rows, "raw": {k: v[1] for k, v in res.items()}}, indent=1, default=str))
    print(f"GATE {pol}: {n_ok}/{len(rows)} checks pass -> {'PASS' if n_ok == len(rows) else 'FAIL'}")
    for t, crit, v, thr, ok in rows:
        if not ok:
            print(f"  FAIL  {t:28s} {crit:34s} value {v}  need {thr}")


if __name__ == "__main__":
    main()
