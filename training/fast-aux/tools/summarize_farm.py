#!/usr/bin/env python
"""Summarise farm_speed runs (results.json + logs/*.npz): farm score, suite gate, max reliable speed, and per
course how it ended (fall type, lane exit while driving or braking), yaw-rate tracking while driven
(correlation and gain of actual on commanded yaw rate), longest torque run over 80 %, sideways slide while braking.

  summarize_farm.py <run_dir> [<run_dir> ...]
"""
import glob
import json
import sys
from pathlib import Path

import numpy as np

COURSES = ["course_flat", "course_grass", "course_marble", "course_bumps_5cm", "course_bumps_10cm"]


def longest_run(mask):
    best = cur = 0
    for v in mask:
        cur = cur + 1 if v else 0
        best = max(best, cur)
    return best * 0.02


def course_rows(run: Path):
    rows = []
    for f in sorted(glob.glob(str(run / "logs" / "course_*.npz"))):
        z = np.load(f)
        t, c = z["t"], z["cmd"]
        w = z["true_ang_vel_b"][:, 2]
        r = np.degrees(z["true_rpy"])
        y = z["base_pos"][:, 1]
        vx = z["true_lin_vel_b"][:, 0]
        drive = c[:, 0] > 0.1
        tr = z["tau_ratio"]  # whole run, braking included (the rule counts every tick)
        corr = float(np.corrcoef(c[drive, 2], w[drive])[0, 1]) if drive.sum() > 10 else float("nan")
        # gain: least-squares slope of actual on commanded yaw rate (0.5 s averages)
        k = 25
        n = (drive.sum() // k) * k
        cw = c[drive, 2][:n].reshape(-1, k).mean(1)
        ww = w[drive][:n].reshape(-1, k).mean(1)
        gain = float((cw * ww).sum() / max((cw * cw).sum(), 1e-9))
        end = len(t) - 1
        kind = "ok"
        if abs(r[end, 0]) > 60 or abs(r[end, 1]) > 60:
            kind = "fall-pitch" if abs(r[end, 1]) >= abs(r[end, 0]) else "fall-roll"
            kind += f"@{vx[max(0, end - 25)]:.1f}m/s"
        elif abs(y[end]) >= 2.49:
            kind = "lane-" + ("braking" if not drive[end] else "driving")
        elif float(z["base_pos"][end, 0]) < 99.0:
            kind = "stalled"
        rows.append(dict(run=f.split("/")[-1][:-4], end_t=round(float(t[end]), 2), kind=kind,
                         vx_drive=round(float(vx[drive].mean()), 2), wz_corr=round(corr, 2),
                         wz_gain=round(gain, 2), wzcmd_mean=round(float(abs(c[drive, 2]).mean()), 2),
                         yaw_err_rms=round(float(np.sqrt(((w - c[:, 2])[drive] ** 2).mean())), 2),
                         calf_sat80_run=round(max(longest_run(tr[:, j] > 0.8) for j in (2, 6, 10, 14)), 2),
                         any_sat80_run=round(max(longest_run(tr[:, j] > 0.8) for j in range(16)), 2),
                         brake_dy=round(float(abs(y[end] - y[drive][-1])), 2) if drive.any() else None))
    return rows


def summary(run: Path):
    d = json.loads((run / "results.json").read_text())
    sel = d["selection"]
    farm = d.get("farm") or {}
    out = dict(farm_score=farm.get("score"), farm_note=farm.get("note"), gate=sel["gate"]["pass"],
               n_reasons=sel["gate"]["n_reasons"], mrs=sel.get("max_reliable_speed_mps"),
               robust_speed=sel.get("robust_speed_mps"),
               falls=sum(int(v.get("falls", 0) or 0) for v in d["scenarios"].values()))
    reasons = sel["gate"]["reasons"]
    return out, reasons, d


def table(run: Path):
    """Per course: runs, finished, falls, lane exits (driving / braking), longest torque run, yaw gain."""
    rows = course_rows(run)
    agg = {}
    for r in rows:
        c = r["run"].rsplit("_s", 1)[0].replace("course_", "")
        a = agg.setdefault(c, dict(n=0, ok=0, fall=0, lane_drive=0, lane_brake=0, sat=0.0, gain=[]))
        a["n"] += 1
        a["ok"] += r["kind"] == "ok"
        a["fall"] += r["kind"].startswith("fall")
        a["lane_drive"] += r["kind"] == "lane-driving"
        a["lane_brake"] += r["kind"] == "lane-braking"
        a["sat"] = max(a["sat"], r["any_sat80_run"])
        a["gain"].append(r["wz_gain"])
    tot = dict(n=0, ok=0)
    print(f"{'course':12s} {'runs':>4s} {'finished':>8s} {'falls':>5s} {'lane(drv)':>9s} {'lane(brk)':>9s} {'max sat80 s':>11s} {'yaw gain':>8s}")
    for c in ("flat", "grass", "marble", "bumps_5cm", "bumps_10cm"):
        if c not in agg:
            continue
        a = agg[c]; tot["n"] += a["n"]; tot["ok"] += a["ok"]
        print(f"{c:12s} {a['n']:4d} {a['ok']:8d} {a['fall']:5d} {a['lane_drive']:9d} {a['lane_brake']:9d} {a['sat']:11.2f} {np.mean(a['gain']):8.2f}")
    print(f"TOTAL finished {tot['ok']}/{tot['n']}")


def main(*runs: str):
    if runs and runs[0] == "--table":
        for name in runs[1:]:
            print(f"######## {Path(name).name}")
            table(Path(name))
        return
    for name in runs:
        run = Path(name)
        s, reasons, d = summary(run)
        print(f"\n######## {run.name}\n{s}")
        kinds = {}
        for rsn in reasons:
            key = rsn.split(" at ")[0]
            kinds.setdefault(key, []).append(rsn.split(" at ")[-1])
        for k, v in kinds.items():
            print(f"  gate {k}: {len(v)}  e.g. {v[:4]}")
        mrs = d["selection"].get("mrs_table", {})
        fails = [(k, v["mean_vx_mps"], round(v["rel_err"], 3)) for k, v in mrs.items() if not v["pass"]]
        print("  mrs fails:", fails[:12])
        for row in course_rows(run):
            print("  ", row)


if __name__ == "__main__":
    main(*sys.argv[1:])
