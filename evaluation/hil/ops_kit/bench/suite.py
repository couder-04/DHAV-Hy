#!/usr/bin/env python3
"""xTerra robust benchmark: run a case set (bench/cases.py) through the organisers' MuJoCo sim2sim and report
in the same terms as the organisers' leaderboard notes (falls, self-contact rows, near misses, delivered speed,
slope and payload behaviour, 100 m dash time).

  python suite.py --policy ~/xTerra/dark/submission/final.pt --dark ~/xTerra/dark --cases quick --workers 4
  python suite.py --policy A.pt --cases organiser --out runs/A        # the organiser-mirror grid only
  python suite.py --policy A.pt --cases all --workers 8 --video       # everything, with an mp4 per case

Outputs (in --out, default runs/<policy-stem>-<time>):
  results.csv   one row per case
  results.json  the same plus the raw organiser metrics.json of every case
  REPORT.md     human summary: verdict, falls, self-contact, speed curve, slopes, payload, dash
  cases/<name>/ sim2sim analytics (metrics.json, summary.md), trace.csv, log.txt, video.mp4 (with --video)

Then compare two policies:  python compare.py runs/A runs/B
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import cases as CASES  # noqa: E402

NEAR_MISS_M = 0.03       # self-clearance below this is reported as a near miss (organiser notes list 1.3-2.7 cm)
TRANSIENT_S = 2.5        # seconds discarded before steady-state speed statistics


def full_stick(deploy: Path) -> float:
    try:
        import yaml
        d = yaml.safe_load(deploy.read_text())
        return float((d.get("twist_command") or {}).get("lin_vel_x", [0, 8.0])[1])
    except Exception:
        return 8.0


def resolve(case: dict, vfull: float) -> dict:
    c = json.loads(json.dumps(case))
    if c["cmd"][0] == CASES.FULL:
        c["cmd"][0] = vfull
    return c


def command_for(c: dict, a: argparse.Namespace, out: Path) -> list[str]:
    cmd = [a.py, str(HERE / "run_case.py"), "--dark", str(a.dark), "--work", str(a.work), "--scene", c["scene"]]
    if c["scene"] == "ramp":
        cmd += ["--ramp-deg", str(c["ramp_deg"])]
    if c.get("friction") is not None:
        cmd += ["--friction", str(c["friction"])]
    if c.get("payload"):
        cmd += ["--payload", ",".join(str(v) for v in c["payload"])]
    cmd += ["--", "--policy", str(a.policy), "--cmd-vel", *[str(v) for v in c["cmd"]],
            "--duration", str(c["duration"]), "--spawn-yaw", str(c.get("spawn_yaw", 0.0)),
            "--analyze", "--analyze-dir", str(out / "an"), "--no-csv", "--plot-format", "none",
            "--no-analyze-rewards", "--trace-out", str(out / "trace.csv")]
    if a.deploy:
        cmd += ["--deploy-cfg", str(a.deploy)]
    if c.get("push"):
        f, dx, dy, t0, dur = c["push"]
        cmd += ["--push-force-n", str(f), "--push-dir", str(dx), str(dy), "0", "--push-start-s", str(t0),
                "--push-dur-s", str(dur)]
    if a.video:
        cmd += ["--video-out", str(out / "video.mp4"), "--video-width", "960", "--video-height", "540"]
    return cmd


def _trace(path: Path):
    import numpy as np
    if not path.exists():
        return None
    try:
        return np.loadtxt(path, delimiter=",", skiprows=1, ndmin=2)
    except Exception:
        return None


def score_case(c: dict, out: Path, rc: int, wall: float) -> dict:
    import numpy as np
    row = {"case": c["name"], "group": c["group"], "scene": c["scene"], "ramp_deg": c.get("ramp_deg", 0.0),
           "cmd_vx": c["cmd"][0], "cmd_vy": c["cmd"][1], "cmd_wz": c["cmd"][2],
           "payload": "" if not c.get("payload") else "/".join(f"{v:g}" for v in c["payload"]),
           "friction": "" if c.get("friction") is None else c["friction"],
           "push": "" if not c.get("push") else f"{c['push'][0]:g}N", "rc": rc, "wall_s": round(wall, 1),
           "dur_s": c["duration"]}
    mpath = out / "an" / "metrics.json"
    m = json.loads(mpath.read_text()) if mpath.exists() else {}
    st, sc, tr, en = m.get("stability") or {}, m.get("self_collision") or {}, m.get("tracking") or {}, m.get("energy") or {}
    row.update(ok=bool(m), fell=bool(st.get("fell", rc != 0)), fell_at_s=st.get("fell_at_s"),
               roll_max_deg=_deg(st.get("roll_abs_max")), pitch_max_deg=_deg(st.get("pitch_abs_max")),
               pitch_excess_deg=_deg(st.get("pitch_excess_over_ref_max")),
               heading_drift_deg=_deg(st.get("heading_drift_rad")), climb_m=st.get("climb_m"),
               sc_steps_frac=sc.get("steps_frac", 0.0), sc_max_force_n=sc.get("max_force_N", 0.0),
               sc_pairs=";".join(f"{k}x{v}" for k, v in (sc.get("pairs") or {}).items())[:200],
               min_clearance_m=sc.get("min_clearance_m"), min_clearance_pair=sc.get("min_clearance_pair"),
               vx_mean_an=tr.get("achieved_vx_mean"), wz_mean=tr.get("achieved_wz_mean"),
               vy_mean=tr.get("achieved_vy_mean"))
    cot = None
    for k in ("cot", "cot_mean", "cost_of_transport"):
        if isinstance(en, dict) and isinstance(en.get(k), (int, float)):
            cot = en[k]
            break
    if cot is None and isinstance(m.get("cost_of_transport"), dict):
        for k in ("cot_mean", "mean", "cot"):
            if isinstance(m["cost_of_transport"].get(k), (int, float)):
                cot = m["cost_of_transport"][k]
                break
    row["cot"] = cot
    T = _trace(out / "trace.csv")
    if T is not None and len(T) > 5:
        t, x, vfwd = T[:, 0], T[:, 1], T[:, 3]
        dt = float(np.median(np.diff(t)))
        k = max(1, int(round(0.5 / max(dt, 1e-3))))
        smooth = np.convolve(vfwd, np.ones(k) / k, mode="valid") if len(vfwd) > k else vfwd
        steady = vfwd[t >= TRANSIENT_S] if (t >= TRANSIENT_S).any() else vfwd
        alive = t < (row["fell_at_s"] if row["fell_at_s"] else 1e9)
        row.update(vx_peak=float(vfwd[alive].max()), vx_peak_05s=float(smooth.max()),
                   vx_mean=float(steady.mean()), vx_min=float(steady.min()),
                   dist_x=float(x[-1] - x[0]))
        if c["cmd"][0] and abs(c["cmd"][0]) > 0.05:
            row["delivered"] = round(row["vx_mean"] / c["cmd"][0], 3)
        if "dash" in c.get("tags", []):
            hit = np.flatnonzero(x - x[0] >= 100.0)
            row["t100_s"] = float(t[hit[0]]) if hit.size else None
    return row


def _deg(v):
    return None if v is None else round(math.degrees(float(v)), 2)


def verdict(r: dict) -> str:
    if not r.get("ok"):
        return "ERROR"
    if r["fell"]:
        return "FALL"
    if (r.get("sc_steps_frac") or 0) > 0:
        return "SELF-CONTACT"
    mc = r.get("min_clearance_m")
    if mc is not None and mc < NEAR_MISS_M:
        return "NEAR-MISS"
    return "ok"


def report(rows: list[dict], a, out: Path, vfull: float) -> str:
    L = []
    falls = [r for r in rows if r["verdict"] == "FALL"]
    sc = [r for r in rows if (r.get("sc_steps_frac") or 0) > 0]
    near = [r for r in rows if r["verdict"] == "NEAR-MISS"]
    err = [r for r in rows if r["verdict"] == "ERROR"]
    L.append(f"# Benchmark: {Path(a.policy).name}\n")
    L.append(f"Policy `{a.policy}`, {len(rows)} cases, full stick = {vfull:g} m/s, "
             f"{time.strftime('%Y-%m-%d %H:%M')}. Physics: organisers' sim2sim (dark/scripts).\n")
    L.append(f"**{len(falls)} falls · {len(sc)} self-contact rows · {len(near)} near misses (< {NEAR_MISS_M*100:.0f} cm)"
             + (f" · {len(err)} errors" if err else "") + "**\n")
    if falls:
        L.append("## Falls\n")
        for r in falls:
            L.append(f"- `{r['case']}`: fell at {r['fell_at_s']:.2f} s, roll max {r['roll_max_deg']}°, "
                     f"pitch max {r['pitch_max_deg']}°" + (f", self-contact {r['sc_max_force_n']:.0f} N" if r.get('sc_steps_frac') else ""))
    if sc:
        L.append("\n## Self-contact rows\n")
        for r in sc:
            n = int(round(r["sc_steps_frac"] * r.get("dur_s", 0) / 0.02)) if r.get("dur_s") else None
            L.append(f"- `{r['case']}`: {100*r['sc_steps_frac']:.1f} % of steps" + (f" (~{n} policy steps)" if n else "")
                     + f", max {r['sc_max_force_n']:.0f} N, pairs {r['sc_pairs'] or '-'}" + (" (no fall)" if not r["fell"] else ""))
    if near:
        L.append("\n## Near misses\n")
        for r in near:
            L.append(f"- `{r['case']}`: {100*r['min_clearance_m']:.1f} cm ({r['min_clearance_pair']})")
    sweep = sorted([r for r in rows if r["group"] == "om_flat" and r["cmd_vy"] == 0 and r["cmd_wz"] == 0
                    and r.get("vx_mean") is not None], key=lambda r: r["cmd_vx"])
    if sweep:
        L.append("\n## Speed curve (flat)\n\n| cmd vx | mean | peak | peak (0.5 s) | delivered | verdict |\n|--:|--:|--:|--:|--:|--|")
        best = -1e9
        for r in sweep:
            flag = ""
            if r["cmd_vx"] > 0 and r["vx_mean"] < best - 0.3:
                flag = " ⚠ drops below a lower command"
            best = max(best, r["vx_mean"]) if r["cmd_vx"] > 0 else best
            L.append(f"| {r['cmd_vx']:g} | {r['vx_mean']:.2f} | {r['vx_peak']:.2f} | {r['vx_peak_05s']:.2f} | "
                     f"{r.get('delivered', '')} | {r['verdict']}{flag} |")
    for grp, title in (("om_ramp", "Ramps (spawned on the slope, facing uphill)"), ("om_payload", "10 kg payload, CoM (+5,+5,+10) cm"),
                       ("ps_payload", "10 kg payload, problem-statement CoM extremes (±7, ±7, +14) cm"),
                       ("ps_push", "Pushes (250 N x 0.1 s, lateral, CoM)"), ("om_push", "Pushes (150 N at 5 m/s)"),
                       ("ps_yaw", "Yaw at speed (controllability)"), ("ps_friction", "Friction"), ("ps_terrain", "Uneven ground"),
                       ("rw", "Extra real-world stress")):
        g = [r for r in rows if r["group"] == grp]
        if not g:
            continue
        L.append(f"\n## {title}\n\n| case | cmd vx | mean vx | wz | roll max | pitch max | verdict |\n|--|--:|--:|--:|--:|--:|--|")
        for r in g:
            L.append(f"| {r['case']} | {r['cmd_vx']:g} | {_f(r.get('vx_mean'))} | {_f(r.get('wz_mean'))} | "
                     f"{_f(r.get('roll_max_deg'))} | {_f(r.get('pitch_max_deg'))} | {r['verdict']} |")
    flat = {r["cmd_vx"]: r for r in sweep}
    pay = [r for r in rows if r["group"] == "om_payload" and r["cmd_vx"] in flat and r.get("vx_mean") is not None]
    if pay:
        L.append("\n## Payload vs empty (same command, flat)\n\n| cmd vx | peak empty | peak 10 kg | mean empty | mean 10 kg | 10 kg verdict |"
                 "\n|--:|--:|--:|--:|--:|--|")
        for r in sorted(pay, key=lambda r: r["cmd_vx"]):
            e = flat[r["cmd_vx"]]
            L.append(f"| {r['cmd_vx']:g} | {e['vx_peak']:.2f} | {r['vx_peak']:.2f} | {e['vx_mean']:.2f} | {r['vx_mean']:.2f} | {r['verdict']} |")
    d = [r for r in rows if r["group"] == "dash"]
    if d:
        L.append("\n## 100 m dash from standing\n\n| case | t100 (s) | avg (m/s) | peak | verdict |\n|--|--:|--:|--:|--|")
        for r in d:
            t = r.get("t100_s")
            L.append(f"| {r['case']} | {_f(t)} | {_f(100.0/t if t else None)} | {_f(r.get('vx_peak'))} | {r['verdict']} |")
    if err:
        L.append("\n## Errors (see cases/<name>/log.txt)\n")
        L += [f"- `{r['case']}` rc={r['rc']}" for r in err]
    return "\n".join(L) + "\n"


def _f(v):
    return "" if v is None or v == "" else (f"{v:.2f}" if isinstance(v, float) else str(v))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--policy", required=True)
    ap.add_argument("--deploy", default=None, help="deploy.yaml (default: next to the policy)")
    ap.add_argument("--dark", default=os.environ.get("DARK_REPO"), required=os.environ.get("DARK_REPO") is None)
    ap.add_argument("--cases", default="quick", help="quick | organiser | ps | dash | all | group:<prefix> | names,prefixes")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--out", default=None)
    ap.add_argument("--work", default=str(Path.home() / ".cache" / "xterra_orgm"))
    ap.add_argument("--py", default=sys.executable)
    ap.add_argument("--video", action="store_true")
    ap.add_argument("--timeout", type=float, default=1800.0)
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--resume", action="store_true", help="with --out of an earlier run: re-run only cases that "
                    "have no metrics.json (errors / missing), keep the rest")
    a = ap.parse_args()
    a.workers = max(1, a.workers)
    a.policy = str(Path(a.policy).expanduser().resolve())
    a.dark = str(Path(a.dark).expanduser().resolve())
    dep = Path(a.deploy) if a.deploy else Path(a.policy).with_name("deploy.yaml")
    vfull = full_stick(dep)
    sel = [resolve(c, vfull) for c in CASES.select(CASES.build(), a.cases)]
    if a.list:
        for c in sel:
            print(c["name"], c["cmd"], c["scene"], c.get("payload") or "", c.get("push") or "")
        return
    out = Path(a.out or f"runs/{Path(a.policy).parent.name}-{Path(a.policy).stem}-{time.strftime('%m%d-%H%M')}")
    (out / "cases").mkdir(parents=True, exist_ok=True)
    print(f"[suite] {len(sel)} cases, {a.workers} workers -> {out}")
    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    if a.video and "MUJOCO_GL" not in env and sys.platform.startswith("linux"):
        env["MUJOCO_GL"] = "egl"          # headless offscreen rendering (Pi: set MUJOCO_GL=osmesa)

    # build every scene once, before the workers start (scene files are shared between cases)
    import run_case as RC
    for key in sorted({(c["scene"], c.get("ramp_deg", 0.0), c.get("friction")) for c in sel}, key=str):
        RC.build_scene(Path(a.dark), Path(a.work).expanduser(), key[0], key[1], key[2])

    def one(c):
        d = out / "cases" / c["name"]
        d.mkdir(parents=True, exist_ok=True)
        if a.resume and (d / "an" / "metrics.json").exists():
            r = score_case(c, d, 0, 0.0)
            r["verdict"] = verdict(r)
            return r
        cmd = command_for(c, a, d)
        (d / "cmd.txt").write_text(" ".join(cmd) + "\n")
        t0 = time.time()
        with open(d / "log.txt", "w") as log:
            try:
                rc = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, env=env, timeout=a.timeout).returncode
            except subprocess.TimeoutExpired:
                rc = -9
        r = score_case(c, d, rc, time.time() - t0)
        r["verdict"] = verdict(r)
        return r

    rows = []
    with ThreadPoolExecutor(max_workers=a.workers) as ex:
        futs = {ex.submit(one, c): c for c in sel}
        for i, f in enumerate(as_completed(futs), 1):
            r = f.result()
            rows.append(r)
            print(f"[suite] {i:3d}/{len(sel)} {r['case']:<28s} {r['verdict']:<12s} "
                  f"vx_mean={_f(r.get('vx_mean')):>6s} peak={_f(r.get('vx_peak')):>6s} ({r['wall_s']:.0f} s)")
    order = {c["name"]: i for i, c in enumerate(sel)}
    rows.sort(key=lambda r: order[r["case"]])
    keys = sorted({k for r in rows for k in r}, key=lambda k: (k not in rows[0], k))
    with open(out / "results.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    (out / "results.json").write_text(json.dumps({"policy": a.policy, "full_stick": vfull, "rows": rows}, indent=1))
    rep = report(rows, a, out, vfull)
    (out / "REPORT.md").write_text(rep)
    print("\n" + rep)


if __name__ == "__main__":
    main()
