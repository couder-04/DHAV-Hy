#!/usr/bin/env python3
"""Candidate pipeline judged by the OFFICIAL envsuite: phase-1 checkpoint -> phase 2 -> TorchScript export (ramp 0)
-> `envsuite run` (all scenarios, CPU, parallel) -> summary row.

    python scripts/suite_cand.py --phase1 logs/.../model_1200.pt --name r10a_it1200 --spec autoloop10/cands/r10a/spec.json
Output: autoloop10/cands/<name>/{final.pt(RMA), export/final.pt(TorchScript), suite/results.json, summary.json}
Ranking key (lower is better): (gate_reasons, -score). gate_reasons = number of official gate failures.
"""
import argparse, json, os, shutil, subprocess, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY = sys.executable
ASSETS = str(ROOT / "xterra_loco/mjlab/assets/dhav1w")


def sh(cmd, env, log):
    with open(log, "w") as f:
        return subprocess.run([str(c) for c in cmd], cwd=ROOT, env=env, stdout=f, stderr=subprocess.STDOUT).returncode


def summarize(res_json):
    d = json.loads(Path(res_json).read_text())
    a, g = d["aggregate"], d["selection"]["gate"]
    sc = d["scenarios"]
    drift = (sc.get("dash_standing", {}).get("dash") or {})
    skip = lambda k: "stairs" in k or k == "stress_drop"
    falls_ns = sum(v.get("falls", 0) for k, v in sc.items() if not skip(k))
    leg_ns = sum(v.get("leg_collision_steps", 0) for k, v in sc.items() if not skip(k))
    gns = len([x for x in g["reasons"] if "stairs" not in x and "stress_drop" not in x])
    return dict(falls_ns=falls_ns, leg_ns=leg_ns, gate_reasons_ns=gns, score=a["score"], gate_pass=bool(g["pass"]), gate_reasons=len(g["reasons"]), falls=a["falls"],
                leg_collision_steps=a["leg_collision_steps"], domains=a["domains"],
                dash_yaw_drift_deg=drift.get("yaw_drift_deg"), dash_lateral_m=drift.get("lateral_offset_m"),
                dash_crossed=drift.get("crossed"), reasons=g["reasons"],
                key=[falls_ns, gns, -a["score"]])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase1", required=True); ap.add_argument("--name", required=True); ap.add_argument("--spec", required=True)
    ap.add_argument("--task", default="xTerra-Mjlab-Velocity-RMA10-Dhav1w"); ap.add_argument("--phase2_iters", type=int, default=300)
    ap.add_argument("--vx_max", type=float, default=3.5); ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--skip_phase2", action="store_true")
    ap.add_argument("--rma9", action="store_true", help="legacy RMA9 task (c4_r0 / d1_r0 recipes) instead of RMA10")
    ap.add_argument("--out_root", default="runs", help="candidate folder = <out_root>/<name>")
    a = ap.parse_args()
    spec = json.loads(Path(a.spec).read_text())
    env = dict(os.environ); env.update({k: str(v) for k, v in spec["env"].items()})
    if a.rma9: a.task = "xTerra-Mjlab-Velocity-RMA9-Dhav1w"
    cdir = ROOT / a.out_root / a.name; cdir.mkdir(parents=True, exist_ok=True)
    shutil.copy(a.spec, cdir / "spec.json") if Path(a.spec).resolve() != (cdir / "spec.json").resolve() else None
    t0 = time.time()
    if not a.skip_phase2:
        rc = sh([PY, "scripts/train_rma9_phase2.py" if a.rma9 else "scripts/train_rma10_phase2.py", "--phase1", a.phase1, "--task", a.task, "--iters", a.phase2_iters,
                 "--num-envs", 512, "--out", cdir], env, cdir / "phase2.log")
        print(f"[{a.name}] phase2 rc={rc} {time.time() - t0:.0f}s", flush=True)
    exp = cdir / "export"; exp.mkdir(exist_ok=True)
    for f in ("deploy.yaml", "env.yaml", "agent.yaml", "final.pt"):
        if (cdir / f).exists(): shutil.copy(cdir / f, exp / f)
    e2 = dict(env); e2["POLICY_DIR"] = str(cdir)
    rc = sh([PY, "scripts/export_rma_torchscript.py", exp / "final_ts.pt", "--ramp", 0], e2, cdir / "export.log")
    if rc != 0 or not (exp / "final_ts.pt").exists():
        print(f"[{a.name}] EXPORT FAILED rc={rc}", flush=True); sys.exit(1)
    os.replace(exp / "final_ts.pt", exp / "final.pt")   # TorchScript replaces the RMA checkpoint copy in export/
    e3 = dict(os.environ); e3["DHAV_ASSETS_DIR"] = ASSETS; e3["PYTHONPATH"] = str(ROOT / "environments")
    rc = sh([PY, "-m", "envsuite", "run", "--policy", exp / "final.pt", "--out", cdir / "suite", "--no-video", "--plots", "none",
             "--vx-max", a.vx_max, "--workers", a.workers], e3, cdir / "suite.log")
    print(f"[{a.name}] suite rc={rc} {time.time() - t0:.0f}s", flush=True)
    s = summarize(cdir / "suite" / "results.json")
    (cdir / "summary.json").write_text(json.dumps(s, indent=1))
    print(f"[{a.name}] SCORE {s['score']:.2f} gate_pass={s['gate_pass']} gate_reasons={s['gate_reasons']} falls={s['falls']} "
          f"legcoll={s['leg_collision_steps']} yaw_drift={s['dash_yaw_drift_deg']} lat={s['dash_lateral_m']} "
          f"domains={s['domains']}", flush=True)


if __name__ == "__main__":
    main()
