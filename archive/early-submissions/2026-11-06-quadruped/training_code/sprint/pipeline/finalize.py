#!/usr/bin/env python3
"""Turns trained checkpoints into ONE final policy file and says plainly what it passes.

For each candidate .pt it builds the deployable stack (gearbox below 4.02 m/s with the low-speed network, the trained network above,
then a small heading hold with a stop ramp on the outside), and measures:
  A  12 full-stick suite dashes: all cross 100 m, no fall, torque run <= 0.1 s, no self-contact, lateral drift <= 2.5 m
  B  repo-like 100 m dash: finishes, no fall, end drift <= 2.5 m
  C  the repo's own evaluator at 3, 4, 5, 6.5 m/s: no falls
  D  the suite gate with deploy.yaml (torque, survival, stairs, terrain, steering): PASS
The best candidate by (checks passed, worse-of-two 100 m mean) is written to out/final/final.pt even if it does not pass everything;
report.txt then says BEST AVAILABLE and lists what failed. Nothing is overwritten and nothing is deleted.

    python finalize.py --candidates a.pt b.pt --out new_folder [--workers 12] [--k 20] [--decel 4]
"""
import argparse
import hashlib
import json
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.dont_write_bytecode = True
import pipeline as P
import repo_eval as R

TARGET = 5.4
LANE = 2.5


RAW = False


def stack(src, name, k, decel):
    """Writes out/stacks/<name>_gb.pt (gearbox) and out/stacks/<name>.pt (hold and stop ramp on the outside). In raw mode the single network is judged as it is."""
    if RAW:
        return Path(src)
    d = P.OUT / "stacks"
    d.mkdir(parents=True, exist_ok=True)
    gb, st = d / f"{name}_gb.pt", d / f"{name}.pt"
    for cmd in ([sys.executable, str(P.SPRINT / "gearbox.py"), str(P.LOW), str(src), str(gb), "--shift", "4.02"],
                [sys.executable, str(P.SPRINT / "headinghold3.py"), str(gb), str(st), "--k", str(k), "--decel", str(decel)]):
        r = subprocess.run(cmd, cwd=P.SPRINT, env=P.child_env(), capture_output=True, text=True)
        if r.returncode:
            raise RuntimeError(f"wrapper failed for {name}: {r.stderr[-300:]}")
    return st


def gate(policy, name, workers):
    o = P.OUT / "gate" / name
    o.mkdir(parents=True, exist_ok=True)
    with open(o / "run.log", "w") as f:
        subprocess.run([sys.executable, "-m", "envsuite", "run", "--policy", str(policy), "--deploy", str(P.GATE), "--out", str(o), "--episodes", "3",
                        "--workers", str(workers), "--no-video", "--no-step-logs", "--plots", "none"], cwd=P.H / "envsuite_pkg", env=P.child_env(), stdout=f, stderr=subprocess.STDOUT)
    try:
        s = json.load(open(o / "results.json"))["selection"]
        return dict(passed=bool(s["gate"]["pass"]), problems=s["gate"]["n_reasons"], reasons=s["gate"].get("reasons", [])[:12],
                    robust=s["robust_speed_mps"], mrs=s["max_reliable_speed_mps"])
    except Exception as ex:
        return dict(passed=False, problems=-1, reasons=[f"gate result missing: {ex}"])


def farm(policy, suite_dir, workers):
    """The farm_speed score on the latest suite: mean 100 m time over five surfaces with a lane-keeping driver; any fall voids it."""
    o = P.OUT / "farm_speed"
    o.mkdir(parents=True, exist_ok=True)
    env = P.child_env()
    env["PYTHONPATH"] = str(Path(suite_dir).resolve())
    with open(o / "run.log", "w") as f:
        subprocess.run([sys.executable, "-m", "envsuite", "run", "--policy", str(policy), "--deploy", str(P.STICK), "--farm", "farm_speed", "--no-video", "--no-step-logs",
                        "--plots", "none", "--workers", str(workers), "--out", str(o / "run")], cwd=Path(suite_dir), env=env, stdout=f, stderr=subprocess.STDOUT)
    try:
        r = json.load(open(o / "run" / "results.json"))["farm"]
        return dict(score=r["score"], note=r.get("note", ""))
    except Exception as ex:
        return dict(score=None, note=f"farm run produced no result: {ex}")


def steer(st, name):
    """E (reported, used only to break ties): yaw rate reached for a 0.5 rad/s turn command at 3 and 6.5 m/s, repo-like physics."""
    out = {}
    for vx in ("3.0", "6.5"):
        try:
            r = subprocess.run([sys.executable, str(Path(__file__).resolve().parent.parent / "steer_test.py"), "--policy", str(st), "--deploy", str(P.STICK),
                                "--name", name, "--vx", vx, "--wz", "0.5"], cwd=Path(__file__).resolve().parent.parent, env=P.child_env(),
                               capture_output=True, text=True, timeout=1800)
            line = [x for x in r.stdout.splitlines() if x.startswith("{")][-1]
            d = json.loads(line)
            out[vx] = dict(wz=d["wz"], vy=d["vy"], vx=d["vx"], fell=d["fell"])
        except Exception as ex:
            out[vx] = dict(error=str(ex)[:200])
    fr = [min(1.0, max(0.0, out[v].get("wz", 0.0) / 0.5)) * (0.0 if out[v].get("fell") else 1.0) for v in out]
    return dict(turn_fraction=round(sum(fr) / len(fr), 3), runs=out)


def evaluate(src, name, k, decel, episodes, workers):
    st = stack(src, name, k, decel)
    with ThreadPoolExecutor(4) as ex:
        fa = ex.submit(P.dash, st, name + "_s", episodes)
        fb = ex.submit(P.gauntlet_dash, st, name)
        fc = ex.submit(R.repo_eval, st, name, ("3.0", "4.0", "5.0", "6.5"))
        fe = ex.submit(steer, st, name)
        a, b, c, ce = fa.result(), fb.result(), fc.result(), fe.result()
    crossed = sum(1 for t in a["times"] if t)
    ca = dict(passed=bool(a["legal"]) and crossed == episodes and a["drift"] <= LANE, crossed=crossed, of=episodes, mean=a["mean"], peak=a["peak"],
              torque_run_s=a["run"], lateral_drift_m=a["drift"], falls=a["falls"], self_contact_s=a["self_s"])
    mb = b.get("mean_speed") or 0.0
    cb = dict(passed=bool(b.get("finished")) and not b.get("fell") and abs(b.get("y_end") or 99.0) <= LANE and (b.get("self_contact_s") or 0.0) == 0.0,
              mean=mb, peak=b.get("peak_1s"), end_drift_m=b.get("y_end"), fell=b.get("fell"))
    cc = dict(passed=bool(c) and not any(x[1] == "True" for x in c.values()), steady={kk: x[0] for kk, x in c.items()}, falls=[kk for kk, x in c.items() if x[1] == "True"])
    hard = int(ca["passed"]) + int(cb["passed"]) + int(cc["passed"])
    cd = None
    if hard == 3:
        cd = gate(st, name, workers)
    n_pass = hard + (int(cd["passed"]) if cd else 0)
    worse_mean = min(ca["mean"], mb)
    return dict(name=name, source=str(src), stack=str(st), A_suite_dash=ca, B_repo_like_dash=cb, C_repo_evaluator=cc, D_gate=cd, E_steer=ce,
                checks_passed=n_pass, all_passed=n_pass == 4, worse_of_two_mean=worse_mean, target_met=worse_mean >= TARGET)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--candidates", nargs="+", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--episodes", type=int, default=12)
    ap.add_argument("--k", type=float, default=20.0)
    ap.add_argument("--decel", type=float, default=4.0)
    ap.add_argument("--raw", action="store_true", help="judge each candidate as the single network it is: no gearbox, no hold, no ramp")
    ap.add_argument("--farm_suite", type=Path, default=None, help="folder of the latest test suite (has envsuite/farms/farm_speed); runs farm_speed on the best candidate")
    a = ap.parse_args()
    global RAW
    RAW = a.raw
    if a.out.exists():
        raise FileExistsError("use a new output folder")
    a.out.mkdir(parents=True)
    P.OUT = a.out.resolve()
    rows = []
    for i, c in enumerate(a.candidates):
        name = f"c{i}_{c.parent.name}_{c.stem}"
        print(f"[finalize] evaluating {name}", flush=True)
        try:
            r = evaluate(c.resolve(), name, a.k, a.decel, a.episodes, a.workers)
        except Exception as ex:
            r = dict(name=name, source=str(c), error=str(ex), checks_passed=-1, all_passed=False, worse_of_two_mean=0.0, target_met=False)
        print(json.dumps({k: v for k, v in r.items() if k in ("name", "checks_passed", "worse_of_two_mean", "error")} | {"crossed": (r.get("A_suite_dash") or {}).get("crossed"), "turn_fraction": (r.get("E_steer") or {}).get("turn_fraction")}), flush=True)
        rows.append(r)
        (a.out / "all_candidates.json").write_text(json.dumps(rows, indent=1))
    ok = [r for r in rows if "stack" in r]
    if not ok:
        print("[finalize] no candidate could be evaluated", flush=True)
        return 2
    # suite dashes actually crossed come first: a checkpoint that crosses 0 of 8 must never beat one that crosses 2 (job 1103 did exactly that)
    best = max(ok, key=lambda r: (r["all_passed"], (r.get("A_suite_dash") or {}).get("crossed", 0), r["checks_passed"],
                                  round((r.get("E_steer") or {}).get("turn_fraction", 0.0), 1), r["worse_of_two_mean"]))
    fin = a.out / "final"
    fin.mkdir()
    shutil.copyfile(best["stack"], fin / "final.pt")
    shutil.copyfile(P.GATE, fin / "deploy.yaml")
    shutil.copyfile(P.STICK, fin / "deploy_stick6.5.yaml")
    sha = hashlib.sha256((fin / "final.pt").read_bytes()).hexdigest()
    failed = [lab for lab, key in (("A 12 full-stick suite dashes", "A_suite_dash"), ("B repo-like dash", "B_repo_like_dash"), ("C repo evaluator", "C_repo_evaluator"), ("D suite gate", "D_gate"))
              if not (best.get(key) or {}).get("passed")]
    verdict = "ALL RULES PASSED" if best["all_passed"] else "BEST AVAILABLE, NOT ALL RULES PASSED. Failed: " + ", ".join(failed)
    if best["all_passed"] and not best["target_met"]:
        verdict += f" (but worse-of-two mean {best['worse_of_two_mean']:.2f} is below {TARGET})"
    if a.farm_suite is not None:
        best["farm_speed"] = farm(fin / "final.pt", a.farm_suite, a.workers)
        if best["farm_speed"].get("score") is None:
            verdict += " | farm_speed: no score (" + str(best["farm_speed"].get("note")) + ")"
        else:
            verdict += f" | farm_speed score {best['farm_speed']['score']} s (lower is better)"
    best["verdict"], best["sha256"] = verdict, sha
    (fin / "report.json").write_text(json.dumps(best, indent=1))
    (fin / "report.txt").write_text(f"{verdict}\nfile: {fin / 'final.pt'}  sha256 {sha}\nfrom candidate: {best['source']}\n\n{json.dumps(best, indent=1)}\n")
    print(f"[finalize] {verdict}\n[finalize] {fin / 'final.pt'}", flush=True)
    return 0 if best["all_passed"] else 3


if __name__ == "__main__":
    sys.exit(main())
