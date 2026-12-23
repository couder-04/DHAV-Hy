#!/usr/bin/env python3
"""Runs the repo's own evaluator (scripts/eval_policy_dhav1w.py) on the best candidates from gcal_par.py, plus the included g4_clock as the baseline.
Forward commands, 20 s each, the first 8 s ignored: it reports the steady speed the evaluator measures."""
import csv
import json
import subprocess
import sys
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

import pipeline as P

EVAL = P.SPRINT.parent / "scripts" / "eval_policy_dhav1w.py"
VX = ("3.5", "4.0", "5.0", "6.5")


def repo_eval(policy, name, vx=VX):
    out = P.OUT / "repo_eval" / name
    out.mkdir(parents=True, exist_ok=True)
    cmd = [sys.executable, str(EVAL), "--policy", str(Path(policy).resolve()), "--terrain", "flat", "--axes", "forward", "--vx", *vx, "--duration", "20", "--transient", "8",
           "--deploy-cfg", str(P.STICK), "--out", str(out)]
    env = P.child_env()
    env["MPLBACKEND"] = "Agg"
    r = subprocess.run(cmd, cwd=P.SPRINT.parent, env=env, capture_output=True, text=True, timeout=3000)
    try:
        rows = list(csv.DictReader(open(out / "runs.csv")))
    except Exception as ex:
        print(f"[repo_eval] {name}: no runs.csv ({ex}) {r.stderr[-200:]}", flush=True)
        return {}
    return {x["cmd_vx"].rstrip("0").rstrip("."): (round(float(x["vx_mean"]), 2), x["fell"]) for x in rows}


def main():
    if len(sys.argv) > 2 and sys.argv[1] == "--one":
        print(repo_eval(sys.argv[2], "one", ("6.5",)))
        return
    cands = [("baseline_g4_clock", str(P.H / "g4_clock" / "final.pt"), None, None)]
    try:
        rows = json.load(open(P.OUT / "gcal2.json"))
        rows = [r for r in rows if not r["g_fell"]]
        for r in sorted(rows, key=lambda r: -r["g_mean"])[:12]:
            cands.append((r["name"], r["policy"], r["g_mean"], r["suite_legal"]))
    except Exception as ex:
        print(f"[repo_eval] no gcal2.json ({ex}); baseline only", flush=True)
    with ThreadPoolExecutor(8) as ex:
        res = list(ex.map(lambda c: repo_eval(c[1], c[0]), cands))
    print(f"{'candidate':28s} {'dash(repo-like)':>15s} {'suite legal':>11s} | repo evaluator steady speed at commands 3.5 / 4.0 / 5.0 / 6.5, falls")
    out = []
    for c, r in zip(cands, res):
        g = f"{c[2]:.2f}" if c[2] is not None else "-"
        v = " / ".join(f"{r.get(k, ('?', ''))[0]}" for k in ("3.5", "4", "5", "6.5"))
        print(f"{c[0]:28s} {g:>15s} {str(c[3]):>11s} | {v}  falls {[k for k, x in r.items() if x[1] == 'True']}", flush=True)
        out.append(dict(name=c[0], policy=c[1], suite_legal=c[3], gauntlet_mean=c[2], repo={k: x[0] for k, x in r.items()}))
    json.dump(out, open(P.OUT / "repo_eval.json", "w"), indent=1)


if __name__ == "__main__":
    main()
