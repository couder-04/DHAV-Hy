#!/usr/bin/env python3
"""Score one candidate TAG from finished eval outputs. Run ON the box (reads local paths).

  /venv/main/bin/python score.py --tag TAG --probe DIR [--root ./work/eval]

Read-only. Stdlib only. Prints ONE JSON line on stdout. Any missing part is reported
as the string "MISSING" (and listed in "missing"); its counts are left out of S.

Inputs (per TAG under --root):
  bench_r0..r2/results.json  86-scenario realistic runs (diag/run_diag.py), list of run dicts
  dash/results.json          flat dash matrix (diag/dash.py), list of run dicts
  env/results.json           single-stressor envelope (diag/envelope.py), list of run dicts
  --probe DIR/*.json         probe runs, one dict per file

Run-dict keys used: tag, passed, fell, self_contact_steps, cmd_sched, peak_1s_m_s.
Probe keys used: fell, self_contact_ticks, speed_and_safety_pass, peak_1s_fast_mps.

S = total falls + total self-contact RUNS, summed over bench (all reps), dash, env, probe.
A run that both fell and self-contacted is counted twice in S: once as a fall and once
as a self-contact run. This is deliberate, so S weights each failure kind separately.

MC median speed follows diag/gates.py: MC scenarios whose commanded speed reaches 5 m/s,
median peak_1s_m_s per replicate.
"""

import argparse
import glob
import json
import os
import statistics
from pathlib import Path

MISSING = "MISSING"
NA = "NA"
FAST_CMD = 5.0  # gates.py bench_fast_cmd
BENCH_BASE = ["bench_r0", "bench_r1", "bench_r2"]


def load_list(path):
    """Return the list stored in path, or None if absent or not a JSON list (e.g. still being written)."""
    p = Path(path)
    if not p.is_file():
        return None
    try:
        data = json.loads(p.read_text())
    except (OSError, ValueError):
        return None
    return data if isinstance(data, list) else None


def cmd_max(run):
    sched = run.get("cmd_sched") or []
    return max((abs(float(s[1])) for s in sched), default=0.0)


def score_bench_rep(runs):
    passed = sum(bool(r.get("passed")) for r in runs)
    falls = sum(bool(r.get("fell")) for r in runs)
    sc = sum((r.get("self_contact_steps") or 0) > 0 for r in runs)
    fast = [float(r["peak_1s_m_s"]) for r in runs if str(r.get("tag", "")).startswith("MC") and cmd_max(r) >= FAST_CMD]
    med = round(statistics.median(fast), 3) if fast else NA
    return {"n": len(runs), "pass": passed, "falls": falls, "sc": sc, "mc_med": med}


def score_matrix(runs):
    return {
        "pass": sum(bool(r.get("passed")) for r in runs),
        "total": len(runs),
        "falls": sum(bool(r.get("fell")) for r in runs),
        "sc_runs": sum((r.get("self_contact_steps") or 0) > 0 for r in runs),
    }


def score_probe(probe_dir):
    if not probe_dir or not Path(probe_dir).is_dir():
        return MISSING
    rows = []
    for f in sorted(glob.glob(os.path.join(probe_dir, "*.json"))):
        try:
            row = json.loads(Path(f).read_text())
        except (OSError, ValueError):
            continue
        if isinstance(row, dict) and "case" in row:  # skips manifest.json and other non-run files
            rows.append(row)
    if not rows:
        return MISSING
    peaks = [float(r["peak_1s_fast_mps"]) for r in rows if r.get("peak_1s_fast_mps") is not None]
    return {
        "runs": len(rows),
        "falls": sum(bool(r.get("fell")) for r in rows),
        "sc_runs": sum(int(r.get("self_contact_ticks") or 0) > 0 for r in rows),
        "joint_pass": sum(bool(r.get("speed_and_safety_pass")) for r in rows),
        "mean_peak_1s": round(statistics.mean(peaks), 3) if peaks else NA,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--probe", default="", help="probe output dir (out_<NAME>) on this box")
    ap.add_argument("--root", default="./work/eval")
    a = ap.parse_args()

    base = Path(a.root) / a.tag
    missing = []

    # bench: fixed reps r0..r2, plus any extra bench_r* dirs found
    names = list(BENCH_BASE)
    extra = sorted(os.path.basename(p) for p in glob.glob(str(base / "bench_r*")) if os.path.isdir(p))
    names += [n for n in extra if n not in names]
    bench = {"pass": [], "falls": [], "sc": [], "mc_med": []}
    for n in names:
        runs = load_list(base / n / "results.json")
        if runs is None:
            missing.append(n)
            for k in bench:
                bench[k].append(MISSING)
            continue
        s = score_bench_rep(runs)
        bench["pass"].append(s["pass"])
        bench["falls"].append(s["falls"])
        bench["sc"].append(s["sc"])
        bench["mc_med"].append(s["mc_med"])
    present = [i for i, v in enumerate(bench["pass"]) if v != MISSING]
    bench_mean = round(statistics.mean(bench["pass"][i] for i in present), 2) if present else MISSING
    bench_falls_tot = sum(bench["falls"][i] for i in present)
    bench_sc_tot = sum(bench["sc"][i] for i in present)

    out = {"tag": a.tag}
    out["bench_pass"] = bench["pass"]
    out["bench_pass_mean"] = bench_mean
    out["bench_falls"] = bench["falls"]
    out["bench_sc_runs"] = bench["sc"]
    out["bench_mc_med_peak"] = bench["mc_med"]

    # dash / env: flat matrices, same pass/fall/sc counting
    matrices = {}
    for part in ("dash", "env"):
        runs = load_list(base / part / "results.json")
        if runs is None:
            missing.append(part)
            matrices[part] = MISSING
        else:
            matrices[part] = score_matrix(runs)
    out["dash"] = matrices["dash"]
    out["env"] = matrices["env"]

    # probe
    probe = score_probe(a.probe)
    if probe == MISSING:
        missing.append("probe")
    out["probe"] = probe

    # S: falls + self-contact runs over every present part
    S = bench_falls_tot + bench_sc_tot
    for part in (matrices["dash"], matrices["env"], probe):
        if part != MISSING:
            S += part["falls"] + part["sc_runs"]
    out["S"] = S
    out["S_complete"] = not missing and bench["pass"].count(MISSING) == 0
    out["missing"] = missing
    print(json.dumps(out, separators=(",", ":")))


if __name__ == "__main__":
    main()
