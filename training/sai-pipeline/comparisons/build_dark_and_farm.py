#!/usr/bin/env python3
"""Builds comparisons/DARK_AND_FARM.md and comparisons/raw/farm_summary.json from
  - comparisons/raw/dark_eval/<policy>/{flat,terrain08,terrain12}/runs.csv   (dark's scripts/eval_policy_dhav1w.py)
  - comparisons/raw/farm/<policy>_<farm>.json                                (envsuite results.json, farm_base and farm_speed; large, not kept in git)
Run from anywhere: python3 comparisons/build_dark_and_farm.py"""
import csv, json
from pathlib import Path

HERE = Path(__file__).resolve().parent
RAW = HERE / "raw"
POLS = [("d2_1500", "d2 (1,500 it)"), ("d2m_1500", "d2m (3,000 it)"), ("h100_it1142", "H100, it 1,142"),
        ("h100_it1677", "H100, final (it 1,677)"), ("a100_it1839", "A100-run, it 1,839")]

def f(x, nd=2):
    return "-" if x is None else (f"{x:.{nd}f}" if isinstance(x, (int, float)) else str(x))

def rows(path):
    try: return list(csv.DictReader(open(path)))
    except Exception: return []

out = ["# dark evaluator and farm scores\n"]
w = out.append

# ---------------- dark evaluator ----------------
w("## 1. dark's evaluator (`scripts/eval_policy_dhav1w.py`, flat command sweep and terrain passes)\n")
w("Run on a CPU, 12 s per command with the first 6 s discarded (flat), and 8 s per command with 2.5 s discarded (terrain), using `comparisons/deploy/deploy_stick6.5.yaml`. "
  "The numbers are the steady-state mean speeds the robot actually reached.\n")
w("### Forward command: speed reached (m/s)\n")
cmds = ["1.0", "2.0", "3.0", "4.0", "5.0", "6.0", "6.5"]
w("| Policy | " + " | ".join(f"cmd {c}" for c in cmds) + " | all alive |"); w("|---|" + "---|" * (len(cmds) + 1))
for key, label in POLS:
    r = [x for x in rows(RAW / "dark_eval" / key / "flat" / "runs.csv") if x["axis"] == "forward"]
    d = {x["cmd_vx"]: x for x in r}
    cells = [f(float(d[c]["vx_mean"])) if c in d else "-" for c in cmds] if r else ["-"] * len(cmds)
    alive = "yes" if r and all(x["fell"] in ("False", "0", "") for x in r) else ("**no**" if r else "-")
    w(f"| {label} | " + " | ".join(cells) + f" | {alive} |")
w("")
w("### Turn and sideways commands at a standstill: response reached\n")
w("For each policy: the largest yaw rate it reached over commands of -2 to +2 rad/s (a policy that follows turn commands would reach about 2), and the largest sideways speed over commands of -1.5 to +1.5 m/s.\n")
w("| Policy | max yaw rate reached (rad/s), commands up to 2.0 | max sideways speed reached (m/s), commands up to 1.5 | falls in these runs |")
w("|---|---|---|---|")
for key, label in POLS:
    rr = rows(RAW / "dark_eval" / key / "flat" / "runs.csv")
    y = [abs(float(x["yaw_mean"])) for x in rr if x["axis"] == "yaw"]
    l = [abs(float(x["vy_mean"])) for x in rr if x["axis"] == "lateral"]
    fl = sum(1 for x in rr if x["axis"] in ("yaw", "lateral") and x["fell"] not in ("False", "0", ""))
    w(f"| {label} | {f(max(y) if y else None)} | {f(max(l) if l else None)} | {fl} |")
w("")
w("### Terrain: progress in 8 s and height climbed (stairs), by forward command\n")
w("| Policy | uneven (6 cm bumps), progress at cmd 1 / 2 / 3 | stairs 8 cm, progress at 1 / 2 / 3 | stairs 8 cm, height climbed at 1 / 2 / 3 | stairs 12 cm, height climbed at 1 / 2 / 3 |")
w("|---|---|---|---|---|")
for key, label in POLS:
    t8 = rows(RAW / "dark_eval" / key / "terrain08" / "runs.csv"); t12 = rows(RAW / "dark_eval" / key / "terrain12" / "runs.csv")
    def pick(rr, terr, col):
        return " / ".join(f(float(next((x[col] for x in rr if x["terrain"] == terr and x["cmd_vx"] == c), "nan")), 1) for c in ("1.0", "2.0", "3.0")) if rr else "-"
    w(f"| {label} | {pick(t8, 'uneven', 'progress_m')} | {pick(t8, 'stairs', 'progress_m')} m | {pick(t8, 'stairs', 'ascent_m')} m | {pick(t12, 'stairs', 'ascent_m')} m |")
w("")

# ---------------- farms ----------------
summary = {}
def load(key, farm):
    try: return json.load(open(RAW / "farm" / f"{key}_{farm}.json"))
    except Exception: return None

w("## 2. Farm scores (the latest evaluation suite, v1.2.2, run on a CPU)\n")
w("`farm_base` is the standard scenario set; the score is the mean of the scenario scores (0 to 100, higher is better), with falls counted across all trials. "
  "`farm_speed` is five courses (flat, grass, marble, bumps 5 cm and 10 cm) with a lane-keeping driver steering the robot; its own score is the mean 100 m time and **any fall or lane exit voids it**.\n")
w("| Policy | farm_base score | farm_base falls | farm_speed course-set score | farm_speed falls | farm_speed score (mean 100 m time) |")
w("|---|---|---|---|---|---|")
for key, label in POLS:
    b, s = load(key, "farm_base"), load(key, "farm_speed")
    row = {}
    for nm, d in (("farm_base", b), ("farm_speed", s)):
        if not d: continue
        sc = {k: dict(score=v.get("score"), falls=v.get("falls"), trials=v.get("trials"), mean_vx=v.get("mean_vx"), progress=v.get("progress"), termination=v.get("termination_reason"))
              for k, v in d["scenarios"].items()}
        row[nm] = dict(aggregate=d["aggregate"].get("score"), falls=d["aggregate"].get("falls"), farm=d.get("farm"), scenarios=sc)
    summary[key] = row
    fs = (s or {}).get("farm") or {}
    w(f"| {label} | {f(b['aggregate']['score'], 1) if b else '-'} | {b['aggregate']['falls'] if b else '-'} | {f(s['aggregate']['score'], 1) if s else '-'} | {s['aggregate']['falls'] if s else '-'} | "
      + (f"**{fs['score']:.2f} s**" if fs.get("score") is not None else f"**no score** ({fs.get('note', 'n/a')})") + " |")
w("")

w("### farm_speed courses (lane-keeping driver)\n")
courses = ["course_flat", "course_grass", "course_marble", "course_bumps_5cm", "course_bumps_10cm"]
w("Each cell: scenario score, mean forward speed, how the run ended.\n")
w("| Policy | " + " | ".join(courses) + " |"); w("|---|" + "---|" * len(courses))
for key, label in POLS:
    d = load(key, "farm_speed")
    cells = []
    for c in courses:
        v = (d or {}).get("scenarios", {}).get(c)
        cells.append("-" if not v else f"{f(v.get('score'), 1)}, {f(v.get('mean_vx'))} m/s, {v.get('termination_reason')}")
    w(f"| {label} | " + " | ".join(cells) + " |")
w("")

w("### farm_base scenarios (score)\n")
names = ["dash_standing", "turn_at_speed", "composite_60s", "stress_push", "stress_obstacle", "stress_slope", "stress_friction", "stress_payload_mass", "cmd_sweep_flat", "top_speed_fine"]
w("| Policy | " + " | ".join(names) + " |"); w("|---|" + "---|" * len(names))
for key, label in POLS:
    d = load(key, "farm_base")
    cells = []
    for n in names:
        v = (d or {}).get("scenarios", {}).get(n)
        cells.append("-" if not v else f"{f(v.get('score'), 1)}")
    w(f"| {label} | " + " | ".join(cells) + " |")
w("")
w("Scenario scores are from the suite's own scoring (`farm_base/scoring/scoring_v1.md` in `farm_suite/`). The suite also prints a gate result; it failed for every policy here. "
  "Single seed set per policy; the full result files (about 1.5 MB each) are not kept in git, only the summary in `comparisons/raw/farm_summary.json`.\n")

(HERE / "DARK_AND_FARM.md").write_text("\n".join(out) + "\n")
json.dump(summary, open(RAW / "farm_summary.json", "w"), indent=1)
print("wrote DARK_AND_FARM.md and raw/farm_summary.json")
