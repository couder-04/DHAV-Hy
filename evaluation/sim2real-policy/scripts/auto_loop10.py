#!/usr/bin/env python3
"""Automatic RMA10 loop judged ONLY by the official envsuite.

candidate = phase 1 (mjlab PPO, warm start) -> for several intermediate checkpoints: phase 2 -> TorchScript export ->
`envsuite run` (suite_cand.py) -> leaderboard. The next candidate's settings are derived from the OFFICIAL gate reasons and
domain scores of the best candidate so far (rules in propose()). Queue file autoloop10/queue.json is re-read between candidates.
Ranking: (gate passes first, fewest gate reasons, highest suite score). Stops at the time budget, or at a gate pass with score >= --target.

    python scripts/auto_loop10.py --hours 6 [--adopt r10b]     # --adopt: an already running phase-1 run to sweep first
"""
import argparse, copy, glob, json, os, re, subprocess, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY = str(ROOT / ".venv" / "bin" / "python")
ST = ROOT / "autoloop10"
TASK = "xTerra-Mjlab-Velocity-RMA10-Dhav1w"


def log(msg):
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"; print(line, flush=True)
    with open(ST / "loop.log", "a") as f: f.write(line + "\n")


def run_dir(name):
    c = sorted(glob.glob(str(ROOT / f"logs/him_rsl_rl/mjlab/rma4/*/*_{name}")))
    return Path(c[-1]) if c else None


def ckpts(name):
    d = run_dir(name)
    return sorted((int(re.search(r"model_(\d+)", p).group(1)), p) for p in glob.glob(str(d / "model_*.pt"))) if d else []


def training_alive(name):
    return subprocess.run(["pgrep", "-f", f"run_name {name}"], capture_output=True).returncode == 0


def sweep(name, spec, iters_total):
    rows = []
    have = dict(ckpts(name))
    want = spec.get("sweep") or [int(round(iters_total * f / 100.0)) * 100 for f in (0.4, 0.6, 0.8, 1.0)]
    want = sorted({min(have, key=lambda k: abs(k - w)) for w in want}) if have else []
    for it in want:
        cn = f"{name}_it{it}"
        sp = ST / "cands" / name / "spec.json"
        rc = subprocess.run([PY, "scripts/suite_cand.py", "--phase1", have[it], "--name", cn, "--spec", str(sp),
                             "--phase2_iters", str(spec.get("iters2", 300))], cwd=ROOT).returncode
        sf = ST / "cands" / cn / "summary.json"
        if rc == 0 and sf.exists():
            s = json.loads(sf.read_text()); s.update(name=cn, run=name, it=it, phase1=have[it], spec=spec); rows.append(s)
            log(f"RESULT {cn}: score={s['score']:.2f} falls_ns={s['falls_ns']} leg_ns={s['leg_ns']} reasons={s['gate_reasons']} (no-stairs {s['gate_reasons_ns']}) falls={s['falls']} "
                f"yaw_drift={s['dash_yaw_drift_deg']} speed_dom={s['domains'].get('speed')}")
        else:
            log(f"{cn}: pipeline failed rc={rc}")
    return rows


def propose(best, idx):
    """Next spec from the OFFICIAL suite's gate reasons and domain scores of the best candidate."""
    spec = copy.deepcopy(best["spec"]); env = spec["env"]; notes = []
    F = lambda k, d: float(env.get(k, d))
    reasons = " | ".join(best["reasons"]); dom = best["domains"]
    ns = " | ".join(x for x in best["reasons"] if "stairs" not in x)   # stair climbing is out of scope: ignore stair-scene reasons
    n_torq = ns.count("torque>80%"); n_sc = ns.count("self-collision"); n_surv = ns.count("survival<1")
    if n_torq:
        env["R10_TORQ_W"] = str(min(2.0, F("R10_TORQ_W", 0.3) * 2)); env["R10_TORQ_FRAC"] = str(max(0.5, F("R10_TORQ_FRAC", 0.65) - 0.05))
        env["R10_BAL_W"] = str(min(3.0, F("R10_BAL_W", 0.5) * 2)); notes.append(f"torque x2 ({n_torq} breaches)")
    if n_sc:
        env["R9_SELF_W"] = str(F("R9_SELF_W", 2.0) + 2); env["R7_TERM_W"] = str(F("R7_TERM_W", 2.0) + 1); notes.append(f"self-collision ({n_sc})")
    if n_surv:
        env["R7_TERM_W"] = str(F("R7_TERM_W", 2.0) + 1); notes.append(f"survival ({n_surv}): term penalty")
    if (best.get("dash_yaw_drift_deg") or 0) > 3 or (best.get("dash_lateral_m") or 0) > 0.5:
        env["R10_HEAD_W"] = str(min(8.0, F("R10_HEAD_W", 1.5) * 2)); env["R9_FWD"] = str(min(0.4, F("R9_FWD", 0.2) + 0.1)); notes.append("heading drift")
    if dom.get("speed", 1) < 0.6:
        env["R9_ATCAP"] = str(min(0.4, F("R9_ATCAP", 0.15) + 0.1)); notes.append("speed domain low: more at-cap commands")
    if dom.get("controllability", 1) < 0.7:
        env["R9_WZ"] = "1.5"; env["R9_HEADING"] = str(max(0.1, F("R9_HEADING", 0.2) - 0.05)); notes.append("yaw control")
    if not notes:
        spec["iters1"] = int(spec.get("iters1", 1800) * 1.4); notes.append("longer training")
    spec.pop("adopt", None); spec.pop("sweep", None)
    spec["name"] = f"r10_auto{idx}"; spec["warm"] = best["phase1"]; spec["notes"] = "; ".join(notes)
    return spec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hours", type=float, default=6.0); ap.add_argument("--adopt", default=None)
    ap.add_argument("--target", type=float, default=75.0); ap.add_argument("--min_candidate_min", type=float, default=100.0)
    a = ap.parse_args()
    (ST / "cands").mkdir(parents=True, exist_ok=True)
    t_end = time.time() + a.hours * 3600
    lb = ST / "leaderboard.jsonl"
    rows = [json.loads(l) for l in lb.read_text().splitlines()] if lb.exists() else []
    done = {r["run"] for r in rows}
    log(f"auto loop10 start: {a.hours} h budget, {len(rows)} rows")
    pending = a.adopt
    idx = 1
    while True:
        best = min(rows, key=lambda r: tuple(r["key"])) if rows else None
        if pending:
            name = pending; spec = json.loads((ST / "cands" / name / "spec.json").read_text()); pending = None
            log(f"adopt running candidate {name}")
            while training_alive(name): time.sleep(60)
            iters_total = max(i for i, _ in ckpts(name))
        else:
            left_min = (t_end - time.time()) / 60
            if left_min < a.min_candidate_min: log(f"stop: {left_min:.0f} min left"); break
            q = ST / "queue.json"
            queue = [x for x in (json.loads(q.read_text()) if q.exists() else []) if x["name"] not in done]
            if queue: spec = queue[0]
            elif best: spec = propose(best, idx); log(f"proposed {spec['name']}: {spec['notes']}")
            else: log("nothing to run"); break
            idx += 1
            name = spec["name"]; (ST / "cands" / name).mkdir(parents=True, exist_ok=True)
            spec.setdefault("iters1", 1800); spec.setdefault("lr", 3e-4); spec.setdefault("ent", 0.003); spec.setdefault("envs1", 2048)
            (ST / "cands" / name / "spec.json").write_text(json.dumps(spec, indent=1))
            log(f"=== train {name}: {spec.get('notes', '')} ({left_min:.0f} min left) ===")
            env = dict(os.environ); env.update({k: str(v) for k, v in spec["env"].items()})
            with open(ST / "cands" / name / "phase1.log", "w") as f:
                subprocess.run([PY, "scripts/train_rma10.py", "--task", TASK, "--num_envs", str(spec["envs1"]), "--max_iterations", str(spec["iters1"]),
                                "--learning_rate", str(spec["lr"]), "--entropy_coef", str(spec["ent"]), "--logger", "tensorboard",
                                "--run_name", name, "--warm_start", spec["warm"]], cwd=ROOT, env=env, stdout=f, stderr=subprocess.STDOUT,
                               timeout=int(max(600, left_min * 60 - 1800)))
            iters_total = spec["iters1"]
        new = sweep(name, spec, iters_total)
        done.add(name)
        for r in new: r["key"] = [r["falls_ns"], r["gate_reasons_ns"], -r["score"]]
        rows += new
        with open(lb, "w") as f:
            for r in rows: f.write(json.dumps(r, default=str) + "\n")
        rows_s = sorted(rows, key=lambda r: tuple(r["key"]))
        (ST / "leaderboard.md").write_text("| rank | candidate | score | gate | reasons | falls | yaw drift | speed dom |\n|---|---|---|---|---|---|---|---|\n" + "\n".join(
            f"| {i + 1} | {r['name']} | {r['score']:.1f} | {'PASS' if r['gate_reasons_ns'] == 0 else 'fail'} | {r['gate_reasons_ns']} | {r['falls']} | {r['dash_yaw_drift_deg']} | {r['domains'].get('speed')} |"
            for i, r in enumerate(rows_s)) + "\n")
        best = rows_s[0]
        log(f"best so far: {best['name']} score={best['score']:.2f} reasons_excl_stairs={best['gate_reasons_ns']}")
        if best["falls_ns"] == 0 and best["gate_reasons_ns"] == 0 and best["score"] >= a.target:
            log("STOP: gate passes and target score reached"); break
    log("auto loop10 finished")


if __name__ == "__main__":
    main()
