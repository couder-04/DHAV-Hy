#!/usr/bin/env python3
"""Automatic RMA training loop judged by the benchmark gate in the evaluator's physics.

candidate = phase 1 (mjlab PPO, warm start)  ->  phase 2 (adaptation module)  ->  gate_score.py (CPU MuJoCo evaluator)
            -> leaderboard row. The next candidate is taken from autoloop/queue.json if it holds one (edit it any
time), otherwise proposed by rules from the failures of the latest/best candidate.
Ranking (benchmark order): fewest gate failures, then most sideways/yaw commands tracked, then max reliable speed,
then mean speed at a 6 m/s command. Stops when the time budget is spent or a candidate has 0 gate failures AND tracks
every sideways/yaw command; then copies the best candidate to autoloop/best/.

    python scripts/auto_loop.py --hours 9 [--state autoloop]
"""
from __future__ import annotations
import argparse, copy, glob, json, os, re, shutil, subprocess, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY = str(ROOT / ".venv" / "bin" / "python")
TASK = "xTerra-Mjlab-Velocity-RMA9-Dhav1w"
BASE_CKPT = str(ROOT / "rma4-training/logs/him_rsl_rl/mjlab/rma4/rma4/2026-11-04_05-39-04_rma4_stability_2000/model_1999.pt")

DEFAULT_ENV = {"R7_COUNT_FALLS": "1", "R7_STAND": "0.20", "R7_STAND_HIP_W": "3.0", "R7_TERM_W": "2.0",
               "R7_TORQUE_W": "0.2", "R9_FWD": "0.05", "R9_ATCAP": "0.15", "R9_HEADING": "0.25", "R9_LOW": "0.25",
               "R9_VY": "1.0", "R9_WZ": "1.5", "R9_SELF_W": "2.0", "R9_SELF_TERM": "1", "R9_DR": "1", "XT_ACTOR_HISTORY_LEN": "25"}


def log(msg, st):
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    with open(st / "loop.log", "a") as f: f.write(line + "\n")


def run(cmd, env_extra, logfile, timeout):
    env = dict(os.environ); env.update({k: str(v) for k, v in env_extra.items()})
    with open(logfile, "w") as f:
        try:
            p = subprocess.run([str(c) for c in cmd], cwd=ROOT, env=env, stdout=f, stderr=subprocess.STDOUT, timeout=timeout)
            return p.returncode
        except subprocess.TimeoutExpired:
            return -9


def latest_ckpt(name):
    best, bi = None, -1
    for p in glob.glob(str(ROOT / f"logs/him_rsl_rl/mjlab/rma4/*/*_{name}/model_*.pt")):
        i = int(re.search(r"model_(\d+)\.pt", p).group(1))
        if i > bi: best, bi = p, i
    return best


def tracking_score(results):
    """Number of sideways / yaw commands tracked (right sign, >= 50 % of the command)."""
    n = 0
    for r in results:
        if r["group"] in ("lat", "yaw") and not r["reasons"]:
            k, key = (1, "vy") if r["group"] == "lat" else (2, "wz")
            c, v = r["cmd"][k], r.get(key, 0.0)
            if c * v > 0 and abs(v) >= 0.5 * abs(c): n += 1
    return n


def score_candidate(cdir):
    j = json.loads((cdir / "gate" / "gate.json").read_text())
    S, R = j["summary"], j["results"]
    row = dict(gate_fails=S["gate_fails"], n_cases=S["n_cases"], tracked=tracking_score(R),
               max_reliable=S["max_reliable_speed"], mean_v6=S["mean_v6"] if S["mean_v6"] == S["mean_v6"] else 0.0,
               failed=S["failed"])
    row["key"] = (row["gate_fails"], -row["tracked"], -row["max_reliable"], -row["mean_v6"])
    return row


def propose(prev_spec, row, best_ckpt, idx):
    """Rule-based next candidate from the failures of the last candidate."""
    spec = copy.deepcopy(prev_spec)
    env = spec["env"]; notes = []
    names = [f[0] for f in row["failed"]]
    reasons = " ".join(" ".join(f[1]) for f in row["failed"])
    f = lambda k: float(env[k])
    if "fwd0" in names:
        env["R7_STAND"] = str(min(0.40, f("R7_STAND") + 0.10)); env["R7_STAND_HIP_W"] = str(f("R7_STAND_HIP_W") + 2); notes.append("standing up")
    if row["tracked"] < 6:
        env["R9_FWD"] = "0.02"; env["R9_ATCAP"] = str(max(0.05, f("R9_ATCAP") - 0.05)); env["R9_HEADING"] = str(max(0.10, f("R9_HEADING") - 0.05))
        env["R9_LOW"] = str(min(0.35, f("R9_LOW") + 0.05)); notes.append("more lateral/yaw")
    if "torque" in reasons:
        env["R7_TORQUE_W"] = str(f("R7_TORQUE_W") * 2); notes.append("torque x2")
    if "selfcoll" in reasons:
        env["R9_SELF_W"] = str(f("R9_SELF_W") + 2.0); env["R7_TERM_W"] = str(f("R7_TERM_W") + 1.0); notes.append("self-collision penalty up")
    if any(k in reasons for k in ("trunk", "tilt")):
        env["R7_TERM_W"] = str(f("R7_TERM_W") + 1.0); notes.append("termination penalty up")
    if "fell" in reasons:
        env["R7_TERM_W"] = str(f("R7_TERM_W") + 1.0); notes.append("falls -> term penalty up")
    if not notes:
        spec["iters1"] = int(spec["iters1"] * 1.5); notes.append("longer training")
    spec["name"] = f"auto{idx}"; spec["warm"] = best_ckpt or spec["warm"]; spec["notes"] = "; ".join(notes)
    return spec


def write_board(st, rows):
    rows = sorted(rows, key=lambda r: r["key"])
    lines = ["| rank | candidate | gate fails | sideways/yaw tracked | max reliable (m/s) | v@6 (m/s) | notes |", "|---|---|---|---|---|---|---|"]
    for i, r in enumerate(rows):
        lines.append(f"| {i + 1} | {r['name']} | {r['gate_fails']}/{r['n_cases']} | {r['tracked']} | {r['max_reliable']:.1f} | {r['mean_v6']:.2f} | {r.get('notes', '')} |")
    (st / "leaderboard.md").write_text("\n".join(lines) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hours", type=float, default=9.0); ap.add_argument("--state", default="autoloop")
    ap.add_argument("--stop_on_pass", action="store_true", help="stop at the first gate-clean candidate (default: keep improving)")
    ap.add_argument("--min_candidate_min", type=float, default=60.0, help="do not start a candidate with less time left")
    a = ap.parse_args()
    st = ROOT / a.state; (st / "cands").mkdir(parents=True, exist_ok=True)
    t_end = time.time() + a.hours * 3600
    qf = st / "queue.json"
    if not qf.exists(): qf.write_text("[]")
    rows = [json.loads(l) for l in (st / "leaderboard.jsonl").read_text().splitlines()] if (st / "leaderboard.jsonl").exists() else []
    for r in rows: r["key"] = tuple(r["key"])
    done_names = {r["name"] for r in rows}
    last_spec, idx = None, len(rows) + 1
    log(f"auto loop start: budget {a.hours} h, {len(rows)} candidates already on the board", st)
    while True:
        left_min = (t_end - time.time()) / 60
        if left_min < a.min_candidate_min:
            log(f"stopping: {left_min:.0f} min left < {a.min_candidate_min:.0f}", st); break
        queue = [q for q in json.loads(qf.read_text()) if q["name"] not in done_names]
        best = sorted(rows, key=lambda r: r["key"])[0] if rows else None
        if queue:
            spec = queue[0]
        elif last_spec is not None and best is not None:
            lastrow = next((r for r in rows if r["name"] == last_spec["name"]), best)
            spec = propose(last_spec if lastrow is not best else best["spec"], lastrow, best.get("phase1_ckpt"), idx)
            log(f"proposed {spec['name']}: {spec['notes']}", st)
        else:
            log("queue empty and nothing to learn from yet; stop", st); break
        spec.setdefault("env", {}); spec["env"] = {**DEFAULT_ENV, **spec["env"]}
        spec.setdefault("warm", BASE_CKPT); spec.setdefault("iters1", 1500); spec.setdefault("envs1", 2048)
        spec.setdefault("lr", 3e-4); spec.setdefault("ent", 0.003); spec.setdefault("iters2", 300); spec.setdefault("envs2", 512)
        name = spec["name"]; cdir = st / "cands" / name; cdir.mkdir(parents=True, exist_ok=True)
        (cdir / "spec.json").write_text(json.dumps(spec, indent=1))
        log(f"=== candidate {name} ({left_min:.0f} min left): {spec.get('notes', 'queued')} ===", st)
        t0 = time.time()
        rc = run([PY, "scripts/train_rma9.py", "--task", TASK, "--num_envs", spec["envs1"], "--max_iterations", spec["iters1"],
                  "--learning_rate", spec["lr"], "--entropy_coef", spec["ent"], "--logger", "tensorboard",
                  "--run_name", name, "--warm_start", spec["warm"]], spec["env"], cdir / "phase1.log", timeout=int(left_min * 60 - 600))
        ck = latest_ckpt(name)
        log(f"phase1 rc={rc} ckpt={ck} ({(time.time() - t0) / 60:.0f} min)", st)
        if ck is None:
            rows.append(dict(name=name, gate_fails=999, n_cases=0, tracked=0, max_reliable=0, mean_v6=0, failed=[], key=(999, 0, 0, 0), notes="phase1 failed", spec=spec))
        else:
            rc = run([PY, "scripts/train_rma9_phase2.py", "--phase1", ck, "--task", TASK, "--iters", spec["iters2"],
                      "--num-envs", spec["envs2"], "--out", str(cdir)], spec["env"], cdir / "phase2.log", timeout=3600)
            log(f"phase2 rc={rc} ({(time.time() - t0) / 60:.0f} min total)", st)
            rc = run([PY, "scripts/gate_score.py", "--policy", str(cdir / "final.pt"), "--out", str(cdir / "gate"), "--workers", 8],
                      {}, cdir / "gate.log", timeout=1800)
            try:
                row = score_candidate(cdir); row.update(name=name, notes=spec.get("notes", ""), spec=spec, phase1_ckpt=ck)
            except Exception as e:
                row = dict(name=name, gate_fails=999, n_cases=0, tracked=0, max_reliable=0, mean_v6=0, failed=[], key=(999, 0, 0, 0), notes=f"scoring failed {e}", spec=spec)
            log(f"RESULT {name}: gate_fails={row['gate_fails']}/{row['n_cases']} tracked={row['tracked']} max_reliable={row['max_reliable']:.1f} v6={row['mean_v6']:.2f}", st)
            rows.append(row)
        done_names.add(name); last_spec = spec; idx += 1
        with open(st / "leaderboard.jsonl", "w") as f:
            for r in rows: f.write(json.dumps(r, default=list) + "\n")
        write_board(st, rows)
        best = sorted(rows, key=lambda r: r["key"])[0]
        if (st / "cands" / best["name"] / "final.pt").exists():
            shutil.rmtree(st / "best", ignore_errors=True); shutil.copytree(st / "cands" / best["name"], st / "best", ignore=shutil.ignore_patterns("*.log"))
            (st / "best" / "WHICH").write_text(f"{best['name']} gate_fails={best['gate_fails']} tracked={best['tracked']} max_reliable={best['max_reliable']}\n")
        if a.stop_on_pass and best["gate_fails"] == 0 and best["tracked"] >= 6:
            log(f"STOP: {best['name']} passes the gate and tracks sideways/yaw", st); break
    log("auto loop finished; best candidate is in " + str(st / "best"), st)


if __name__ == "__main__":
    main()
