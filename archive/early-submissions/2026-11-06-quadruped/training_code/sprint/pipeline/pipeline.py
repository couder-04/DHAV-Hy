#!/usr/bin/env python3
"""Pipeline steps that do the choosing. The suite decides. The torque run limit, no falls and no self-contact are hard rules."""
import argparse
import json
import os
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
SPRINT = HERE.parent
H = SPRINT / "h100"
OUT = HERE / "out"
LOW = H / "g3_low.pt"
STICK = H / "g4_clock" / "deploy_stick6.5.yaml"
GATE = H / "g4_clock" / "deploy.yaml"
START_GAIT = SPRINT / "gait_d2_snapA.json"
RUN_LIMIT = 0.1001
TRIMS = (0.0, 0.08, 0.16, 0.24, 0.32, 0.40)


def child_env():
    e = dict(os.environ, CUDA_VISIBLE_DEVICES="-1")
    e.pop("SPRINT_CFG", None)
    return e


def build(gait, out, yaw_ref, residual=None, ramp=1.5, v_go=2.9, k=40):
    out.parent.mkdir(parents=True, exist_ok=True)
    cmd = [sys.executable, str(SPRINT / "clocktop.py"), str(LOW), str(gait), str(out), "--k", str(k), "--ramp", str(ramp), "--v_go", str(v_go), "--ky", "0.05",
           "--e_max", "0.35", "--yaw_ref", str(yaw_ref)]
    if residual:
        cmd += ["--residual", str(residual), "--res_vx", "6.2"]
    r = subprocess.run(cmd, cwd=SPRINT, env=child_env(), capture_output=True, text=True)
    if r.returncode != 0 or not out.exists():
        print(f"[pipeline] build failed for {out.name}: {r.stderr[-300:]}", flush=True)
        return False
    return True


def dash(policy, name, seeds=3):
    """The suite's standing dash at full stick. Returns one summary row."""
    o = OUT / "grades" / name
    o.mkdir(parents=True, exist_ok=True)
    cmd = [sys.executable, "-m", "envsuite", "run", "--policy", str(policy), "--deploy", str(STICK), "--vx-max", "6.5", "--scenarios", "dash_standing",
           "--out", str(o), "--episodes", str(seeds), "--workers", str(seeds), "--no-video", "--no-step-logs", "--plots", "none"]
    row = dict(name=name, policy=str(policy), times=[], mean=0.0, peak=0.0, run=9.9, drift=99.0, falls=seeds, self_s=9.9, legal=False)
    try:
        with open(o / "run.log", "w") as f:
            subprocess.run(cmd, cwd=H / "envsuite_pkg", env=child_env(), stdout=f, stderr=subprocess.STDOUT, timeout=1800)
        ps = [p[0] for p in json.load(open(o / "results.json"))["scenarios"]["dash_standing"]["points"]]
    except Exception as ex:
        print(f"[pipeline] {name}: no result ({ex}), see {o}/run.log", flush=True)
        return row
    times = [(p.get("dash") or {}).get("time_100m_s") for p in ps]
    done = [t for t in times if t]
    row.update(times=times, mean=round(100.0 * len(done) / sum(done), 3) if done else 0.0,
               peak=max((p.get("peak_vx_mps") or 0.0) for p in ps), run=max((p.get("sat80_max_run_s") or 0.0) for p in ps),
               drift=max(((p.get("dash") or {}).get("lateral_drift_m") or 0.0) for p in ps),
               falls=sum(1 for p in ps if p.get("survival", 0) != 1), self_s=max((p.get("self_collision_s") or 0.0) for p in ps))
    row["legal"] = len(done) == len(times) and row["falls"] == 0 and row["run"] <= RUN_LIMIT and row["self_s"] == 0.0
    return row


def show(rows):
    print(f"{'candidate':34s} {'100 m s':26s} {'mean':>6s} {'peak':>6s} {'torque':>7s} {'drift':>6s} {'falls':>5s} legal", flush=True)
    for r in sorted(rows, key=lambda x: (x["legal"], x["mean"]), reverse=True):
        print(f"{r['name']:34s} {str(r['times']):26s} {r['mean']:6.2f} {r['peak']:6.2f} {r['run']:7.2f} {r['drift']:6.2f} {r['falls']:5d} {r['legal']}", flush=True)


SEED_GAITS = HERE / "seed_gaits"
STARTS = ((1.5, 2.9), (2.5, 3.2), (1.5, 3.4))   # blend time s, wheel speed that starts it m/s
KS = (40, 90)                                    # heading correction strength: the fall seen so far is a yaw spin while accelerating


def calibrate(a):
    """The new fast gaits fall from a standing start, so each gets a sweep of start settings and heading trims."""
    gaits = sorted((OUT / "search").glob("gait_*.json")) + sorted(SEED_GAITS.glob("*.json")) + [START_GAIT]
    jobs = []
    for g in gaits:
        try:
            json.load(open(g))["params"]
        except Exception as ex:
            print(f"[pipeline] skipping {g.name}: {ex}", flush=True)
            continue
        if g == START_GAIT:
            jobs += [(g, t, 1.5, 2.9, 40) for t in TRIMS]
        else:
            jobs += [(g, t, r, v, kk) for t in (0.0, 0.12, 0.24) for r, v in STARTS for kk in KS]
    if os.environ.get("CAL_LIMIT"):
        jobs = jobs[: int(os.environ["CAL_LIMIT"])]
    print(f"[pipeline] {len(jobs)} candidates", flush=True)

    def one(job):
        g, t, r, v, kk = job
        name = f"cal_{g.stem}_{t:.2f}_r{r}_v{v}_k{kk}"
        p = OUT / "clocks" / f"{name}.pt"
        if not build(g, p, t, ramp=r, v_go=v, k=kk):
            return dict(name=name, policy=str(p), times=[], mean=0.0, peak=0.0, run=9.9, drift=99.0, falls=3, self_s=9.9, legal=False, gait=str(g), yaw_ref=t, ramp=r, v_go=v, k=kk)
        return dict(dash(p, name), gait=str(g), yaw_ref=t, ramp=r, v_go=v, k=kk)

    with ThreadPoolExecutor(a.jobs) as ex:
        rows = list(ex.map(one, jobs))
    show(rows)
    json.dump(rows, open(OUT / "calibrate.json", "w"), indent=1)
    legal = [r for r in rows if r["legal"]]
    if not legal:
        print("[pipeline] nothing legal. The included g4_clock stays the best known policy.", flush=True)
        sys.exit(1)
    best = max(legal, key=lambda r: r["mean"])
    json.dump(best, open(OUT / "best.json", "w"), indent=1)
    print(f"[pipeline] best: {best['name']}, {best['mean']} m/s mean, peak {best['peak']}", flush=True)


def gauntlet_dash(policy, name):
    """The 100 m dash in the repo-like physics (gauntlet.py, which reproduced the submission's 2.97 against the evaluator's 2.99)."""
    out = OUT / "grades" / (name + "_g.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run([sys.executable, str(SPRINT / "gauntlet.py"), "--policy", str(policy), "--deploy", str(STICK), "--stick", "6.5", "--tier", "screen",
                    "--only", "dash_flat", "--procs", "1", "--out", str(out)], cwd=SPRINT, env=child_env(), capture_output=True, text=True, timeout=1500)
    try:
        return json.load(open(out))["results"][0]
    except Exception as ex:
        print(f"[pipeline] gauntlet failed for {name}: {ex}", flush=True)
        return {}


def gcal(a):
    """Grades the searched gaits in the repo-like physics first, and in the suite (torque run rule) second."""
    gaits = sorted((OUT / "search").glob("gait_*.json"))
    rows = []
    for g in gaits:
        for t in [float(x) for x in a.trims.split(",")]:
            name = f"g_{g.stem}_{t:.2f}"
            p = OUT / "clocks" / f"{name}.pt"
            if not build(g, p, t):
                continue
            r = gauntlet_dash(p, name)
            su = dash(p, name + "_suite", seeds=3) if r.get("finished") else {}
            rows.append(dict(name=name, policy=str(p), gait=str(g), yaw_ref=t, g_mean=r.get("mean_speed", 0.0), g_peak=r.get("peak_1s", 0.0), g_y=r.get("y_end", 99.0),
                             g_fell=bool(r.get("fell")), g_time=r.get("t_finish"), suite_mean=su.get("mean", 0.0), suite_peak=su.get("peak", 0.0), suite_run=su.get("run", 9.9),
                             suite_falls=su.get("falls", 3), suite_legal=bool(su.get("legal"))))
            print(f"{name:34s} repo-like: mean {rows[-1]['g_mean']:.2f} peak {rows[-1]['g_peak']:.2f} y {rows[-1]['g_y']:.1f} fell {rows[-1]['g_fell']} | suite: mean {rows[-1]['suite_mean']:.2f} run {rows[-1]['suite_run']:.2f} falls {rows[-1]['suite_falls']} legal {rows[-1]['suite_legal']}", flush=True)
    json.dump(rows, open(OUT / "gcal.json", "w"), indent=1)


def best_or_start():
    p = OUT / "best.json"
    if p.exists():
        b = json.load(open(p))
        return Path(b["gait"]), float(b["yaw_ref"]), b
    return START_GAIT, 0.24, None


def cfg(_):
    """Training settings moved toward the suite. Reasons are in START_HERE.txt."""
    gp = os.environ.get("GAIT_JSON")
    gait = Path(gp) if gp else best_or_start()[0]
    (OUT / "train_gait.txt").write_text(str(gait))
    params = {k: v for k, v in json.load(open(gait))["params"].items() if k != "v_tgt"}
    c = json.load(open(H / "cfg_h100.json"))
    c.update(_why="training settings moved toward the suite: noise, end-of-episode rules, contact softness, motor spread",
             GAIT=params, NOISE_ANG_VEL=0.04, NOISE_GRAVITY=0.02, NOISE_JOINT_POS=0.006, NOISE_JOINT_VEL=0.1,
             MIN_KNEE_Z=-1.0, MIN_BASE_Z=0.12, SOLREF_RANGE=[0.015, 0.025], FRICTION_RANGE=[0.8, 1.0],
             MOTOR_STRENGTH_RANGE=[0.95, 1.05], GAIN_SCALE_RANGE=[0.95, 1.05], SUPPLY_VOLTAGE_RANGE=[0.97, 1.02],
             CRR_ZERO_PROB=0.8, RSI_PROB=0.3, SPRINT_FLAT_PROB=0.9, SPRINT_CURB_PROB=0.1, CURB_LEVEL_MAX=5, SPRINT_YAW_PROB=0.25,
             INIT_STD_LEGS=0.15, INIT_STD_WHEELS=0.10, LR_INIT=2e-5, LR_MIN=1e-5, LR_MAX=4e-5, EST_LR=5e-5, STOP_ALPHA=0.6)
    extra = json.loads(os.environ.get("CFG_EXTRA", "{}"))   # overrides for one run; REWARD_WEIGHTS merges instead of replacing
    rw = dict(c.get("REWARD_WEIGHTS", {}), **extra.pop("REWARD_WEIGHTS", {}))
    c.update(extra, REWARD_WEIGHTS=rw)
    json.dump(c, open(OUT / "cfg_train.json", "w"), indent=1)
    same = False  # the stride blend now follows the wheels, so the old warm start (trained with the estimator-driven blend) is not used
    warm = H / "warm_start.pt" if same else SPRINT.parent / "submission" / "final_weights.pt"
    (OUT / "warm.txt").write_text(str(warm))
    print(f"[pipeline] gait {gait.name}, warm start {warm.name}", flush=True)


def finish(a):
    gait, trim, best = best_or_start()
    ramp, vgo, kk = (best.get("ramp", 1.5), best.get("v_go", 2.9), best.get("k", 40)) if best else (1.5, 2.9, 40)
    rows = []
    if best:
        rows.append(dict(best, name="no_training_" + best["name"]))
    else:
        rows.append(dict(dash(H / "g4_clock" / "final.pt", "included_g4_clock"), gait=str(gait), yaw_ref=trim))
    pol = []
    for run in sorted((OUT / "train").glob("*")):
        pol += sorted(run.glob("policy_*.pt"), key=lambda p: int(p.stem.split("_")[1]))
    step = max(1, len(pol) // 8)
    chosen = [p for i, p in enumerate(pol, 1) if i % step == 0 or i == len(pol)]
    jobs = [(p, t) for p in chosen for t in (max(0.0, trim - 0.08), trim, trim + 0.08)]

    def one(job):
        p, t = job
        name = f"tr_{p.parent.name}_{p.stem}_{t:.2f}"
        c = OUT / "clocks" / f"{name}.pt"
        if not build(gait, c, t, residual=p, ramp=ramp, v_go=vgo, k=kk):
            return dict(name=name, policy=str(c), times=[], mean=0.0, peak=0.0, run=9.9, drift=99.0, falls=3, self_s=9.9, legal=False)
        return dash(c, name)

    if jobs:
        with ThreadPoolExecutor(a.jobs) as ex:
            rows += list(ex.map(one, jobs))
    show(rows)
    json.dump(rows, open(OUT / "finish.json", "w"), indent=1)
    legal = [r for r in rows if r["legal"]]
    if not legal:
        print("[pipeline] nothing legal. The included g4_clock stays the best known policy.", flush=True)
        sys.exit(1)
    w = max(legal, key=lambda r: r["mean"])
    F = OUT / "final"
    F.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(w["policy"], F / "final.pt")
    shutil.copyfile(GATE, F / "deploy.yaml")
    shutil.copyfile(STICK, F / "deploy_stick6.5.yaml")
    g = F / "gate"
    g.mkdir(exist_ok=True)
    with open(g / "run.log", "w") as f:
        subprocess.run([sys.executable, "-m", "envsuite", "run", "--policy", str(F / "final.pt"), "--deploy", str(F / "deploy.yaml"), "--out", str(g),
                        "--episodes", str(a.gate_episodes), "--workers", str(a.jobs * 2), "--no-video", "--no-step-logs", "--plots", "none"],
                       cwd=H / "envsuite_pkg", env=child_env(), stdout=f, stderr=subprocess.STDOUT)
    try:
        s = json.load(open(g / "results.json"))["selection"]
        gate = f"gate {'PASS' if s['gate']['pass'] else 'FAIL'}, problems {s['gate']['n_reasons']}, robust {s['robust_speed_mps']}, MRS {s['max_reliable_speed_mps']}, dash {s['dash'].get('time_100m_s')}, reasons {s['gate']['reasons'][:8]}"
    except Exception as ex:
        gate = f"gate result missing: {ex}"
    text = (f"winner: {w['name']}\nfull stick, 3 seeds: {w['times']} s, mean {w['mean']} m/s, peak {w['peak']} m/s, torque run {w['run']} s, drift {w['drift']} m\n"
            f"with deploy.yaml: {gate}\nfiles: {F}/final.pt, deploy.yaml, deploy_stick6.5.yaml\n"
            "This file keeps memory and its top gear runs a scripted gait. Check the rules allow that.\n")
    (F / "report.txt").write_text(text)
    print(text, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["calibrate", "cfg", "finish", "gcal"])
    ap.add_argument("--trims", default="0.0,0.12,0.24,0.36")
    ap.add_argument("--jobs", type=int, default=15)
    ap.add_argument("--gate_episodes", type=int, default=3, help="seeds for the full gate run in the finish step")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "search").mkdir(exist_ok=True)
    (OUT / "train").mkdir(exist_ok=True)
    {"calibrate": calibrate, "cfg": cfg, "finish": finish, "gcal": gcal}[args.step](args)
