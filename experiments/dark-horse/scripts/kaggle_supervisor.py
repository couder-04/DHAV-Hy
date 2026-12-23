#!/usr/bin/env python3
"""Train in rounds and judge every 100 iterations, without a human in the loop.

    python scripts/kaggle_supervisor.py CONFIG.json --out DIR
    python scripts/kaggle_supervisor.py CONFIG.json --out DIR --eval-only CKPT --track NAME

Kaggle cannot be read while a kernel runs, so the go or no-go lives here. Each track owns a
GPU and a queue of variants. Every checkpoint is exported, driven in standalone MuJoCo and
scored on the predicted 100 m time plus penalties. A variant that stops improving is killed
and the next one warm-starts from the best checkpoint the track has found. Every decision is
appended to progress.jsonl, one line per 100 iterations.

Score, seconds, lower is better:
    T = (100 + D) / v              D distance lost to the launch, v lane speed
    + 20 fell  + 5 fell with 10 kg
    + 10 per second of internal contact + 1 per 50 N peak
    + 0.05 per degree of heading drift past 5
    + 5 per metre of track std past 0.03 + 10 per metre of track below 0.22
    + 3 if an armed launch was already moving at the go signal
    + 4 per unit mean relative tracking error at the low commands
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PY = sys.executable
slots = threading.Semaphore(2)
log_lock = threading.Lock()


def run(cmd, timeout=1500, **kw):
    return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, cwd=ROOT, **kw)


def evaluate(ckpt: Path, out: Path, cmd: float, armed: bool, seconds: float = 6.0,
             low: tuple = ()) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    r = run([PY, "scripts/export_gait.py", str(ckpt), "--out", str(out / "export")])
    if r.returncode:
        return {"error": r.stderr[-400:]}
    pol = str(out / "export/final.pt")
    names = ["nominal", "10kg_z14"] + (["armed"] if armed else ["go_at_spawn"])
    with slots:
        run([PY, "scripts/launch_eval.py", pol, "--out", str(out), "--cmd", str(cmd), "--procs", "3",
             "--seconds", str(seconds), "--only", *names])
        run([PY, "scripts/show_collisions.py", pol, "--cmd", str(cmd), "--seconds", str(seconds),
             "--headless", "--json", str(out / "coll.json")])
        # One policy has to serve the whole stick: the rules forbid switching.
        ps = [subprocess.Popen([PY, "scripts/launch_eval.py", pol, "--out", str(out / f"low_{c}"), "--cmd", str(c),
                                "--procs", "1", "--seconds", str(seconds), "--only", "nominal"],
                               cwd=ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL) for c in low]
        for p_ in ps:
            p_.wait(timeout=900)
    m = json.load(open(out / "metrics.json"))
    c = json.load(open(out / "coll.json"))
    v_low = {}
    for c_ in low:
        f = out / f"low_{c_}/metrics.json"
        if f.exists():
            v_low[str(c_)] = round(json.load(open(f))["nominal"]["v_end"], 3)
    return score(m, c, armed, v_low)


def score(m: dict, c: dict, armed: bool, v_low: dict | None = None) -> dict:
    n = m["nominal"]
    a = m.get("armed")
    v = max(n["v_end"], 0.5)
    T_nom = (100.0 + max(n["deficit_m"], 0.0)) / v
    T = T_nom
    pen = {}
    if a is not None:
        va = max(a["v_end"], 0.5)
        T = (100.0 + max(a["deficit_m"], 0.0)) / va
        if abs(a["v_at_go"]) > 0.4:
            pen["rolling_start"] = 3.0
    if n["fell"]:
        pen["fell"] = 20.0
    if m["10kg_z14"]["fell"]:
        pen["fell10"] = 5.0
    peak = max([p["peak"] for p in c["pairs"].values()] or [0.0])
    pen["contact"] = 10.0 * c["contact_s"] + peak / 50.0
    drift = abs(n["heading_drift_deg"])
    pen["drift"] = 0.05 * max(0.0, drift - 5.0)
    tf, tr = c.get("track_front"), c.get("track_rear")
    if tf and tr:
        pen["track_std"] = 5.0 * max(0.0, max(tf[1], tr[1]) - 0.03)
        pen["track_low"] = 10.0 * max(0.0, 0.22 - min(tf[0], tr[0]))
    v_low = v_low or {}
    if v_low:
        pen["low_track"] = 4.0 * sum(abs(v_ - float(k)) / float(k) for k, v_ in v_low.items()) / len(v_low)
    S = T + sum(pen.values())
    return {"S": round(S, 3), "T": round(T, 3), "T_nom": round(T_nom, 3), "v": round(v, 3),
            "D": round(n["deficit_m"], 3), "t2.8": n["t_to"]["2.8"], "x1s": round(n["x_1s"] or 0.0, 3),
            "t2.8_armed": a["t_to"]["2.8"] if a else None, "v_at_go": round(a["v_at_go"], 3) if a else None,
            "contact_s": round(c["contact_s"], 4), "peak_N": round(peak, 1),
            "track_f": tf, "track_r": tr, "wheel_gap": c.get("wheel_gap_min"), "ipsi": c.get("ipsi_min"),
            "drift": round(n["heading_drift_deg"], 1), "fell": n["fell"], "fell10": m["10kg_z14"]["fell"],
            "z_rest": round(n["z_rest"], 3), "v_low": v_low, "pen": {k: round(v_, 3) for k, v_ in pen.items()}}


class Track(threading.Thread):
    def __init__(self, t: dict, cfg: dict, out: Path, deadline: float):
        super().__init__(daemon=True)
        self.t, self.cfg, self.out, self.deadline = t, cfg, out / t["name"], deadline
        self.out.mkdir(parents=True, exist_ok=True)
        self.best_S, self.best_ckpt = float("inf"), None
        self.progress = out / "progress.jsonl"

    def note(self, rec: dict) -> None:
        rec = {"track": self.t["name"], "time_h": round((time.time() - START) / 3600, 2), **rec}
        with log_lock:
            with open(self.progress, "a") as f:
                f.write(json.dumps(rec) + "\n")
        print("[sup]", json.dumps(rec), flush=True)

    def train(self, v: dict) -> None:
        tag = v["tag"]
        warm = str(self.best_ckpt or self.cfg["warm_dir"] + "/" + self.t["warm"])
        env = dict(os.environ, PY=PY, DEVICE=self.cfg.get("device", "cuda:{gpu}").format(gpu=self.t["gpu"]),
                   NUM_ENVS=str(self.cfg["envs"]), MAX_ITER=str(self.cfg["max_iters"]), RUN_NAME=tag,
                   FOREGROUND="1", TASK="xTerra-Mjlab-Velocity-Launch-Dhav1w", EXPERIMENT=f"mjlab/{tag}",
                   **{k: str(x) for k, x in {**self.cfg["common"], **self.t["env"], **v["env"]}.items()})
        d = self.out / tag
        d.mkdir(parents=True, exist_ok=True)
        log = open(d / "stdout.log", "w")
        p = subprocess.Popen(["bash", "scripts/train_hs_dhav1w.sh", "--warm_start", warm], cwd=ROOT, env=env,
                             stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        self.note({"tag": tag, "event": "start", "warm": warm, "env": v["env"]})
        done, k_best, S_best, bad, reason = set(), 0, float("inf"), 0, "finished"
        run_dir = None
        while True:
            alive = p.poll() is None
            if run_dir is None:
                c = [r for r in sorted((ROOT / "logs").rglob(f"*_{tag}")) if r.is_dir()]
                run_dir = c[-1] if c else None
            new = []
            if run_dir is not None:
                new = sorted(((int(m.stem.split("_")[1]), m) for m in run_dir.glob("model_*.pt")
                              if int(m.stem.split("_")[1]) % 100 == 0 and int(m.stem.split("_")[1]) > 0
                              and int(m.stem.split("_")[1]) not in done), key=lambda x: x[0])
            for k, ck in new[-1:]:                 # behind schedule: judge the newest, skip the rest
                done.update(x for x, _ in new)
                time.sleep(3)                      # let the writer finish
                try:
                    r = evaluate(ck, d / f"eval/model_{k}", self.cfg["cmd"], bool(self.t.get("armed")),
                                 low=tuple(self.cfg.get("low_cmds", ())))
                except Exception as e:             # a failed eval is not a failed policy
                    self.note({"tag": tag, "k": k, "event": "eval_error", "error": str(e)[:200]})
                    continue
                if "S" not in r:
                    self.note({"tag": tag, "k": k, "event": "eval_error", **r})
                    continue
                self.note({"tag": tag, "k": k, **r})
                if r["S"] < S_best - 0.02:
                    S_best, k_best = r["S"], k
                if r["S"] < self.best_S:
                    self.best_S = r["S"]
                    self.best_ckpt = self.out / "best.pt"
                    shutil.copy2(ck, self.best_ckpt)
                    shutil.rmtree(self.out / "params", ignore_errors=True)
                    shutil.copytree(run_dir / "params", self.out / "params")
                    json.dump({"tag": tag, "k": k, **r}, open(self.out / "best.json", "w"), indent=1)
                bad = bad + 1 if r["fell"] else 0
                if k >= self.cfg["min_iters"] and bad >= 2:
                    reason = "fell twice in a row"
                elif k >= self.cfg["min_iters"] and k - k_best >= self.cfg["patience"]:
                    reason = f"no gain since {k_best}"
                else:
                    continue
                os.killpg(p.pid, signal.SIGTERM)
            if reason != "finished":
                break
            if time.time() > self.deadline:
                reason = "time limit"
                if alive:
                    os.killpg(p.pid, signal.SIGTERM)
                break
            if not alive and not new:
                break
            time.sleep(20)
        try:
            p.wait(timeout=60)
        except subprocess.TimeoutExpired:
            os.killpg(p.pid, signal.SIGKILL)
        if run_dir is not None:
            for f in run_dir.glob("events.out*"):
                shutil.copy2(f, d / f.name)
            shutil.rmtree(run_dir, ignore_errors=True)
        self.note({"tag": tag, "event": "stop", "reason": reason, "k_best": k_best, "S_best": S_best,
                   "exit": p.returncode})

    def run(self) -> None:
        for v in self.t["queue"]:
            if time.time() > self.deadline:
                break
            try:
                self.train(v)
            except Exception as e:
                self.note({"tag": v["tag"], "event": "train_error", "error": repr(e)[:300]})


def final(track: Path, cfg: dict) -> None:
    """Full examination of a track's best: every scenario, a dash, collisions at three speeds."""
    if not (track / "best.pt").exists():
        return
    e = track / "final"
    e.mkdir(exist_ok=True)
    run([PY, "scripts/export_gait.py", str(track / "best.pt"), "--out", str(e / "export")])
    pol = str(e / "export/final.pt")
    r = run([PY, "scripts/launch_eval.py", pol, "--out", str(e), "--cmd", str(cfg["cmd"]), "--procs", "4", "--dash"], timeout=3000)
    print(r.stdout[-2500:], flush=True)
    for c in (1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0):
        q = run([PY, "scripts/show_collisions.py", pol, "--cmd", str(c), "--seconds", "9", "--headless",
                 "--json", str(e / f"coll_{c}.json")])
        print(track.name, "cmd", c, q.stdout[-500:], flush=True)
        run([PY, "scripts/launch_eval.py", pol, "--out", str(e / f"sweep_{c}"), "--cmd", str(c), "--procs", "1",
             "--seconds", "9", "--only", "nominal"])


START = time.time()
if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("config", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--eval-only", type=Path, default=None)
    ap.add_argument("--armed", action="store_true")
    a = ap.parse_args()
    cfg = json.load(open(a.config))
    a.out.mkdir(parents=True, exist_ok=True)
    if a.eval_only:
        print(json.dumps(evaluate(a.eval_only, a.out / "eval_only", cfg["cmd"], a.armed), indent=1))
        sys.exit(0)
    deadline = START + cfg["limit_h"] * 3600
    tracks = [Track(t, cfg, a.out, deadline) for t in cfg["tracks"]]
    for i, t in enumerate(tracks):
        t.start()
        time.sleep(90 if i + 1 < len(tracks) else 0)      # stagger the warp kernel compile
    for t in tracks:
        t.join()
    for t in cfg["tracks"]:
        final(a.out / t["name"], cfg)
    print("supervisor done", flush=True)
