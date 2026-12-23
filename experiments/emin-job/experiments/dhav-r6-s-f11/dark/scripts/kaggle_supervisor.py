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
import csv
import json
import os
import shlex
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
             low: tuple = (), k_now: int | None = None) -> dict:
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
        if armed:       # the crouch start folds the legs: count internal contact there too (2 kHz, every pair)
            run([PY, "scripts/show_collisions.py", pol, "--cmd", str(cmd), "--seconds", str(seconds),
                 "--headless", "--go-at", "1.8", "--arm-at", "1.0", "--json", str(out / "coll_armed.json")])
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
            nl = json.load(open(f))["nominal"]
            v_low[str(c_)] = round(nl["v_end"], 3)
            if nl.get("fell"):
                v_low.setdefault("_fell", []).append(c_)
    ca = out / "coll_armed.json"
    r = score(m, c, armed, v_low, json.load(open(ca)) if ca.exists() else None, W)
    xf = XF.get("cfg")
    if xf:      # same columns on every row so checkpoints.csv keeps one header
        r.update({k: None for k in X_KEYS})
    if xf and k_now is not None and k_now % int(xf.get("every", 500)) == 0:
        x = xfarm_judge(pol, out, xf)
        r.update(x)
        if "x_gate" in x and xf.get("weight", 1.0) > 0:     # gate first, then MRS, then the dash
            p = xf.get("weight", 1.0) * (0.5 * (x["x_gate_n"] or 0) + 2.0 * max(0.0, 4.0 - x["x_mrs"])
                                         + (0.0 if x["x_dash_crossed"] else 5.0))
            r["pen"]["xfarm"] = round(p, 3)
            r["S"] = round(r["S"] + p, 3)
    return r


X_KEYS = ("x_score", "x_falls", "x_gate", "x_gate_n", "x_mrs", "x_dash_crossed", "x_dash_t", "x_dash_progress",
          "x_dash_cmd", "x_yaw_drift", "x_reasons", "x_error")


def xfarm_judge(pol: str, out: Path, xf: dict) -> dict:
    """Run xfarm's own suite on a few scenarios (xfarm eval --scenarios ...) and keep what decides
    the leaderboard: gate, max reliable speed, dash. Read only on xfarm; needs xfarm installed."""
    o = out / "xfarm"
    b = xf.get("bin", "xfarm")      # a path, a command line ("python -m xfarm") or a list
    cmd = [*(b if isinstance(b, list) else shlex.split(b)), "eval", pol, "--scenarios", xf.get("scenarios", "dash_standing,top_speed_fine,cmd_sweep_flat"),
           "--episodes", str(xf.get("episodes", 1)), "--suite", xf.get("suite", "v1.2.2"), "--local", "--out", str(o)]
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=int(xf.get("timeout_s", 3600)),
                       cwd=xf.get("cwd") or None)
    f = o / "results.json"
    if not f.exists():
        return {"x_error": (r.stdout + r.stderr)[-300:]}
    j = json.load(open(f)); sel = j.get("selection") or {}; sc = j.get("scenarios", {})
    d = (sc.get("dash_standing") or {}).get("dash") or {}
    gate = sel.get("gate") or {}
    return {"x_score": (j.get("aggregate") or {}).get("score"), "x_falls": (j.get("aggregate") or {}).get("falls"),
            "x_gate": bool(gate.get("pass")), "x_gate_n": gate.get("n_reasons"), "x_mrs": sel.get("max_reliable_speed_mps") or 0.0,
            "x_dash_crossed": bool(d.get("crossed")), "x_dash_t": d.get("time_to_distance_s"),
            "x_dash_progress": d.get("progress_m"), "x_dash_cmd": d.get("commanded_vx_mps"),
            "x_yaw_drift": d.get("yaw_drift_deg"), "x_reasons": (gate.get("reasons") or [])[:6]}


def score(m: dict, c: dict, armed: bool, v_low: dict | None = None, ca: dict | None = None, w: dict | None = None) -> dict:
    w = w or {}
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
    if ca is not None and w.get("armed_contact", 0.0) > 0:
        pk = max([p["peak"] for p in ca["pairs"].values()] or [0.0])
        pen["armed_contact"] = w["armed_contact"] * (10.0 * ca["contact_s"] + pk / 50.0)
    if w.get("jerk", 0.0) > 0:       # launch jerk above a standing start's level (rms of the trace jerk)
        jr = max(n.get("jerk_rms", 0.0), (a or {}).get("jerk_rms", 0.0))
        pen["jerk"] = w["jerk"] * max(0.0, jr - w.get("jerk_ref", 35.0))
    drift = abs(n["heading_drift_deg"])
    pen["drift"] = 0.05 * max(0.0, drift - 5.0)
    tf, tr = c.get("track_front"), c.get("track_rear")
    if tf and tr:
        pen["track_std"] = 5.0 * max(0.0, max(tf[1], tr[1]) - 0.03)
        pen["track_low"] = 10.0 * max(0.0, 0.22 - min(tf[0], tr[0]))
    v_low = v_low or {}
    if v_low:
        fell_low = v_low.pop("_fell", [])
        pen["low_track"] = 4.0 * sum(abs(v_ - float(k)) / abs(float(k)) for k, v_ in v_low.items()) / len(v_low)
        if w.get("mrs", 0.0) > 0:      # xfarm MRS: every step within 10 %, the chain breaks at the first miss
            pen["mrs"] = w["mrs"] * sum(abs(v_ - float(k)) / abs(float(k)) > 0.10 for k, v_ in v_low.items())
        if fell_low:
            pen["low_fell"] = 10.0 * len(fell_low)
    if w.get("lane", 0.0) > 0 and n.get("forward_m"):   # lateral projected to 100 m; xfarm lane is +-2.5 m
        y100 = abs(n["lateral_m"]) * 100.0 / max(n["forward_m"], 1.0)
        pen["lane"] = w["lane"] * max(0.0, y100 - 1.5)
    if w.get("torque", 0.0) > 0 and "leg_sat80_max_run_s" in c:   # xfarm gate: > 0.80 for > 0.1 s
        pen["torque"] = w["torque"] * (20.0 * max(0.0, c["leg_sat80_max_run_s"] - 0.08) + 10.0 * c["leg_sat80_share"])
    S = T + sum(pen.values())
    return {"S": round(S, 3), "T": round(T, 3), "T_nom": round(T_nom, 3), "v": round(v, 3),
            "D": round(n["deficit_m"], 3), "t2.8": n["t_to"]["2.8"], "x1s": round(n["x_1s"] or 0.0, 3),
            "t2.8_armed": a["t_to"]["2.8"] if a else None, "v_at_go": round(a["v_at_go"], 3) if a else None,
            "contact_s": round(c["contact_s"], 4), "peak_N": round(peak, 1),
            "track_f": tf, "track_r": tr, "wheel_gap": c.get("wheel_gap_min"), "ipsi": c.get("ipsi_min"),
            "drift": round(n["heading_drift_deg"], 1), "fell": n["fell"], "fell10": m["10kg_z14"]["fell"],
            "z_rest": round(n["z_rest"], 3), "z_min_armed": round(a["z_min"], 3) if a else None,
            "jerk_nom": round(n.get("jerk_rms", 0.0), 1), "jerk_armed": round(a.get("jerk_rms", 0.0), 1) if a else None,
            "armed_contact_s": round(ca["contact_s"], 4) if ca else None,
            "leg_sat80_run_s": round(c.get("leg_sat80_max_run_s", -1), 3), "leg_sat80_share": round(c.get("leg_sat80_share", -1), 4),
            "y100": round(abs(n["lateral_m"]) * 100.0 / max(n.get("forward_m") or 1.0, 1.0), 2), "v_low": v_low, "pen": {k: round(v_, 3) for k, v_ in pen.items()}}


def collapse(log: Path, k_min: int = 150, n: int = 100, len_min: float = 0.0) -> str | None:
    """Round 5's failure signature in the rsl_rl log: the return goes negative and stays there, so
    ending the episode early pays more than surviving (episode length then falls). None while healthy."""
    import re
    try:
        with open(log, "rb") as f:
            f.seek(max(0, os.path.getsize(log) - 2_000_000))  # ~8 kB per iteration block
            txt = f.read().decode(errors="ignore")
    except OSError:
        return None
    its = re.findall(r"Learning iteration\s+(\d+)/", txt)
    rew = [float(x) for x in re.findall(r"mean reward:\s+(-?[\d.]+)", txt)]
    ln = [float(x) for x in re.findall(r"mean episode length:\s+(-?[\d.]+)", txt)]
    if not its or int(its[-1]) < k_min or len(rew) < n:
        return None
    if max(rew[-n:]) < 0.0:
        return f"mean reward negative for {n} iterations"
    if len_min and len(ln) >= n and sum(ln[-n:]) / n < len_min:
        return f"mean episode length {sum(ln[-n:]) / n:.0f} < {len_min:.0f}"
    return None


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

    def csv_row(self, tag: str, k: int, r: dict) -> None:
        """One flat row per judged checkpoint in <out>/checkpoints.csv (open it in a spreadsheet)."""
        flat = {"track": self.t["name"], "tag": tag, "k": k, "time_h": round((time.time() - START) / 3600, 2)}
        for key, val in r.items():
            if key == "v_low":
                flat.update({f"v_cmd{c}": x for c, x in val.items()})
            elif key == "pen":
                flat.update({f"pen_{c}": x for c, x in val.items()})
            elif key in ("track_f", "track_r"):
                flat[key + "_mean"], flat[key + "_std"], flat[key + "_min"] = val
            else:
                flat[key] = val
        f = self.progress.parent / "checkpoints.csv"
        with log_lock:
            new = not f.exists()
            if not new:
                head = f.read_text().splitlines()[0].split(",")
                if head != list(flat):                      # a new column appeared: keep the old rows, restart the header
                    f.rename(f.with_name(f"checkpoints_{int(time.time())}.csv")); new = True
            with open(f, "a", newline="") as fh:
                w = csv.writer(fh)
                if new:
                    w.writerow(flat)
                w.writerow(list(flat.values()))

    def save_ckpt(self, tag: str, k: int, ck: Path, log: Path | None = None) -> None:
        """Keep every 100th checkpoint in $XFARM_OUT/checkpoints the moment it appears (weights only, ~3 MB; no optimizer).
        The run folder is deleted when the run ends and the judge can fail, so this is the copy that comes back."""
        out = Path(os.environ.get("XFARM_OUT") or self.out) / "checkpoints"
        dst = out / f"{tag}_model_{k}.pt"
        if dst.exists():
            return
        try:
            out.mkdir(parents=True, exist_ok=True)
            try:
                import torch
                c = torch.load(ck, map_location="cpu", weights_only=False)
                c.pop("optimizer_state_dict", None)
                torch.save(c, dst)
            except ImportError:                    # shortcut: no torch here, so keep the full file, upgrade if disk matters
                shutil.copy2(ck, dst)
            if log is not None and log.exists():   # the last 150 lines of the training log at this checkpoint (reward terms, speed)
                dst.with_suffix(".log").write_text("".join(log.read_text(errors="replace").splitlines(True)[-150:]))
        except Exception as e:
            self.note({"tag": tag, "k": k, "event": "ckpt_error", "error": str(e)[:200]})

    def train(self, v: dict) -> None:
        tag = v["tag"]
        warm = self.best_ckpt or (self.cfg["warm_dir"] + "/" + self.t["warm"] if self.t.get("warm") else None)
        warm_args = ["--warm_start", str(warm)] if warm else []
        env = dict(os.environ, PY=PY, DEVICE=self.cfg.get("device", "cuda:{gpu}").format(gpu=self.t["gpu"]),
                   NUM_ENVS=str(self.cfg["envs"]), MAX_ITER=str(self.cfg["max_iters"]), RUN_NAME=tag,
                   FOREGROUND="1", TASK="xTerra-Mjlab-Velocity-Launch-Dhav1w", EXPERIMENT=f"mjlab/{tag}",
                   **{k: str(x) for k, x in {**self.cfg["common"], **self.t["env"], **v["env"]}.items()})
        d = self.out / tag
        d.mkdir(parents=True, exist_ok=True)
        log = open(d / "stdout.log", "w")
        p = subprocess.Popen(["bash", "scripts/train_hs_dhav1w.sh", *warm_args], cwd=ROOT, env=env,
                             stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        self.note({"tag": tag, "event": "start", "warm": str(warm), "env": v["env"]})
        done, k_best, S_best, bad, reason = set(), 0, float("inf"), 0, "finished"
        run_dir = None
        while True:
            alive = p.poll() is None
            why = collapse(d / "stdout.log", len_min=float(self.cfg.get("stop_len", 0))) if alive else None
            if why:
                reason = why
                os.killpg(p.pid, signal.SIGTERM)
                break
            if run_dir is None:
                c = [r for r in sorted((ROOT / "logs").rglob(f"*_{tag}")) if r.is_dir()]
                run_dir = c[-1] if c else None
            new = []
            if run_dir is not None:
                new = sorted(((int(m.stem.split("_")[1]), m) for m in run_dir.glob("model_*.pt")
                              if int(m.stem.split("_")[1]) % 100 == 0 and int(m.stem.split("_")[1]) > 0
                              and int(m.stem.split("_")[1]) not in done), key=lambda x: x[0])
            if new:
                time.sleep(3)                      # let the writer finish
                for k, ck in new:                  # every 100th checkpoint is kept, judged or not
                    self.save_ckpt(tag, k, ck, d / "stdout.log")
            for k, ck in new[-1:]:                 # behind schedule: judge the newest, skip the rest
                done.update(x for x, _ in new)
                try:
                    r = evaluate(ck, d / f"eval/model_{k}", self.cfg["cmd"], bool(self.t.get("armed")),
                                 low=tuple(self.cfg.get("low_cmds", ())), k_now=k)
                except Exception as e:             # a failed eval is not a failed policy
                    self.note({"tag": tag, "k": k, "event": "eval_error", "error": str(e)[:200]})
                    continue
                if "S" not in r:
                    self.note({"tag": tag, "k": k, "event": "eval_error", **r})
                    continue
                self.note({"tag": tag, "k": k, **r})
                self.csv_row(tag, k, r)
                if self.cfg.get("keep_all", True):         # every judged checkpoint, not only the best
                    (d / "ckpts").mkdir(exist_ok=True)
                    shutil.copy2(ck, d / "ckpts" / ck.name)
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
W: dict = {}
XF: dict = {}
if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("config", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--eval-only", type=Path, default=None)
    ap.add_argument("--armed", action="store_true")
    a = ap.parse_args()
    cfg = json.load(open(a.config))
    W.update(cfg.get("weights", {}))
    if cfg.get("xfarm"):
        XF["cfg"] = cfg["xfarm"]
    a.out.mkdir(parents=True, exist_ok=True)
    if a.eval_only:
        print(json.dumps(evaluate(a.eval_only, a.out / "eval_only", cfg["cmd"], a.armed, low=tuple(cfg.get("low_cmds", ()))), indent=1))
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
    xf = cfg.get("xfarm") or {}
    if xf.get("final_full"):
        for t in cfg["tracks"]:
            pol = a.out / t["name"] / "final/export/final.pt"
            if pol.exists():
                b = xf.get("bin", "xfarm")
                r = subprocess.run([*(b if isinstance(b, list) else shlex.split(b)), "eval", str(pol), "--suite", xf.get("suite", "v1.2.2"), "--local",
                                    "--out", str(pol.parent.parent / "xfarm_full")], capture_output=True, text=True,
                                   cwd=xf.get("cwd") or None)
                print(t["name"], "xfarm full suite:", (r.stdout + r.stderr).strip().splitlines()[-1:], flush=True)
    print("supervisor done", flush=True)
