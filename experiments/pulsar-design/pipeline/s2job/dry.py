"""Dry run of S2 job 1 (contract F): graph v2 on CPU in seconds, with fake leaves and the real job logic.

Faked: the trainer (writes DONE.json, metrics.jsonl, a contract-(a) val_pred.npz and a checkpoint, sleeping in
proportion to updates x arm cost), the data loader, and the leaf checks that need real data, the simulator or code not
written yet (B0, SP, FRZ, STG, P0, C1S, C1A, G0, DP, DRAW, D1, N1, XC, XV, WNULL, L8E, C2, N4, L7, L8).
Real: the scheduler, every gate, S1R, S1A (LR rule, bf16 branch), K1-K5 pass rules, PK0/PK packing, AUD, E1/EX/L6
output checks, SC scoring, GATE4, P6 and its spawned tasks, telemetry (stub rows) and the report.

plant = {task key: "fail" | "raise" | "transient" | "hang"} turns one task into a failure (or a hang, for the stop
test): "fail" returns ok False in the task's own scope, "raise" raises, "transient" raises once then works (PROCESS
retry), "hang" sleeps until the stop flag.
"""
import hashlib
import json
import math
import threading
import time
from pathlib import Path

import numpy as np

from s2job import tasks as TK

DRY_HEADS_PER_GROUP = 2


def heads_of(rules):
    """The dry heads: the first two of each guess group."""
    return [h for hs in rules["guess_groups"].values() for h in hs[:DRY_HEADS_PER_GROUP]]


def kind_of(h):
    import targets as TG
    return TG.KIND.get(h, "gauss")


def quality(arm, seed, variant):
    """How good the fake run is: a stable number per arm (0.3-0.8), a little seed jitter; oracle near 1, shuffle 0."""
    if variant == "oracle":
        return 0.995
    if variant == "shuffle":
        return 0.0
    h = int(hashlib.sha256(arm.encode()).hexdigest()[:6], 16) / 0xFFFFFF
    return 0.3 + 0.5 * h + 0.02 * math.sin(seed + 1)


def make_trainer(rules, sleep_per_update=2e-4, n_epi=40, T=30):
    """A function with the contract C signature that writes a valid run dir."""
    heads = heads_of(rules)
    kinds = [kind_of(h) for h in heads]
    cost = rules["arm_cost"]

    def train_run(config, data_view, out_dir, device, stream=None):
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        arm, seed, variant = config["arch"], int(config["seed"]), config["variant"]
        upd = int(config["updates"] * (config.get("frac", 1.0) if variant == "curve" else 1.0))
        busy = getattr(train_run, "busy", 0)
        train_run.busy = busy + 1
        try:
            time.sleep(upd * float(cost.get(arm, 1.0)) * sleep_per_update)
        finally:
            train_run.busy -= 1
        q = quality(arm, seed, variant)
        rng = np.random.default_rng(seed * 1000 + int(hashlib.sha256(arm.encode()).hexdigest()[:4], 16))
        N = n_epi * T
        epi = np.repeat(np.arange(n_epi), T).astype(np.int64)
        tick = np.tile(np.arange(T), n_epi).astype(np.int64)
        t = tick * 0.4                                         # 30 ticks span 12 s: every time bin gets rows
        Y = np.zeros((N, len(heads)), np.float32)
        mu, sg, p = [], [], []
        s = math.sqrt(max(1 - q * q, 1e-4))
        for j, k in enumerate(kinds):
            if k == "gauss":
                y = rng.normal(size=N)
                Y[:, j] = y
                # calibrated: mu = E[y | y + c n] = q^2 (y + c n) with c = s / q, so y - mu has sd s = sqrt(1 - q^2)
                mu.append(q * q * (y + s / q * rng.normal(size=N)) if q > 0 else 0.01 * rng.normal(size=N))
                sg.append(np.full(N, s))
            else:
                y = (rng.random(N) < 0.3).astype(np.float64)
                Y[:, j] = y
                p.append(np.clip(0.3 + q * (y - 0.3) * 0.9 + 0.05 * (q > 0) * rng.normal(size=N), 0.01, 0.99))
        slip = (t > 4.0).astype(np.float32)
        ev = np.stack([t, slip, np.zeros(N), np.full(N, np.nan)], 1).astype(np.float32)
        np.savez_compressed(out / "val_pred.npz", epi=epi, tick=tick, t=t.astype(np.float64),
                            guesses=np.array(heads), kinds=np.array(kinds), Y=Y,
                            mu=np.stack(mu, 1).astype(np.float32) if mu else np.zeros((N, 0), np.float32),
                            sigma=np.stack(sg, 1).astype(np.float32) if sg else np.zeros((N, 0), np.float32),
                            p=np.stack(p, 1).astype(np.float32) if p else np.zeros((N, 0), np.float32),
                            events=ev, event_names=np.array(["t_since_start", "slip_seen", "sat_seen", "t_to_fall"]))
        with open(out / "metrics.jsonl", "w") as f:
            for i in range(10):
                u = int(upd * (i + 1) / 10)
                f.write(json.dumps({"update": u, "loss": 2.0 - q * i / 9, "loss_parts": {"gauss": 1.5 - q * i / 9,
                                    "bern": 0.5}, "gain": {h: q * i / 9 for h in heads[:4]}, "lr": config["lr"],
                                    "grad_norm": 1.0 / (i + 1), "ups": 100.0 / cost.get(arm, 1.0)}) + "\n")
        ck = out / "checkpoint.pt"
        ck.write_bytes(json.dumps(config, sort_keys=True).encode())
        lr = float(config["lr"])
        done = {"status": "done", "updates": upd, "supervised_ticks": upd * 8 * 600, "batch_episodes": 8,
                "h5": False, "loss_first": 2.0, "loss_last": 2.0 - q, "finite": True,
                "val_fit_loss": 1.0 + 0.1 * (math.log10(lr) + 3) ** 2 - 0.1 * q,
                "ups": 100.0 / cost.get(arm, 1.0) / max(1, busy * 0.3 + 1), "parity_max": 1e-6,
                "overfit_gap": 0.01, "checkpoint": "checkpoint.pt", "checkpoint_sha256": TK.sha256_file(ck),
                "probe": {"rmse_4s": 0.25 - 0.2 * q, "rmse_8s": 0.3 - 0.2 * q, "nopulse_mu": 0.0,
                          "nopulse_sigma": 1.0}}
        json.dump(done, open(out / "DONE.json", "w"), indent=1)
        return out

    train_run.busy = 0
    return train_run


def loader(data, device):
    return None, {"ok": True, "rows": 0, "episodes": 0, "hashes": "dry", "views": {}}


def _ok(sleep=0.01, **kw):
    def fn(call, t):
        time.sleep(sleep)
        return {"ok": True, "dry": True, **kw}
    return fn


def c2(call, t):
    pr = {}
    for h in heads_of(call.ctx.rules):
        pr[h] = {"mu": 0.0, "sd": 1.0} if kind_of(h) == "gauss" else {"p": 0.3}
    return {"ok": True, "dry": True, "prior": pr}


def p0(call, t):
    return {"ok": bool(call.ctx.trap) or not call.ctx.rules.get("dry_need_trap", False), "dry": True,
            "trap": call.ctx.trap}


def impl(plant=None):
    """{ID: fn} for build(): fake leaves, then the plants wrapped around whatever fn a key would run."""
    m = {i: _ok() for i in ("B0", "SP", "FRZ", "STG", "C1S", "C1A", "G0", "DP", "DRAW", "D1", "N1", "XC", "XV",
                            "L8E", "N4", "L7", "L8")}
    m["P0"] = p0
    m["C2"] = c2
    m["WNULL"] = _ok(z=2.0)
    m["L78B"] = _ok()
    return Planted(m, plant or {})


class Planted(dict):
    """The impl map, plus the plants: build() asks .get(ID), and the scheduler then calls fn(call, task); a planted
    key's fn is wrapped so only that key (not every instance of its ID) fails."""

    def __init__(self, m, plant):
        super().__init__(m)
        self.plant = dict(plant)
        self.seen = {}
        self.lock = threading.Lock()

    def get(self, tid, default=None):
        base = super().get(tid, default)
        return self._wrap(tid, base)

    def _wrap(self, tid, base):
        def fn(call, t):
            mode = self.plant.get(t.key)
            if mode == "fail":
                return {"ok": False, "planted": True}
            if mode == "raise":
                raise RuntimeError(f"planted failure in {t.key}")
            if mode == "transient":
                with self.lock:
                    first = not self.seen.get(t.key)
                    self.seen[t.key] = True
                if first:
                    raise RuntimeError(f"planted transient failure in {t.key}")
            if mode == "hang":
                while not call.stop.is_set():
                    time.sleep(0.02)
                raise RuntimeError(f"{t.key} stopped")
            if base is None:
                raise TK.NotWired(f"{tid}: no callable")
            return base(call, t)
        fn.__name__ = f"dry_{tid}"
        return fn


DRY_RULES = {"updates": 200, "smoke_updates": 20, "ups_guess": 100.0, "rounds": 3, "device": "cpu",
             "allow_no_gpu": True, "cells_min_episodes": 20, "status_every_s": 2.0, "telemetry_s": 0.2,
             "stop_grace_s": 3, "walltime_s": 3600, "ex_margin_s": 0, "cpu_reserve_per_gpu": 0,
             "ex": {"rounds": 1, "curve": [0.5]}, "l7": {"seeds": [0], "cells": ["grip0.15_d40_drop5", "grip0.6_d0_none"]},
             "l6": {"switches": ["phys_plus", "stores"]}, "run_curves_for": ["E1"]}
