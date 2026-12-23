"""S2 job 1, graph v2 (stages/02-s2-job-graph.md section 2): every task ID as a task, with its needs, resource,
failure scope, callable and pass rule; the rules.json loader; the real adapters each callable runs.

A task is one key of a graph ID: "C1A[tcn]", "G0[1]", "E1[lru/s2]", "SC[E1:lru/s2]". Needs are keys.
  needs  solid arrow: the need must be SATISFIED (see scheduler.satisfied: PASS, or a failure whose scope does not
         reach this task, e.g. an ARM failure of another arm, a HEAD mask, a FALLBACK, a NONE report)
  after  dotted arrow: the need must be finished, in any state
Scopes (graph v2 task table): ALL stops all real-data work (R still runs); DEVICE takes one GPU out (its runs move
to the other card); PROCESS = one retry from checkpoint; ARM masks one arm; HEAD masks heads in scoring and selection;
FALLBACK degrades and goes on; NONE is report only. A callable may narrow or widen its scope in its result
("scope": "HEAD", "heads": [...]), as the table says for DRAW, D1, AUD, K1, K4, K5.

Callables: fn(call, task) -> dict. call.ctx is the shared job context, call.gpu the card given to a GPU task,
call.dir the task's own folder, call.stop an Event set on SIGTERM. A result {"ok": False, ...} or an exception is a
FAIL. NotWired: the adapter has no real implementation yet (integration wires it); it fails in the task's scope.

Training goes through the trainer of contract C, behind one adapter (train()): trainer.train_run(config, data_view,
out_dir, device, stream=None) -> run dir with DONE.json, metrics.jsonl, val_pred.npz. The DONE.json fields this job
reads are listed in DONE_FIELDS.
"""
import hashlib
import json
import math
import os
import platform
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PIPE = HERE.parents[2]                                # the repo root: code hash, test commands

RESOURCES = ("pre", "cpu", "sim", "gpu", "none")      # pre = check of a before-submission output, none = a gate
SCOPES = ("ALL", "DEVICE", "PROCESS", "ARM", "HEAD", "FALLBACK", "NONE")
ROLES = ("reference", "baseline", "offline_ref", "candidate")
RULES_PATH = HERE / "rules.json"
SUITE_MODULE = {
    "test_compare": "tests.s2.test_compare",
    "test_dataset_p1": "tests.data.test_dataset_p1",
    "test_features": "tests.s2.test_features",
    "test_guesser_p1": "tests.s2.test_guesser_p1",
    "test_nets": "tests.s2.test_nets",
    "test_s2data": "tests.data.test_s2data",
    "test_s2job": "tests.training.test_s2job",
    "test_train_p1": "tests.training.test_train_p1",
    "test_trainer": "tests.training.test_trainer",
}
LN2PI = 0.5 * math.log(2 * math.pi)
P_CLIP = 1e-6
DONE_FIELDS = {     # DONE.json keys the job reads (contract C run dir); missing ones fail only the rule that reads them
    "status": "'done' when training ended normally",
    "updates": "updates done (N6)", "supervised_ticks": "label ticks seen in training (N6)",
    "batch_episodes": "logical batch in whole episodes (8)", "h5": "next-frame head on (must be false)",
    "loss_first": "train loss at the first log step", "loss_last": "train loss at the end", "finite": "no NaN/inf",
    "val_fit_loss": "loss on val_fit at the end (LR rule, bf16 branch)", "ups": "updates per second",
    "parity_max": "max |stream - batch| on real val episodes (S1A; arms in parity_exempt skip it)",
    "overfit_gap": "K3: train loss minus its floor estimate", "checkpoint": "relative path of the final checkpoint",
    "checkpoint_sha256": "its SHA-256", "probe": "K4: {rmse_4s, rmse_8s, nopulse_mu, nopulse_sigma}",
}


class NotWired(RuntimeError):
    """The real implementation of this task is not connected yet (integration step)."""


# ----------------------------------------------------------------------------- tasks
@dataclass
class Task:
    id: str                         # graph v2 ID
    key: str                        # unique key
    resource: str
    scope: str
    rule: str                       # the pass rule, in words (graph v2 table)
    fn: object = None               # fn(call, task) -> dict
    needs: list = field(default_factory=list)
    after: list = field(default_factory=list)
    arm: str = None
    seed: int = None                # seed round of E1 / EX / L6 runs
    gpu: int = None                 # pinned card (G0, RES)
    group: str = None               # guess group (GATE4)
    params: dict = field(default_factory=dict)
    cost: object = 1.0              # seconds, or fn(ctx) -> seconds: the GPU queue runs the slowest first
    weight: float = None            # share of a GPU; None = 1 / packing number of the arm
    exclusive: bool = False         # needs a whole card (PK)
    cpus: object = 1                # cores, or "spare" (XC)
    priority: int = 0               # EX = -1: only idle capacity
    real_data: bool = True          # an ALL failure stops it
    finally_: bool = False          # R: runs when every other task is terminal, or on SIGTERM
    retries: int = 0                # PROCESS: one retry for a transient failure
    spawn: object = None            # fn(ctx) -> [Task] when this task ends (post-GATE4 work)

    def cost_s(self, ctx):
        return float(self.cost(ctx) if callable(self.cost) else self.cost)


def key(tid, *parts):
    return f"{tid}[{'/'.join(str(p) for p in parts)}]" if parts else tid


def safe(k):
    """Folder name of a task key."""
    return "".join(c if c.isalnum() or c in "-_.=" else "_" for c in k)


# ----------------------------------------------------------------------------- rules
def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def load_rules(path=RULES_PATH, override=None):
    """rules.json (graph section 5 defaults) -> dict, checked; "_sha256" and "_path" added. override: dict merged on top
    (tests, dry run)."""
    path = Path(path)
    r = json.load(open(path))
    for k, v in (override or {}).items():
        r[k] = {**r[k], **v} if isinstance(v, dict) and isinstance(r.get(k), dict) else v
    need = ("arms", "arm_cost", "families", "rounds", "updates", "smoke_updates", "lr", "guess_groups", "min_arm_set",
            "pack", "l6", "l7", "ex", "telemetry_s", "walltime_s")
    miss = [k for k in need if k not in r]
    if miss:
        raise ValueError(f"{path}: missing keys {miss}")
    bad = {a: role for a, role in r["arms"].items() if role not in ROLES}
    if bad:
        raise ValueError(f"{path}: unknown arm roles {bad}")
    fam = [a for arms in r["families"].values() for a in arms]
    if sorted(fam) != sorted(r["arms"]):
        raise ValueError(f"{path}: families must hold every arm exactly once")
    if int(r["rounds"]) < 1:
        raise ValueError("rounds must be >= 1")
    r["_file_sha256"] = sha256_file(path)               # what FRZ froze
    r["_sha256"] = hashlib.sha256(json.dumps(r, sort_keys=True, default=str).encode()).hexdigest()   # with overrides
    r["_path"] = str(path)
    return r


def family_of(rules, arm):
    return next(f for f, arms in rules["families"].items() if arm in arms)


def arms_with(rules, *roles):
    return [a for a, r in rules["arms"].items() if r in roles]


# ----------------------------------------------------------------------------- the job context
class Ctx:
    """Shared by every task of one job: rules, folders, the GPU pool, telemetry, results so far."""

    def __init__(self, rules, out, data=(), packed=None, split=None, gpus=(0,), pool=None, trap=False):
        self.rules, self.out = rules, Path(out)
        self.data = [str(d) for d in data]
        self.packed = Path(packed) if packed else self.out / "packed"
        self.split = Path(split) if split else None
        self.gpus = list(gpus)
        self.pool = pool                    # gpu_worker.Pool (or None: train() fails)
        self.telemetry = None
        self.trap = trap                    # SIGTERM handler installed (P0 checks it)
        self.results = {}                   # key -> result dict (scheduler fills it)
        self.state = {}                     # key -> status
        self.masks = {"all": {}, "devices": {}, "arms": {}, "heads": {}, "fallbacks": {}, "cells": {}}
        self.pack = {"per_gpu": int(rules["pack"].get("default_per_gpu", 1)), "per_arm": {}}
        self.measured_ups = {}              # arm -> updates/s from S1A
        self.t0 = time.time()
        self.sched = None

    def ups(self, arm):
        """Updates per second of an arm: measured in S1A, else the rules guess (ups_guess / arm_cost)."""
        if arm in self.measured_ups:
            return self.measured_ups[arm]
        return float(self.rules.get("ups_guess", 100.0)) / float(self.rules["arm_cost"].get(arm, 1.0))

    def pack_n(self, arm=None):
        return max(1, int(self.pack["per_arm"].get(arm, self.pack["per_gpu"])))

    def result(self, k):
        return self.results.get(k) or {}


# ----------------------------------------------------------------------------- graph v2
def build(rules, gpus=(0, 1), impl=None):
    """Every graph v2 task for these rules and cards. impl: {ID: fn} replaces real adapters (dry run, tests).
    Post-GATE4 tasks (L6, SC6, L7, GAIT, L8, L78B) are spawned by the internal node P6 once GATE4 is decided,
    because their arms come from GATE4 (rules.json: top 2 per guess group)."""
    impl = impl if impl is not None else {}              # keep its class: dry.Planted wraps .get()
    arms = list(rules["arms"])
    S = int(rules["rounds"])
    gpus = list(gpus)
    T = []

    def add(tid, k, resource, scope, rule, **kw):
        t = Task(id=tid, key=k, resource=resource, scope=scope, rule=rule, fn=impl.get(tid, REAL.get(tid)), **kw)
        T.append(t)
        return t

    def train_cost(arm, updates):
        return lambda ctx: float(updates) / ctx.ups(arm)

    # PRE (outputs made before submission; the job checks them)
    add("B0", "B0", "pre", "ALL", "tests + reviews + synthetic dry run passed (record)", real_data=False)
    add("SP", "SP", "pre", "ALL", "split.json loads, hash matches, test as hashes only")
    add("FRZ", "FRZ", "pre", "ALL", "theory cards, rules.json, score spec, contract match their frozen SHA-256",
        real_data=False)
    add("STG", "STG", "pre", "ALL", "every staged file matches the garuda SHA-256", needs=["SP"], cpus="spare")
    add("P0", "P0", "cpu", "ALL", "env versions; GPUs; cores and RAM; hashes match; no test id readable; trap set",
        needs=["B0", "FRZ", "STG"])
    add("TEL", "TEL", "cpu", "NONE", "samples every 5 s", needs=["P0"], real_data=False, cpus=0)
    add("C1S", "C1S", "cpu", "ALL", "shared unit + mutation tests, comparator fixtures, seal test, static N6",
        needs=["P0"], real_data=False)
    for a in arms:
        add("C1A", key("C1A", a), "cpu", "ARM", "prefix outputs change <= 1e-6; reset; NaN backward; params 5 %",
            needs=["P0"], arm=a, real_data=False)
    for g in gpus:
        add("G0", key("G0", g), "gpu", "DEVICE", "kernels run; scan equals loop (scan fail -> FALLBACK loop)",
            needs=["P0"], gpu=g, weight=0.25, real_data=False, cost=5.0)
    add("DP", "DP", "cpu", "ALL", "train+val packed (or verified); manifest; test sealed apart", needs=["P0"],
        cpus=4)
    add("DRAW", "DRAW", "cpu", "ALL", "L2.1 VALID; N2 >= 95 % usable per cell; N3 no cross-split copies",
        needs=["P0"], cpus=2)
    add("N1", "N1", "sim", "HEAD", "per-wheel error <= 0.02 m/s, right wheel id", needs=["P0"],
        params={"heads": [f"slip_{w}" for w in ("FL", "FR", "RL", "RR")]})
    add("XC", "XC", "sim", "HEAD", "episodes per cell as in the recipe (stress sets, N4 paired worlds)",
        needs=["P0"], cpus="spare")
    add("XV", "XV", "cpu", "HEAD", "manifest, NaN scan, labels vs world table, counts per cell", needs=["XC"])
    add("WNULL", "WNULL", "cpu", "NONE", "false winners <= 6.5 % over 1,000 null fixtures (gates GATE4 only)",
        needs=["C1S"], real_data=False, cpus=4)
    for a in arms:
        add("L8E", key("L8E", a), "cpu", "NONE", "export runs; exact determinism; latency written",
            needs=[key("C1A", a)], arm=a, real_data=False)
    add("PK0", "PK0", "gpu", "FALLBACK", "first packing number on synthetic shapes (fail: 1 run per GPU)",
        needs=[key("G0", g) for g in gpus] + [key("C1A", a) for a in arms], real_data=False, exclusive=True,
        cost=60.0)
    add("D1", "D1", "cpu", "ALL", "L2.2-L2.7; clocks 1 ms; tags at full rate; push counts", needs=["DP", "C1S"],
        cpus=2)
    for g in gpus:
        add("RES", key("RES", g), "gpu", "DEVICE", "mapped hashes match; views listed with sizes, inside budget",
            needs=["DP", key("G0", g)], gpu=g, weight=0.25, cost=30.0)
    add("GATE1", "GATE1", "none", "ALL", "ALL-scope checks pass; masks.json written",
        needs=["C1S", "D1", "DRAW"], after=["N1"], cpus=0)
    add("C2", "C2", "cpu", "NONE", "priors (driver x age x alive), kinematic, ridge stride 4, hand store; numbers "
        "written; held-out driver uses the age-only prior", needs=["GATE1"], cpus=4)
    res = [key("RES", g) for g in gpus]
    ref = arms_with(rules, "reference")[0]
    sm = int(rules["smoke_updates"])
    add("S1R", "S1R", "gpu", "ALL", "H1_noH5 finite; loss falls; same seed twice within 1e-3",
        needs=["GATE1"] + res, arm=None, params={"arm": ref}, cost=train_cost(ref, 2 * sm), retries=1)
    for a in arms:
        add("S1A", key("S1A", a), "gpu", "ARM", "L3.1-L3.5; LR rule on val_fit; bf16 only if the branch matches fp32;"
            " parity 1e-4 (not offline_ref)", needs=["GATE1", key("C1A", a)] + res, after=["PK0"], arm=a,
            cost=train_cost(a, (len(rules["lr"]["grid"]) + 1) * sm), retries=1)
    s1a = [key("S1A", a) for a in arms]
    for kk in ("K1", "K2"):
        add(kk, kk, "gpu", "HEAD" if kk == "K1" else "ALL",
            "R2 > 0.95 per head (oracle input)" if kk == "K1" else "gain over prior within 2 SE of 0 (shuffled labels)",
            needs=["S1R"], params={"arm": ref}, cost=train_cost(ref, sm), retries=1)
    for a in arms:
        add("K3", key("K3", a), "gpu", "ARM", "train loss near its floor (overfit 50 episodes)",
            needs=["S1R"] + ([key("S1A", a)] if a != ref else []), arm=a, cost=train_cost(a, sm), retries=1)
    add("PK", "PK", "gpu", "FALLBACK", "mix per arm; packed = alone within 1e-3 (fail: 1 process, 1 run per GPU)",
        needs=s1a, exclusive=True, cost=lambda ctx: 3 * sm / min(ctx.ups(a) for a in arms))
    add("AUD", "AUD", "cpu", "ARM", "supervised ticks and updates within 1 %; batch 8 episodes; H5 off "
        "(ALL if systemic)", needs=s1a, cpus=1)
    for a in arms:
        add("GATE2", key("GATE2", a), "none", "ARM", "arm passed S1A and AUD; minimum arm set still reachable",
            needs=[key("S1A", a), "AUD"], arm=a, cpus=0)
        add("K4", key("K4", a), "gpu", "NONE", "memory probe RMSE at 4 s and 8 s reported; no-pulse mu ~ 0, sigma ~ 1"
            " (crash or NaN: ARM)", needs=[key("S1A", a)], arm=a, cost=train_cost(a, sm), retries=1)
    off = arms_with(rules, "offline_ref")
    add("K5", "K5", "gpu", "HEAD", "ceiling per head written; causal cue (ALL if no read head is learnable)",
        needs=[key("S1A", off[0])] if off else ["GATE1"], arm=off[0] if off else None,
        params={"arm": off[0] if off else None},
        cost=train_cost(off[0] if off else ref, rules["updates"]), retries=1)
    g3_needs = ["K1", "K2"] + (["K5"] if rules.get("k5_gates_e1") else [])
    add("GATE3", "GATE3", "none", "ALL", "K2 pass; K1 head masks; K3 arm masks"
        + ("; K5 ceiling masks" if rules.get("k5_gates_e1") else " (K5 scores only, M09)"),
        needs=g3_needs, after=[key("K3", a) for a in arms], cpus=0)
    # E1: rounds 0..S-1 (the comparison), EX: extra complete rounds and data-curve points (idle capacity only)
    upd = int(rules["updates"])
    for a in arms:
        fam = [key("S1A", b) for b in rules["families"][family_of(rules, a)]]
        base = dict(needs=[key("GATE2", a), "GATE3", key("K3", a)], after=["PK"] + fam, arm=a, retries=1)
        for s in range(S):
            add("E1", key("E1", a, f"s{s}"), "gpu", "ARM", "fixed updates; checkpoint verified; output contract M25;"
                " N6 receipt", seed=s, cost=train_cost(a, upd), params={"variant": "e1"}, **base)
        for s in range(S, S + int(rules["ex"].get("rounds", 0))):
            add("EX", key("EX", a, f"s{s}"), "gpu", "NONE", "extra seed round (complete rounds only compare)",
                seed=s, cost=train_cost(a, upd), priority=-1, params={"variant": "ex", "round": s}, **base)
        for frac in rules["ex"].get("curve", []):
            add("EX", key("EX", a, f"c{frac}", "s0"), "gpu", "NONE", "data-curve point (report only)", seed=0,
                cost=train_cost(a, upd * float(frac)), priority=-1, params={"variant": "curve", "frac": float(frac)},
                **base)
    runs = [t for t in T if t.id in ("E1", "EX")]
    for t in runs:
        add("SC", key("SC", t.key.replace("[", ":").rstrip("]")), "cpu", "NONE", "per-cell tables; cells under 100 "
            "episodes marked insufficient", needs=[t.key], after=["C2", key("K4", t.arm)], arm=t.arm, seed=t.seed,
            params={"run": t.key, "variant": t.params["variant"]})
    e1 = [t.key for t in runs if t.id == "E1"]
    add("N4", "N4", "cpu", "HEAD", "motor gain survives the fixed cap (paired-cap worlds)", needs=["XV"], after=e1,
        params={"heads": ["motor"]})
    sc_e1 = [t.key for t in T if t.id == "SC" and t.params["variant"] == "e1"]
    for g in rules["guess_groups"]:
        add("GATE4", key("GATE4", g), "none", "NONE", "winner, tie set or INCOMPLETE; complete rounds; win rule; "
            "masks; theory-card check", needs=["WNULL", "N4"], after=sc_e1 + ["K5"], group=g, cpus=0)
    g4 = [key("GATE4", g) for g in rules["guess_groups"]]
    add("P6", "P6", "none", "NONE", "internal: plans L6, SC6, L7, GAIT, L8, L78B from GATE4 (rules.json rule)",
        after=g4, spawn=spawn_post_gate4, cpus=0)
    add("R", "R", "cpu", "NONE", "report written, also partial on the walltime signal", finally_=True,
        real_data=False)
    keys = [t.key for t in T]
    dup = {k for k in keys if keys.count(k) > 1}
    if dup:
        raise ValueError(f"duplicate task keys {sorted(dup)}")
    return T


def top_arms(ctx):
    """Arms for L6 and the robustness work: the union of each guess group's top arms from GATE4."""
    out = []
    for k, r in ctx.results.items():
        if k.startswith("GATE4[") and ctx.state.get(k) == "PASS":
            for a in r.get("top_arms", []):
                if a not in out:
                    out.append(a)
    return out


def spawn_post_gate4(ctx):
    """L6 [switch x arm x seed] -> SC6 -> L78B; L7 [ckpt x cell]; GAIT [arm]; L8 [ckpt] for the GATE4 top arms."""
    rules, impl = ctx.rules, getattr(ctx, "impl", {}) or {}
    S, T = int(rules["rounds"]), []

    def add(tid, k, resource, scope, rule, **kw):
        t = Task(id=tid, key=k, resource=resource, scope=scope, rule=rule, fn=impl.get(tid, REAL.get(tid)), **kw)
        T.append(t)
        return t

    upd = int(rules["updates"])
    seeds = range(S) if rules["l7"].get("seeds", "all") == "all" else list(rules["l7"]["seeds"])
    for a in top_arms(ctx):
        cost = (lambda arm: (lambda c: float(upd) / c.ups(arm)))(a)
        for sw in rules["l6"]["switches"]:
            for s in range(S):
                t6 = add("L6", key("L6", sw, a, f"s{s}"), "gpu", "ARM", "same seeds and budget as the baseline",
                         needs=["P6"], arm=a, seed=s, cost=cost, retries=1, priority=0,
                         params={"variant": "switch", "switch": sw})
                sc = add("SC6", key("SC6", sw, a, f"s{s}"), "cpu", "NONE", "same scoring and rule as SC",
                         needs=[t6.key], after=["C2"], arm=a, seed=s, params={"run": t6.key, "base": key("E1", a, f"s{s}"),
                                                                                "variant": "switch"})
                add("L78B", key("L78B", sw, a, f"s{s}"), "cpu", "ARM", "as L7 and L8, for a variant that beat its base",
                    needs=[sc.key, "XV"], arm=a, seed=s, params={"sc": sc.key, "base_sc": key(
                        "SC", key("E1", a, f"s{s}").replace("[", ":").rstrip("]"))})
        for s in seeds:
            ck = key("E1", a, f"s{s}")
            for cell in rules["l7"]["cells"]:
                add("L7", key("L7", a, f"s{s}", cell), "gpu", "ARM", "thresholds from rules.json, or report only",
                    needs=["P6", "XV", ck], arm=a, seed=s, weight=0.25, cost=60.0, params={"ckpt": ck, "cell": cell})
            add("L8", key("L8", a, f"s{s}"), "cpu", "ARM", "export max error 1e-4; exact determinism; N11 contract",
                needs=["P6", ck], arm=a, seed=s, params={"ckpt": ck})
        add("GAIT", key("GAIT", a), "gpu", "ARM", "held-out gait fit: gain drop within the rules share, or report "
            "only", needs=["P6", "SP"], arm=a, seed=0, cost=cost, retries=1, params={"variant": "gait"})
    return T


# ----------------------------------------------------------------------------- the trainer adapter (contract C)
def train_config(ctx, arm, seed, variant, **kw):
    """One run's config: the same sampler, batch, updates and schedule for every arm (N6)."""
    r = ctx.rules
    fam = family_of(r, arm)
    lr = lr_of_family(ctx, fam) or r["lr"]["default"]
    smoke = variant in ("smoke", "lr", "bf16", "oracle", "shuffle", "overfit50", "probe", "pk", "synthetic")
    cfg = {"arch": arm, "seed": int(seed), "variant": variant, "family": fam, "lr": float(lr),
           "updates": int(r["smoke_updates"] if smoke else r["updates"]), "batch_episodes": 8,
           "warmup": 0.05, "lr_end": 0.05, "h5": False, "precision": precision_of(ctx, arm),
           "sets": {"train": "train", "fit": "val_fit", "score": ["val_score", "val_heldout"]},
           "masks": {"heads": sorted(ctx.masks["heads"])}}
    cfg.update(kw)
    return cfg


def lr_of_family(ctx, fam):
    """The LR rule (M37): per family, best of 3 on val_fit, applied to all its arms: the grid value with the lowest
    mean val_fit loss over the family's arms that passed S1A."""
    tab = {}
    for a in ctx.rules["families"][fam]:
        if ctx.state.get(key("S1A", a)) == "PASS":
            for lr, loss in ctx.result(key("S1A", a)).get("lr_loss", {}).items():
                tab.setdefault(lr, []).append(loss)
    if not tab:
        return None
    return float(min(tab, key=lambda lr: float(np.mean(tab[lr]))))


def precision_of(ctx, arm):
    return ctx.result(key("S1A", arm)).get("precision", "fp32")


def train(call, cfg, name=None):
    """Run one training through the GPU pool on call.gpu; returns (run_dir, DONE dict). Skips a run whose DONE.json
    says done with the same config (resume)."""
    ctx = call.ctx
    run_dir = Path(call.dir) / (name or "run")
    done = run_dir / "DONE.json"
    if done.exists():
        d = json.load(open(done))
        if d.get("status") == "done" and d.get("config_sha") == _cfg_sha(cfg):
            return run_dir, d
    if ctx.pool is None:
        raise NotWired("no GPU pool (trainer.py not connected)")
    run_dir.mkdir(parents=True, exist_ok=True)
    json.dump(cfg, open(run_dir / "config.json", "w"), indent=1, sort_keys=True)
    call.note_run(run_dir)
    ctx.pool.run(call.gpu, cfg, run_dir, stop=call.stop)
    if not done.exists():
        raise RuntimeError(f"{run_dir}: no DONE.json after training")
    d = json.load(open(done))
    if d.get("status") != "done":
        raise RuntimeError(f"{run_dir}: DONE.json status {d.get('status')}")
    d["config_sha"] = _cfg_sha(cfg)
    json.dump(d, open(done, "w"), indent=1)
    for f in ("metrics.jsonl", "val_pred.npz"):
        if not (run_dir / f).exists():
            raise RuntimeError(f"{run_dir}: {f} missing (contract C)")
    return run_dir, d


def _cfg_sha(cfg):
    return hashlib.sha256(json.dumps(cfg, sort_keys=True, default=str).encode()).hexdigest()[:16]


def metrics(run_dir):
    rows = []
    p = Path(run_dir) / "metrics.jsonl"
    if p.exists():
        for line in open(p):
            line = line.strip()
            if line:
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError:
                    pass                                    # a half-written last line while the run is live
    return rows


def _finite_falls(d):
    ok = bool(d.get("finite", True)) and all(math.isfinite(float(d.get(k, 0.0))) for k in ("loss_first", "loss_last"))
    return ok, ok and float(d["loss_last"]) < float(d["loss_first"])


# ----------------------------------------------------------------------------- scoring (SC): stand-in until the
# frozen score spec (FRZ) is wired: NLL gain over the C2 prior per guess, per cell, with episode-block SE.
def _nll(d, prior):
    """Per-row NLL of the model and of the prior, per guess: dict guess -> (nll_model, nll_prior, rows mask)."""
    out, kinds = {}, d["kinds"]
    for j, g in enumerate(d["guesses"]):
        if g not in prior:
            continue
        y = d["Y"][:, j].astype(np.float64)
        m = np.isfinite(y)
        c = kinds[:j].count(kinds[j])
        if kinds[j] == "gauss":
            mu, sg = d["mu"][:, c].astype(np.float64), d["sigma"][:, c].astype(np.float64)
            pm, ps = float(prior[g]["mu"]), max(float(prior[g]["sd"]), 1e-9)
            nm = LN2PI + np.log(sg) + 0.5 * ((y - mu) / sg) ** 2
            npr = LN2PI + math.log(ps) + 0.5 * ((y - pm) / ps) ** 2
        else:
            p = np.clip(d["p"][:, c].astype(np.float64), P_CLIP, 1 - P_CLIP)
            pp = float(np.clip(prior[g]["p"], P_CLIP, 1 - P_CLIP))
            yy = np.nan_to_num(y)
            nm = -(yy * np.log(p) + (1 - yy) * np.log(1 - p))
            npr = -(yy * math.log(pp) + (1 - yy) * math.log(1 - pp))
        out[g] = (np.where(m, nm, np.nan), np.where(m, npr, np.nan), m)
    return out


def block_se(vals, epi, B=200, seed=0):
    """Mean of vals and its episode-block bootstrap SE (None with fewer than 2 episodes)."""
    ok = np.isfinite(vals)
    vals, epi = vals[ok], epi[ok]
    if not len(vals):
        return float("nan"), None, 0
    ue, inv = np.unique(epi, return_inverse=True)
    s = np.bincount(inv, vals)
    n = np.bincount(inv).astype(np.float64)
    est = float(s.sum() / n.sum())
    if len(ue) < 2:
        return est, None, len(ue)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(ue), (B, len(ue)))
    bs = s[idx].sum(1) / n[idx].sum(1)
    return est, float(bs.std(ddof=1)), len(ue)


def _calib(d, j, g, rows):
    kinds = d["kinds"]
    c = kinds[:j].count(kinds[j])
    y = d["Y"][rows, j].astype(np.float64)
    if kinds[j] == "gauss":
        z = (y - d["mu"][rows, c]) / d["sigma"][rows, c]
        return {"cover1": float(np.mean(np.abs(z) < 1.0)), "cover95": float(np.mean(np.abs(z) < 1.959964))}
    p = np.clip(d["p"][rows, c].astype(np.float64), P_CLIP, 1 - P_CLIP)
    x = np.log(p / (1 - p))
    w = np.zeros(2)                                   # y ~ sigmoid(a + b logit p): ideal a = 0, b = 1 (Newton)
    X = np.stack([np.ones_like(x), x], 1)
    for _ in range(25):
        q = 1 / (1 + np.exp(-np.clip(X @ w, -30, 30)))
        H = X.T @ (X * (q * (1 - q))[:, None]) + 1e-6 * np.eye(2)
        w = w - np.linalg.solve(H, X.T @ (q - y))
    return {"intercept": float(w[0]), "slope": float(w[1])}


def score_pred(d, prior, rules, B=200, seed=0):
    """One run's val predictions -> {cells, time, before_after, calib}. Cells: all, before / after the first event
    (slip or saturation seen), held-out driver when its rows carry set 'val_heldout'. Time bins by seconds since the
    start. A cell under cells_min_episodes episodes is marked insufficient."""
    en = d["event_names"]
    tss = d["events"][:, en.index("t_since_start")] if "t_since_start" in en else d["t"] - d["t"].min()
    seen = np.zeros(len(d["epi"]), bool)
    for k in ("slip_seen", "sat_seen"):
        if k in en:
            seen |= d["events"][:, en.index(k)] > 0.5
    cells = {"all": np.ones(len(seen), bool), "before": ~seen, "after": seen}
    bins = list(rules.get("time_bins_s", [0, 1, 3, 6, 12, 1e9]))
    nmin = int(rules.get("cells_min_episodes", 100))
    nll = _nll(d, prior)
    out = {"cells": {}, "time": {"edges_s": bins}, "before_after": {}, "calib": {}}
    for cell, m in cells.items():
        tab = {}
        for g, (nm, npr, ok) in nll.items():
            est, se, ne = block_se(np.where(m, npr - nm, np.nan), d["epi"], B, seed)
            tab[g] = {"gain": est, "se": se, "n_epi": ne, "insufficient": ne < nmin}
        out["cells"][cell] = tab
    for g, (nm, npr, ok) in nll.items():
        gains = []
        for lo, hi in zip(bins[:-1], bins[1:]):
            mm = ok & (tss >= lo) & (tss < hi)
            gains.append(float(np.nanmean((npr - nm)[mm])) if mm.any() else None)
        out["time"][g] = gains
        out["before_after"][g] = {k: out["cells"][k][g]["gain"] for k in ("before", "after")}
        j = d["guesses"].index(g)
        out["calib"][g] = _calib(d, j, g, ok) if ok.any() else {}
    return out


def group_gain(score, heads, cell="all"):
    """Mean gain and SE (root mean square of head SEs / sqrt n) over a guess group's heads in one cell."""
    tab = score["cells"].get(cell, {})
    hs = [h for h in heads if h in tab and math.isfinite(tab[h]["gain"])]
    if not hs:
        return None, None
    g = float(np.mean([tab[h]["gain"] for h in hs]))
    ses = [tab[h]["se"] for h in hs if tab[h]["se"] is not None]
    se = float(math.sqrt(np.mean(np.square(ses)) / len(hs))) if ses else None
    return g, se


def complete_rounds(ctx, arms, tid="E1"):
    """Seed rounds where every arm (not masked) has its run AND its SC passed: only these may enter a comparison."""
    S = int(ctx.rules["rounds"]) + int(ctx.rules["ex"].get("rounds", 0))
    live = [a for a in arms if a not in ctx.masks["arms"]]
    out = []
    for s in range(S):
        ok = bool(live)
        for a in live:
            rk = key(tid if s < int(ctx.rules["rounds"]) else "EX", a, f"s{s}")
            sk = key("SC", rk.replace("[", ":").rstrip("]"))
            if ctx.state.get(rk) != "PASS" or ctx.state.get(sk) != "PASS":
                ok = False
                break
        if ok:
            out.append(s)
    return out


def win_rule(per_arm, z=2.0):
    """Stand-in win rule on per-arm (mean over complete rounds, SE): winner if the best beats every other arm by
    z x the joint SE, else the tie set (arms within z joint SE of the best). Integration wires the frozen rule
    (experiments.compare / evaluate.compare, calibrated by WNULL)."""
    arms = sorted((a for a in per_arm if per_arm[a][0] is not None), key=lambda a: -per_arm[a][0])
    if not arms:
        return "INCOMPLETE", None, []
    best = arms[0]
    mb, sb = per_arm[best]
    tie = [best]
    for a in arms[1:]:
        m, s = per_arm[a]
        joint = math.sqrt((sb or 0.0) ** 2 + (s or 0.0) ** 2)
        if mb - m <= z * joint:
            tie.append(a)
    return ("winner", best, [best]) if len(tie) == 1 else ("tie", None, tie)


# ----------------------------------------------------------------------------- real adapters
def _rules_rel(ctx, p):
    p = Path(p)
    return p if p.is_absolute() else Path(ctx.rules["_path"]).parent / p


def pre_b0(call, t):
    rec = call.ctx.rules.get("pre", {}).get("b0_record")
    if not rec:
        raise NotWired("rules.pre.b0_record not set (B0 runs before submission)")
    r = json.load(open(_rules_rel(call.ctx, rec)))
    return {"ok": r.get("status") == "pass", "record": r}


def pre_sp(call, t):
    from deep.data import split as SP
    if call.ctx.split is None:
        raise NotWired("no split.json given (--split)")
    sp = SP.load_split(call.ctx.split)
    plain = [k for k in sp.get("test", {}) if k != "sha256"]
    return {"ok": not plain, "split_hash": sp["split_hash"], "heldout_driver": sp.get("heldout_driver"),
            "sets": {k: len(v) for k, v in sp["sets"].items()}, "test_plain_fields": plain}


def pre_frz(call, t):
    fr = call.ctx.rules.get("frozen", {})
    if not fr:
        raise NotWired("rules.frozen is empty (FRZ writes the hashes before submission)")
    bad = {p: "missing" for p in fr if not _rules_rel(call.ctx, p).exists()}
    bad.update({p: "changed" for p, h in fr.items() if p not in bad and sha256_file(_rules_rel(call.ctx, p)) != h})
    return {"ok": not bad, "files": len(fr), "bad": bad}


def read_manifest(path):
    """sha256sum format: '<hex>  <relative path>' per line."""
    out = {}
    for line in open(path):
        line = line.strip()
        if line:
            h, p = line.split(None, 1)
            out[p.lstrip("*")] = h
    return out


def pre_stg(call, t):
    man = call.ctx.rules.get("pre", {}).get("staged_manifest")
    root = call.ctx.rules.get("pre", {}).get("staged_root")
    if not man or not root:
        raise NotWired("rules.pre.staged_manifest / staged_root not set")
    want = read_manifest(_rules_rel(call.ctx, man))
    root = Path(root)
    with ThreadPoolExecutor(max(1, call.cpus)) as ex:
        got = dict(zip(want, ex.map(lambda p: sha256_file(root / p) if (root / p).exists() else "missing", want)))
    bad = {p: got[p] for p in want if got[p] != want[p]}
    return {"ok": not bad, "files": len(want), "bad": dict(list(bad.items())[:20]), "n_bad": len(bad)}


def code_hash():
    """SHA-256 over every .py file of the pipeline (sorted paths): the code snapshot of this job."""
    h = hashlib.sha256()
    paths = (p for folder in ("deep", "tests", "param", "garuda", "kaggle")
             for p in (PIPE / folder).rglob("*.py"))
    for p in sorted(paths):
        if "__pycache__" in p.parts:
            continue
        h.update(str(p.relative_to(PIPE)).encode())
        h.update(p.read_bytes())
    return h.hexdigest()


def gpu_list():
    """Cards seen by nvidia-smi -L (None when there is no nvidia-smi)."""
    try:
        out = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True, timeout=20).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    return [ln for ln in out.splitlines() if ln.startswith("GPU ")]


def p0(call, t):
    ctx = call.ctx
    env = {"python": platform.python_version(), "numpy": np.__version__}
    try:
        import torch
        env["torch"] = torch.__version__
        env["cuda"] = torch.version.cuda
    except ImportError:
        env["torch"] = None
    cards = gpu_list()
    mem = {}
    try:
        for line in open("/proc/meminfo"):
            k, v = line.split(":", 1)
            if k in ("MemTotal", "MemAvailable"):
                mem[k] = round(int(v.split()[0]) / 2 ** 20, 1)
    except OSError:
        pass
    want = int(ctx.rules.get("expect_gpus", len(ctx.gpus)))
    frz = ctx.state.get("FRZ") == "PASS"
    sp = ctx.result("SP")
    sealed_ok = not sp.get("test_plain_fields")
    problems = []
    if cards is not None and len(cards) < want:
        problems.append(f"{len(cards)} GPUs, need {want}")
    if cards is None and want > 0 and not ctx.rules.get("allow_no_gpu"):
        problems.append("no nvidia-smi")
    if not frz:
        problems.append("frozen hashes not verified")
    if not sealed_ok:
        problems.append("test ids readable in split.json")
    if (ctx.packed / "manifest.json").exists():
        man = json.load(open(ctx.packed / "manifest.json"))
        if "test" in str(man.get("sets", "")):
            problems.append("packed main shard lists test episodes")
    if not ctx.trap:
        problems.append("no SIGTERM trap")
    return {"ok": not problems, "problems": problems, "env": env, "gpus": cards, "cores": len(os.sched_getaffinity(0)),
            "ram_gb": mem, "code_sha256": code_hash(), "rules_sha256": ctx.rules["_sha256"],
            "rules_file_sha256": ctx.rules.get("_file_sha256")}


def tel(call, t):
    if call.ctx.telemetry is not None:
        call.ctx.telemetry.start()
    return {"ok": True, "every_s": call.ctx.rules["telemetry_s"]}


def c1s(call, t):
    py = sys.executable
    out = Path(call.dir)
    cmds = [[py, "-m", "tests.run_tests", str(out / "rt")]]
    cmds += [[py, "-m", SUITE_MODULE.get(s, f"tests.{s}"), str(out / s)]
             for s in call.ctx.rules.get("c1s_suites", [])]
    res = []
    for c in cmds:
        p = subprocess.run(c, capture_output=True, text=True, cwd=str(PIPE))
        suite = c[2].rsplit(".", 1)[-1]
        (out / (suite + ".log")).write_text(p.stdout + p.stderr)
        res.append({"suite": suite, "exit": p.returncode})
    return {"ok": all(r["exit"] == 0 for r in res), "suites": res}


def g0(call, t):
    import torch
    from deep.s2 import nets
    dev = call.device()
    torch.manual_seed(0)
    a = torch.rand(4, 700, 16, device=dev) * 0.2 + 0.79
    b = torch.randn(4, 700, 16, device=dev)
    x = torch.randn(256, 256, device=dev)
    _ = (x @ x).sum().item()                                # kernels run
    try:
        err = float((nets.linear_scan(a, b) - nets._loop_ref(a, b)).abs().max())
    except Exception as e:                                  # noqa: BLE001 - scan fails -> fallback loop
        return {"ok": False, "scope": "FALLBACK", "fallback": {"scan": False}, "error": repr(e)}
    if err > 1e-4:
        return {"ok": False, "scope": "FALLBACK", "fallback": {"scan": False}, "scan_err": err}
    return {"ok": True, "scan_err": err, "device": str(dev)}


def dp(call, t):
    from deep.data import pack as PK
    ctx = call.ctx
    if (ctx.packed / "manifest.json").exists():
        PK.verify(ctx.packed)
        return {"ok": True, "mode": "verified", "dir": str(ctx.packed)}
    if ctx.split is None or not ctx.data:
        raise NotWired("DP needs --data raw folders and --split")
    man = PK.pack(ctx.data, ctx.split, ctx.packed)
    return {"ok": True, "mode": "packed", "dir": str(ctx.packed), "files": len(man.get("files", {}))}


def _checks(call, src, **kw):
    from deep.data import clean as CL
    res = CL.checks(src, **kw)
    CL.write(res, call.dir)
    v = CL.verdict(res)
    heads = [m.get("head") for m in res.get("masks", []) if isinstance(m, dict) and m.get("head")]
    return {"ok": v != "FAIL", "verdict": v, "masks": {"heads": {h: t_reason(call) for h in heads}},
            "checks": sorted(k for k in res if not k.startswith("_"))}


def t_reason(call):
    return f"{call.task.key} head mask"


def draw(call, t):
    if not call.ctx.data:
        raise NotWired("DRAW needs --data raw folders")
    return _checks(call, call.ctx.data, split_json=str(call.ctx.split) if call.ctx.split else None)


def d1(call, t):
    return _checks(call, call.ctx.packed)


def res_(call, t):
    if call.ctx.pool is None:
        raise NotWired("no GPU pool")
    info = call.ctx.pool.load(call.gpu)
    return {"ok": bool(info.get("ok", True)), **info}


def gate(call, t):
    """A gate passes once its needs are satisfied (the scheduler checked that); it records the masks so far."""
    ctx = call.ctx
    return {"ok": True, "masks": {}, "masks_file": str(ctx.out / "masks.json"),
            "masked": {k: sorted(v) for k, v in ctx.masks.items() if v}}


def gate2(call, t):
    """Arm passed S1A and AUD, and the minimum arm set (M04) is still reachable with the arms not failed."""
    ctx, ms = call.ctx, call.ctx.rules["min_arm_set"]
    alive = [a for a in ctx.rules["arms"] if a not in ctx.masks["arms"]]
    role = ctx.rules["arms"]
    short = []
    for a in ms.get("required", []):
        if a not in alive:
            short.append(f"{a} failed")
    if sum(role[a] == "baseline" for a in alive) < int(ms.get("baselines", 1)):
        short.append("no baseline left")
    if sum(role[a] == "candidate" for a in alive) < int(ms.get("candidates", 2)):
        short.append("fewer than the minimum candidates left")
    if short:
        return {"ok": False, "scope": "ALL", "min_arm_set": short}
    return {"ok": True, "alive": alive}


def gate3(call, t):
    return gate(call, t)


def s1r(call, t):
    arm = t.params["arm"]
    cfg = train_config(call.ctx, arm, 0, "smoke")
    d1_, a = train(call, cfg, "run_a")
    _, b = train(call, cfg, "run_b")
    fin, falls = _finite_falls(a)
    rep = abs(float(a["loss_last"]) - float(b["loss_last"]))
    return {"ok": fin and falls and rep <= 1e-3, "finite": fin, "falls": falls, "repeat_diff": rep,
            "ups": a.get("ups")}


def s1a(call, t):
    """3 LR values on val_fit (the family rule picks later), then the 256-update bf16 branch at the best LR."""
    ctx, arm = call.ctx, t.arm
    lr_loss, ups, fin_all, falls_all, par = {}, [], True, True, None
    for lr in ctx.rules["lr"]["grid"]:
        _, d = train(call, train_config(ctx, arm, 0, "lr", lr=float(lr)), f"lr_{lr:g}")
        fin, falls = _finite_falls(d)
        fin_all &= fin
        falls_all &= falls
        lr_loss[float(lr)] = float(d.get("val_fit_loss", float("nan")))
        ups.append(float(d.get("ups") or 0.0))
        if d.get("parity_max") is not None:
            par = max(par or 0.0, float(d["parity_max"]))
    best = min(lr_loss, key=lambda k: lr_loss[k] if math.isfinite(lr_loss[k]) else float("inf"))
    _, d32 = train(call, train_config(ctx, arm, 0, "bf16", lr=best, precision="fp32"), "branch_fp32")
    _, d16 = train(call, train_config(ctx, arm, 0, "bf16", lr=best, precision="bf16"), "branch_bf16")
    tol = float(ctx.rules.get("bf16_match_rel", 0.01))
    l32, l16 = float(d32.get("val_fit_loss", float("nan"))), float(d16.get("val_fit_loss", float("nan")))
    bf16_ok = math.isfinite(l16) and abs(l16 - l32) <= tol * max(abs(l32), 1e-9)
    exempt = arm in ctx.rules.get("parity_exempt", [])
    par_ok = exempt or (par is not None and par <= float(ctx.rules.get("parity_tol", 1e-4)))
    if ups and max(ups) > 0:
        ctx.measured_ups[arm] = float(np.median([u for u in ups if u > 0]))
    ok = fin_all and falls_all and par_ok
    return {"ok": ok, "lr_loss": lr_loss, "best_lr": best, "precision": "bf16" if bf16_ok else "fp32",
            "bf16_branch": {"fp32": l32, "bf16": l16, "match": bf16_ok}, "parity_max": par, "parity_exempt": exempt,
            "ups": ctx.measured_ups.get(arm), "finite": fin_all, "falls": falls_all,
            "n6": {k: d32.get(k) for k in ("updates", "supervised_ticks", "batch_episodes", "h5")}}


def _pred(run_dir, split="val"):
    from deep.training import experiments as X
    return X.load_pred(run_dir, split)


def _prior(ctx):
    pr = ctx.result("C2").get("prior")
    if not pr:
        raise NotWired("no prior from C2 (baselines on the packed view not wired)")
    return pr


def k1(call, t):
    run, _ = train(call, train_config(call.ctx, t.params["arm"], 0, "oracle"), "oracle")
    d = _pred(run)
    r2, bad = {}, []
    for j, g in enumerate(d["guesses"]):
        if d["kinds"][j] != "gauss":
            continue
        c = d["kinds"][:j].count("gauss")
        y, mu = d["Y"][:, j], d["mu"][:, c]
        m = np.isfinite(y)
        v = float(np.var(y[m])) if m.sum() > 1 else 0.0
        r2[g] = float(1 - np.mean((y[m] - mu[m]) ** 2) / v) if v > 0 else float("nan")
        if not r2[g] > float(call.ctx.rules.get("k1_r2", 0.95)):
            bad.append(g)
    most = len(bad) > 0.5 * max(1, len(r2))
    return {"ok": not bad, "scope": "ALL" if most else "HEAD", "heads": bad, "r2": r2}


def k2(call, t):
    run, _ = train(call, train_config(call.ctx, t.params["arm"], 0, "shuffle"), "shuffle")
    d = _pred(run)
    nll = _nll(d, _prior(call.ctx))
    if not nll:
        raise RuntimeError("K2: no head shared by the prior and the predictions")
    gain = np.nanmean(np.stack([npr - nm for nm, npr, _ in nll.values()], 1), 1)
    est, se, ne = block_se(gain, d["epi"])
    ok = se is not None and abs(est) <= 2 * se
    return {"ok": ok, "gain": est, "se": se, "n_epi": ne}


def k3(call, t):
    _, d = train(call, train_config(call.ctx, t.arm, 0, "overfit50", episodes=50), "overfit")
    gap = d.get("overfit_gap")
    if gap is None:
        raise RuntimeError("K3: DONE.json has no overfit_gap")
    return {"ok": float(gap) <= float(call.ctx.rules.get("k3_gap", 0.05)), "overfit_gap": float(gap)}


def k4(call, t):
    try:
        _, d = train(call, train_config(call.ctx, t.arm, 0, "probe"), "probe")
    except Exception as e:                                    # noqa: BLE001 - crash or NaN: ARM
        return {"ok": False, "scope": "ARM", "error": repr(e)}
    pr = d.get("probe") or {}
    good = (pr.get("rmse_4s", 9) <= 0.2 and pr.get("rmse_8s", 9) <= 0.2 and abs(pr.get("nopulse_mu", 9)) <= 0.1
            and abs(pr.get("nopulse_sigma", 9) - 1) <= 0.2)
    return {"ok": True, "probe": pr, "meets_l45": bool(good)}            # report only


def k5(call, t):
    arm = t.params.get("arm")
    if arm is None:
        raise RuntimeError("K5: no offline_ref arm in rules.json")
    run, _ = train(call, train_config(call.ctx, arm, 0, "ceiling"), "ceiling")
    sc = score_pred(_pred(run), _prior(call.ctx), call.ctx.rules)
    ceil = {g: v["gain"] for g, v in sc["cells"]["all"].items()}
    lo = float(call.ctx.rules.get("k5_min_gain", 0.01))
    flat = sorted(g for g, v in ceil.items() if not v > lo)
    ok = len(flat) < len(ceil)
    return {"ok": ok, "scope": "ALL" if not ok else "HEAD", "ceiling": ceil, "ceiling_masks": flat,
            "heads": [] if ok else flat}


def e1(call, t):
    """One screen run (E1, EX or L6): fixed updates, checkpoint verified, output contract, N6 receipt."""
    ctx = call.ctx
    v = t.params.get("variant", "e1")
    extra = {k: t.params[k] for k in ("switch", "frac") if k in t.params}
    run, d = train(call, train_config(ctx, t.arm, t.seed, v, **extra), "run")
    _pred(run)                                                       # contract (a) checks, raises on a bad file
    ck = d.get("checkpoint")
    ck_ok = bool(ck) and (run / ck).exists() and sha256_file(run / ck) == d.get("checkpoint_sha256")
    want = int(ctx.rules["updates"] * (float(extra.get("frac", 1.0)) if v == "curve" else 1.0))
    upd_ok = int(d.get("updates", -1)) == want if v != "curve" else int(d.get("updates", -1)) > 0
    return {"ok": ck_ok and upd_ok, "run_dir": str(run), "checkpoint_ok": ck_ok, "updates": d.get("updates"),
            "n6": {k: d.get(k) for k in ("updates", "supervised_ticks", "batch_episodes", "h5")}, "ups": d.get("ups")}


def pk(call, t, variant="pk"):
    """Packing number: n identical smoke runs at once on this card for n in pack.try; keep the smallest n beyond
    which total updates/s grows < pack.min_gain; packed must equal alone within 1e-3 (final loss)."""
    ctx = call.ctx
    arm = max(ctx.rules["arms"], key=lambda a: ctx.rules["arm_cost"].get(a, 1.0)
              if a not in ctx.masks["arms"] else -1)
    cfg = train_config(ctx, arm, 0, variant)
    tot, alone, eq = {}, None, True
    for n in ctx.rules["pack"]["try"]:
        if call.stop.is_set():
            break
        with ThreadPoolExecutor(n) as ex:
            outs = list(ex.map(lambda i: train(call, cfg, f"n{n}_{i}"), range(n)))
        tot[n] = float(sum(float(d.get("ups") or 0) for _, d in outs))
        losses = [float(d["loss_last"]) for _, d in outs]
        if alone is None:
            alone = losses[0]
        eq &= all(abs(x - alone) <= 1e-3 for x in losses)
    ns = sorted(tot)
    pick = ns[0] if ns else 1
    for a_, b_ in zip(ns, ns[1:]):
        if tot[b_] >= tot[a_] * (1 + float(ctx.rules["pack"].get("min_gain", 0.05))):
            pick = b_
        else:
            break
    pick = min(pick, int(ctx.rules["pack"].get("max_per_gpu", 8)))
    if not eq:
        return {"ok": False, "scope": "FALLBACK", "fallback": {"pack": 1}, "pack": {"per_gpu": 1}, "ups": tot}
    return {"ok": True, "pack": {"per_gpu": pick}, "ups": tot, "arm": arm, "mode": "cuda streams"}


def pk0(call, t):
    return pk(call, t, "synthetic")


def aud(call, t):
    """N6 across arms: supervised ticks and updates within 1 %; batch 8; H5 off. One arm off: ARM; most: ALL."""
    ctx = call.ctx
    rec = {a: ctx.result(key("S1A", a)).get("n6", {}) for a in ctx.rules["arms"]
           if ctx.state.get(key("S1A", a)) == "PASS"}
    if not rec:
        return {"ok": False, "scope": "ALL", "note": "no S1A passed"}
    med = {k: float(np.median([float(r.get(k) or 0) for r in rec.values()])) for k in ("updates", "supervised_ticks")}
    off = []
    for a, r in rec.items():
        bad = [k for k in med if med[k] > 0 and abs(float(r.get(k) or 0) - med[k]) > 0.01 * med[k]]
        if int(r.get("batch_episodes") or 0) != 8:
            bad.append("batch_episodes")
        if r.get("h5"):
            bad.append("h5 on")
        if bad:
            off.append(a)
    if not off:
        return {"ok": True, "median": med, "arms": sorted(rec)}
    return {"ok": False, "scope": "ALL" if len(off) > len(rec) / 2 else "ARM", "arms": off, "median": med}


def sc(call, t):
    ctx = call.ctx
    run = ctx.result(t.params["run"]).get("run_dir")
    if not run:
        raise RuntimeError(f"{t.params['run']} has no run_dir")
    d = _pred(run)
    s = score_pred(d, _prior(ctx), ctx.rules)
    s.update(run=t.params["run"], arm=t.arm, seed=t.seed, variant=t.params.get("variant"))
    json.dump(s, open(Path(call.dir) / "score.json", "w"), indent=1, default=float)
    return {"ok": True, "score": s}


def gate4(call, t):
    """Per guess group: complete rounds 0..S-1, heads not masked (HEAD masks, K5 ceiling masks), win rule."""
    ctx, g = call.ctx, t.group
    S = int(ctx.rules["rounds"])
    ranked = arms_with(ctx.rules, *ctx.rules.get("rank_roles", ["reference", "candidate", "baseline"]))
    rounds = [s for s in complete_rounds(ctx, ranked) if s < S]
    masked = set(ctx.masks["heads"]) | set(ctx.result("K5").get("ceiling_masks", []))
    heads = [h for h in ctx.rules["guess_groups"][g] if h not in masked]
    base = {"group": g, "rounds": rounds, "heads": heads, "masked_heads": sorted(set(ctx.rules["guess_groups"][g])
                                                                                   & masked)}
    if len(rounds) < S or not heads:
        return {"ok": True, "verdict": "INCOMPLETE", "top_arms": [], **base}
    per_arm = {}
    for a in ranked:
        if a in ctx.masks["arms"]:
            continue
        ms, ses = [], []
        for s in rounds:
            gg, se = group_gain(ctx.result(key("SC", f"E1:{a}/s{s}")).get("score", {"cells": {}}), heads)
            if gg is not None:
                ms.append(gg)
                ses.append(se or 0.0)
        if len(ms) == len(rounds):
            spread = float(np.var(ms, ddof=1)) if len(ms) > 1 else 0.0
            per_arm[a] = (float(np.mean(ms)), math.sqrt((np.mean(np.square(ses)) + spread) / len(ms)))
    z = float(ctx.result("WNULL").get("z", ctx.rules.get("win_z", 2.0)))
    verdict, winner, tie = win_rule(per_arm, z)
    top = sorted(per_arm, key=lambda a: -per_arm[a][0])[: int(ctx.rules["l6"].get("top_per_group", 2))]
    claims = theory_claims(ctx)
    th = {a: claims.get(a, {}).get(g) for a in tie}
    return {"ok": True, "verdict": verdict, "winner": winner, "tie_set": tie, "top_arms": top, "z": z,
            "per_arm": {a: {"gain": m, "se": s} for a, (m, s) in per_arm.items()}, "theory": th, **base}


def theory_claims(ctx):
    """The machine-readable block of design/stages/02-theory-cards.md: {arm: {group: 'can' | 'partly' | 'cannot'}}."""
    p = ctx.rules.get("theory_cards")
    if not p:
        return {}
    p = _rules_rel(ctx, p)
    if not p.exists():
        return {}
    txt = p.read_text()
    a = txt.find("```json", txt.find("## Machine-readable claims"))
    if a < 0:
        return {}
    b = txt.find("```", a + 7)
    try:
        return json.loads(txt[a + 7:b]).get("claims", {})
    except json.JSONDecodeError:
        return {}


def l78b(call, t):
    ctx = call.ctx
    a = ctx.result(t.params["sc"]).get("score")
    b = ctx.result(t.params["base_sc"]).get("score")
    if not a or not b:
        return {"ok": True, "skipped": "no score for the variant or its base"}
    heads = [h for hs in ctx.rules["guess_groups"].values() for h in hs if h not in ctx.masks["heads"]]
    ga, _ = group_gain(a, heads)
    gb, _ = group_gain(b, heads)
    if ga is None or gb is None or ga <= gb:
        return {"ok": True, "skipped": "did not beat its base", "gain": ga, "base_gain": gb}
    raise NotWired("L7/L8 on an L6 variant (stress inference, export) not wired")


def r_(call, t):
    from deep.training.job import report
    return {"ok": True, **report.final(call.ctx)}


def not_wired(what):
    def fn(call, t):
        raise NotWired(what)
    fn.__name__ = "not_wired"
    return fn


REAL = {
    "B0": pre_b0, "SP": pre_sp, "FRZ": pre_frz, "STG": pre_stg, "P0": p0, "TEL": tel, "C1S": c1s,
    "C1A": not_wired("C1A per-arm causality / reset / NaN / count through the production loader"),
    "G0": g0, "DP": dp, "DRAW": draw, "D1": d1,
    "N1": not_wired("N1 per-wheel sim fixtures (collect.py)"), "XC": not_wired("XC stress collect (collect.py)"),
    "XV": not_wired("XV stress-set checks"), "WNULL": not_wired("WNULL null calibration of the frozen win rule"),
    "L8E": not_wired("L8E export + latency proxy"), "PK0": pk0, "RES": res_, "GATE1": gate,
    "C2": not_wired("C2 baselines on the packed view"), "S1R": s1r, "S1A": s1a, "K1": k1, "K2": k2, "K3": k3,
    "PK": pk, "AUD": aud, "GATE2": gate2, "K4": k4, "K5": k5, "GATE3": gate3, "E1": e1, "EX": e1, "SC": sc,
    "N4": not_wired("N4 motor leak check on paired-cap worlds"), "GATE4": gate4, "L6": e1, "SC6": sc,
    "L7": not_wired("L7 stress inference per cell"), "GAIT": e1, "L8": not_wired("L8 export parity / N11"),
    "L78B": l78b, "R": r_, "P6": lambda call, t: {"ok": True, "top_arms": top_arms(call.ctx)},
}
GRAPH_IDS = ["B0", "SP", "FRZ", "STG", "P0", "TEL", "C1S", "C1A", "G0", "DP", "DRAW", "N1", "XC", "XV", "WNULL", "L8E",
             "PK0", "D1", "RES", "GATE1", "C2", "S1R", "S1A", "K1", "K2", "K3", "PK", "AUD", "GATE2", "K4", "K5",
             "GATE3", "E1", "EX", "SC", "N4", "GATE4", "L6", "SC6", "L7", "GAIT", "L8", "L78B", "R"]
