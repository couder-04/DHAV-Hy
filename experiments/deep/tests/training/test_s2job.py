"""Training job (build contract E): the job scheduler, graph v2, telemetry, GPU workers, scoring, report. CPU only, seconds.

Fake task graphs with fake GPU slots check the scheduler rules: independent tasks overlap, dependents wait, a planted
failure blocks only its scope (ALL, DEVICE, ARM, HEAD, FALLBACK, PROCESS retry), R runs after a failure and on
SIGTERM, complete seed rounds only, resume skips DONE tasks. Then graph v2 itself (every ID, needs exist, no cycle),
the scoring stand-in on known answers, telemetry stub rows, a spawned GPU worker process with a fake trainer, and the
whole job as a dry run in a subprocess: killed by SIGTERM (partial report, exit 2), then resumed to the end.

usage: python -m tests.training.test_s2job [scratch dir]      or: from tests.training import test_s2job; test_s2job.run(dir)
"""
import json
import math
import os
import signal
import subprocess
import sys
import tempfile
import threading
import time
import traceback
from pathlib import Path

import numpy as np

PIPE = Path(__file__).resolve().parents[2]      # the repo root
from deep.jobs import dry, gpu_worker, telemetry  # noqa: E402
from deep.jobs.graph import (
    adapters,
    build,
    context,
    gates,
    gpu_runs,
    packing,
    preflight,
    rules_loader,
    scoring,
    task_model,
    training_runs,
)  # noqa: E402
from deep.jobs.scheduling.call import Call  # noqa: E402
from deep.jobs.scheduling.scheduler import Scheduler, SchedulerOptions  # noqa: E402

CHECKS = []
OUT = None


def check(name):
    def deco(fn):
        CHECKS.append((name, fn))
        return fn
    return deco


# ----------------------------------------------------------------------------- a fake graph
def rules(**over):
    base = {"status_every_s": 0, "telemetry_s": 0.1, "stop_grace_s": 2, "walltime_s": 3600, "ex_margin_s": 0,
            "cpu_reserve_per_gpu": 0, "device": "cpu", "save_every_s": 0.0}
    base.update(over)
    return rules_loader.load_rules(rules_loader.RULES_PATH, base)


class Rec:
    """Records start / end times of every fake task (thread safe)."""

    def __init__(self):
        self.t, self.lock = {}, threading.Lock()

    def fn(self, dur=0.15, ok=True, raise_=False, hang=False, **res):
        def f(call, t):
            st = time.time()
            if hang:
                while not call.stop.is_set():
                    time.sleep(0.01)
            else:
                time.sleep(dur)
            with self.lock:
                self.t[t.key] = (st, time.time(), call.gpu)
            if raise_:
                raise RuntimeError("planted")
            return {"ok": ok, **res}
        return f


def T(key, rec, resource="cpu", needs=(), after=(), scope="ALL", arm=None, gpu=None, **kw):
    fn = kw.pop("fn", None) or rec.fn(**{k: kw.pop(k) for k in list(kw) if k in ("dur", "ok", "raise_", "hang")},
                                      **kw.pop("res", {}))
    return task_model.Task(
        id=key.split("[")[0],
        key=key,
        resource=resource,
        scope=scope,
        rule="fake",
        fn=fn,
        needs=list(needs),
        after=list(after),
        arm=arm,
        gpu=gpu,
        **kw,
    )


def job(graph_tasks, d, gpus=(0, 1), cpus=4, r=None, resume=True):
    ctx = context.GraphContext(r or rules(), d, gpus=gpus)
    s = Scheduler(graph_tasks, ctx, SchedulerOptions(cpus=cpus, poll_s=0.01, should_resume=resume))
    return s, ctx


def R(rec):
    return T("R", rec, dur=0.0, finally_=True, real_data=False, scope="NONE")


def overlap(a, b):
    return a[0] < b[1] and b[0] < a[1]


@check("independent tasks overlap (CPU pool and both fake GPUs); dependents wait for their needs")
def _():
    rec = Rec()
    ts = [T("A", rec), T("B", rec), T("C", rec, needs=["A", "B"]),
          T("G[1]", rec, "gpu", weight=0.5), T("G[2]", rec, "gpu", weight=0.5), T("G[3]", rec, "gpu", weight=0.5),
          T("G[4]", rec, "gpu", weight=0.5), T("D", rec, "gpu", needs=["C"], weight=1.0), R(rec)]
    s, ctx = job(ts, OUT / "overlap")
    st = s.run()
    assert all(v == "PASS" for v in st.values()), st
    t = rec.t
    assert overlap(t["A"], t["B"]), "independent CPU tasks did not overlap"
    g = [t[f"G[{i}]"] for i in range(1, 5)]
    assert all(overlap(g[0], x) for x in g[1:]), "4 half-card GPU tasks on 2 cards did not all run at once"
    assert {x[2] for x in g} == {0, 1}, "both cards not used"
    assert t["C"][0] >= max(t["A"][1], t["B"][1]) - 1e-3, "C started before its needs ended"
    assert t["D"][0] >= t["C"][1] - 1e-3 and t["R"][0] >= max(v[1] for k, v in t.items() if k != "R") - 1e-3
    use = s.gpu_use()
    assert use["used_card_s"] > 0 and abs(use["used_card_s"] + sum(use["idle_card_s"].values()) - use["wall_card_s"]) \
        < 0.1 * use["wall_card_s"] + 0.05, use
    return f"4 GPU tasks over 2 cards at once; used {use['used_card_s']:.2f} of {use['wall_card_s']:.2f} card-s"


@check("GPU queue: slowest first; packing number sets the share; exclusive waits for a whole card")
def _():
    rec = Rec()
    ts = [T(f"E[{i}]", rec, "gpu", cost=float(c), dur=0.05) for i, c in enumerate([1, 5, 3, 9, 2])] + [R(rec)]
    s, ctx = job(ts, OUT / "slowfirst", gpus=(0,))
    s.run()
    order = sorted(("E[0]", "E[1]", "E[2]", "E[3]", "E[4]"), key=lambda k: rec.t[k][0])
    assert order == ["E[3]", "E[1]", "E[2]", "E[4]", "E[0]"], order
    rec = Rec()
    ts = [T(f"P[{i}]", rec, "gpu", dur=0.2) for i in range(4)] + [T("X", rec, "gpu", exclusive=True, dur=0.05,
                                                                    cost=100.0), R(rec)]
    s, ctx = job(ts, OUT / "pack", gpus=(0,))
    ctx.pack["per_gpu"] = 4
    s.run()
    p = [rec.t[f"P[{i}]"] for i in range(4)]
    assert all(overlap(p[0], x) for x in p[1:]), "packing 4 did not run 4 at once"
    x = rec.t["X"]
    assert all(not overlap(x, y) for y in p), "exclusive task shared the card"
    return "order by cost 9,5,3,2,1; 4 runs per card at packing 4; exclusive alone"


@check("ARM failure masks only that arm: its later tasks MASKED, other arms and arm-free tasks run")
def _():
    rec = Rec()
    ts = []
    for a in ("a1", "a2", "a3"):
        ts += [T(f"C1A[{a}]", rec, arm=a, scope="ARM", ok=(a != "a2")),
               T(f"S1A[{a}]", rec, "gpu", needs=[f"C1A[{a}]"], arm=a, scope="ARM"),
               T(f"E1[{a}]", rec, "gpu", needs=[f"S1A[{a}]"], arm=a, scope="ARM")]
    ts += [T("AUD", rec, needs=[f"S1A[{a}]" for a in ("a1", "a2", "a3")]), R(rec)]
    s, ctx = job(ts, OUT / "arm")
    st = s.run()
    assert st["C1A[a2]"] == "FAIL" and st["S1A[a2]"] == "MASKED" and st["E1[a2]"] == "MASKED", st
    assert all(st[f"{x}[{a}]"] == "PASS" for x in ("S1A", "E1") for a in ("a1", "a3")), st
    assert st["AUD"] == "PASS" and st["R"] == "PASS" and "a2" in ctx.masks["arms"], st
    m = json.load(open(OUT / "arm" / "masks.json"))
    assert list(m["arms"]) == ["a2"] and not m["all"], m
    return "a2 masked in masks.json; a1, a3 and AUD ran"


@check("HEAD failure masks the head and lets dependents run; FALLBACK goes on; NONE is report only")
def _():
    rec = Rec()
    ts = [T("N1", rec, scope="HEAD", ok=False, params={"heads": ["slip_FL", "slip_FR"]}),
          T("PK0", rec, scope="FALLBACK", ok=False, res={"fallback": {"pack": 1}}),
          T("K4", rec, scope="NONE", ok=False),
          T("GATE1", rec, needs=["N1", "PK0", "K4"]), T("E1", rec, "gpu", needs=["GATE1"]), R(rec)]
    s, ctx = job(ts, OUT / "head")
    st = s.run()
    assert st["GATE1"] == "PASS" and st["E1"] == "PASS", st
    assert set(ctx.masks["heads"]) == {"slip_FL", "slip_FR"} and "PK0" in ctx.masks["fallbacks"], ctx.masks
    assert ctx.pack["per_gpu"] == 1
    return "heads slip_FL, slip_FR masked; GATE1 and E1 ran"


@check("DEVICE failure: that card leaves the pool, unpinned GPU tasks move to the other card")
def _():
    rec = Rec()
    ts = [T("G0[0]", rec, "gpu", gpu=0, scope="DEVICE", ok=False), T("G0[1]", rec, "gpu", gpu=1, scope="DEVICE"),
          T("RES[0]", rec, "gpu", gpu=0, needs=["G0[0]"], scope="DEVICE"),
          T("RES[1]", rec, "gpu", gpu=1, needs=["G0[1]"], scope="DEVICE")]
    ts += [T(f"E1[{i}]", rec, "gpu", needs=["RES[0]", "RES[1]"], weight=0.5) for i in range(4)] + [R(rec)]
    s, ctx = job(ts, OUT / "device")
    st = s.run()
    assert st["G0[0]"] == "FAIL" and st["RES[0]"] == "BLOCKED" and st["RES[1]"] == "PASS", st
    assert all(st[f"E1[{i}]"] == "PASS" and rec.t[f"E1[{i}]"][2] == 1 for i in range(4)), \
        {k: v[2] for k, v in rec.t.items()}
    assert "0" in ctx.masks["devices"] and s.idle.get("device failed", 0) > 0
    return "all E1 ran on GPU 1; GPU 0 idle counted as 'device failed'"


@check("ALL failure stops real-data work (running tasks finish); R runs after it; exit state recorded")
def _():
    rec = Rec()
    ts = [T("C1S", rec, dur=0.05, ok=False, scope="ALL"), T("SLOW", rec, dur=0.3), T("D1", rec, needs=["C1S"]),
          T("LATER", rec, needs=["SLOW"]), T("TEL", rec, needs=["SLOW"], real_data=False, scope="NONE"), R(rec)]
    s, ctx = job(ts, OUT / "all")
    st = s.run()
    assert st["C1S"] == "FAIL" and st["D1"] == "BLOCKED" and st["LATER"] == "BLOCKED", st
    assert st["SLOW"] == "PASS" and st["TEL"] == "PASS" and st["R"] == "PASS", st
    assert rec.t["R"][0] >= rec.t["SLOW"][1] - 1e-3
    return "D1, LATER blocked; SLOW finished; TEL (no real data) ran; R last"


@check("PROCESS: a transient failure gets one retry; a second failure is final")
def _():
    rec, n = Rec(), {"a": 0, "b": 0}

    def flaky(name, fails):
        def f(call, t):
            n[name] += 1
            if n[name] <= fails:
                raise RuntimeError("transient")
            return {"ok": True}
        return f
    ts = [T("E1[a]", rec, "gpu", fn=flaky("a", 1), retries=1, scope="ARM", arm="a"),
          T("E1[b]", rec, "gpu", fn=flaky("b", 2), retries=1, scope="ARM", arm="b"), R(rec)]
    s, ctx = job(ts, OUT / "retry")
    st = s.run()
    assert st["E1[a]"] == "PASS" and n["a"] == 2 and st["E1[b]"] == "FAIL" and n["b"] == 2, (st, n)
    return "a: fail, retry, pass; b: fail, retry, fail (ARM)"


@check("NotWired fails in the task's scope and never retries")
def _():
    rec = Rec()
    ts = [
        T("N4", rec, fn=adapters.not_wired("x"), scope="HEAD", retries=1, params={"heads": ["motor"]}),
        T("GATE4", rec, needs=["N4"]),
        R(rec),
    ]
    s, ctx = job(ts, OUT / "notwired")
    st = s.run()
    r = ctx.results["N4"]
    assert st["N4"] == "FAIL" and r["not_wired"] and st["GATE4"] == "PASS" and "motor" in ctx.masks["heads"], st
    return "N4 not wired -> motor masked, GATE4 runs"


@check("SIGTERM: no new task starts, running ones get the stop flag, the rest CANCELLED, R runs")
def _():
    rec = Rec()
    ts = [T("E1[a]", rec, "gpu", hang=True, scope="ARM", arm="a"), T("E1[b]", rec, "gpu", needs=["E1[a]"]),
          T("SC", rec, needs=["E1[b]"]), R(rec)]
    s, ctx = job(ts, OUT / "sigterm")
    old = signal.signal(signal.SIGTERM, lambda *a: s.stop("SIGTERM"))
    try:
        threading.Timer(0.3, lambda: os.kill(os.getpid(), signal.SIGTERM)).start()
        st = s.run()
    finally:
        signal.signal(signal.SIGTERM, old)
    assert s.stop_reason == "SIGTERM" and st["R"] == "PASS", st
    assert st["E1[b]"] == "CANCELLED" and st["SC"] == "CANCELLED" and "E1[b]" not in rec.t, st
    assert json.load(open(OUT / "sigterm" / "state.json"))["stop"] == "SIGTERM"
    return f"stopped by SIGTERM; E1[a] {st['E1[a]']}; R ran"


@check("resume skips tasks with a PASS DONE.json (same fingerprint); a changed rules hash reruns them")
def _():
    rec = Rec()
    d = OUT / "resume"
    ts = lambda: [T("A", rec), T("B", rec, needs=["A"], ok=False, scope="ARM", arm="x"), T("C", rec, needs=["A"]),
                  R(rec)]
    s, ctx = job(ts(), d)
    s.run()
    rec.t.clear()
    s2, ctx2 = job(ts(), d)
    assert set(s2.resumed) == {"A", "C"}, s2.resumed
    s2.run()
    assert set(rec.t) == {"B", "R"}, sorted(rec.t)          # only the failed task and R run again
    s3, _ = job(ts(), d, r=rules(win_z=2.5))
    assert not s3.resumed, s3.resumed
    return "second run: A, C resumed; only B and R ran"


@check("complete seed rounds only: a failed run removes its round; EX opens round by round; GATE4 INCOMPLETE")
def _():
    r = rules(rounds=2, ex={"rounds": 2, "curve": []})
    ctx = context.GraphContext(r, OUT / "rounds", gpus=(0,))
    arms = ["a", "b"]
    for s in range(4):
        for a in arms:
            rk = task_model.key("E1" if s < 2 else "EX", a, f"s{s}")
            ctx.state[rk] = "PASS"
            ctx.state[task_model.key("SC", rk.replace("[", ":").rstrip("]"))] = "PASS"
    ctx.state["E1[b/s1]"] = "FAIL"
    ctx.state["SC[EX:a/s3]"] = "PENDING"
    assert scoring.complete_rounds(ctx, arms) == [0, 2], scoring.complete_rounds(ctx, arms)
    ctx.masks["arms"]["b"] = "x"                         # a masked arm leaves the round set
    assert scoring.complete_rounds(ctx, arms) == [0, 1, 2]
    # EX gating in the scheduler: EX round 3 waits until every round-2 EX started, and all wait for E1
    rec = Rec()
    ts = [T("E1[a/s0]", rec, "gpu", dur=0.2, cost=10.0, seed=0)]
    for s_ in (2, 3):
        ts += [T(f"EX[{a}/s{s_}]", rec, "gpu", dur=0.1, priority=-1, seed=s_, cost=1.0, params={"variant": "ex"})
               for a in arms]
    sch, c2 = job(ts + [R(rec)], OUT / "exgate", gpus=(0,), r=r)
    c2.pack["per_gpu"] = 2
    sch.run()
    t = rec.t
    assert min(t[f"EX[{a}/s2]"][0] for a in arms) >= t["E1[a/s0]"][0], "EX started before E1"
    assert min(t[f"EX[{a}/s3]"][0] for a in arms) >= max(t[f"EX[{a}/s2]"][0] for a in arms) - 1e-3
    # EX that cannot fit before the walltime are CANCELLED, not run
    rec = Rec()
    sch, c3 = job([T("EX[a/s2]", rec, "gpu", priority=-1, seed=2, cost=1e6, params={"variant": "ex"}), R(rec)],
                  OUT / "exwall", gpus=(0,), r=r)
    st = sch.run()
    assert st["EX[a/s2]"] == "CANCELLED" and "EX[a/s2]" not in rec.t, st
    # GATE4 with a missing round
    g4 = task_model.Task(
        id="GATE4", key="GATE4[fast]", resource="none", scope="NONE", rule="", group="fast"
    )
    ctx.masks["arms"].clear()
    ctx.rules = dict(rules(rounds=2, rank_roles=["candidate"], ex={"rounds": 0, "curve": []}))
    ctx.rules.update(arms={"a": "candidate", "b": "candidate"}, families={"f": ["a", "b"]})
    res = gates.gate4(type("C", (), {"ctx": ctx})(), g4)
    assert res["verdict"] == "INCOMPLETE" and res["rounds"] == [0], res
    return "rounds [0, 2] with b/s1 failed; EX round 3 after round 2 started; GATE4 INCOMPLETE"


@check("graph v2: every task ID present, every need exists, no cycle, keys unique, scopes and resources valid")
def _():
    r = rules()
    ts = build.build(r, (0, 1))
    ids = {t.id for t in ts}
    pre = set(adapters.GRAPH_IDS) - {"L6", "SC6", "L7", "GAIT", "L8", "L78B"}
    assert pre <= ids, sorted(pre - ids)
    keys = {t.key for t in ts}
    for t in ts:
        assert t.scope in task_model.SCOPES and t.resource in task_model.RESOURCES, t
        miss = [d for d in t.needs + t.after if d not in keys]
        assert not miss, (t.key, miss)
    state, order = {}, []

    def visit(k, stack=()):
        if k in stack:
            raise AssertionError(f"cycle through {k}")
        if k in state:
            return
        t = next(x for x in ts if x.key == k)
        for d in t.needs + t.after:
            visit(d, stack + (k,))
        state[k] = 1
    for t in ts:
        visit(t.key)
    S = r["rounds"]
    n_e1 = sum(t.id == "E1" for t in ts)
    assert n_e1 == len(r["arms"]) * S, n_e1
    e1 = next(t for t in ts if t.key == "E1[tok/s0]")
    assert set(e1.needs) == {"GATE2[tok]", "GATE3", "K3[tok]"} and "K5" not in e1.needs   # M57, M09
    g3 = next(t for t in ts if t.key == "GATE3")
    assert "K5" not in g3.needs
    g4 = next(t for t in ts if t.key == "GATE4[fast]")
    assert "WNULL" in g4.needs and "N4" in g4.needs                                          # M06b, M27b
    # spawned post-GATE4 tasks for two top arms
    ctx = context.GraphContext(r, OUT / "spawn")
    for g in r["guess_groups"]:
        ctx.state[f"GATE4[{g}]"] = "PASS"
        ctx.results[f"GATE4[{g}]"] = {"top_arms": ["lru", "tcn"]}
    sp = build.spawn_post_gate4(ctx)
    n6 = sum(t.id == "L6" for t in sp)
    assert n6 == 2 * len(r["l6"]["switches"]) * S and {t.id for t in sp} == {"L6", "SC6", "L78B", "L7", "L8", "GAIT"}
    return f"{len(ts)} tasks before GATE4 ({len(ids)} IDs), {len(sp)} spawned for 2 top arms"


@check("graph v2 cost order: with the rules guesses the slowest arm's E1 is first in the GPU queue")
def _():
    r = rules()
    ctx = context.GraphContext(r, OUT / "cost")
    ts = [t for t in build.build(r, (0, 1)) if t.id == "E1"]
    first = max(ts, key=lambda t: t.cost_s(ctx))
    assert first.arm == max(r["arm_cost"], key=r["arm_cost"].get), first.key
    ctx.measured_ups["attn_full"] = 1e6                      # measured speed replaces the guess
    first = max(ts, key=lambda t: t.cost_s(ctx))
    assert first.arm == "tok", first.key
    return "attn_full first by guess; tok first once attn_full is measured fast"


@check("scoring stand-in: known gains (ln(sd/sigma) for Gaussians), episode-block SE, cells, win rule")
def _():
    rng = np.random.default_rng(0)
    n_e, T = 60, 200
    N = n_e * T
    y = rng.normal(size=N)
    s = 0.5
    mu = y + rng.normal(size=N) * s                         # error sd = s in law, sigma = s
    yb = (rng.random(N) < 0.3).astype(float)
    t = np.tile(np.arange(T) * 0.1, n_e)
    d = {"guesses": ["vx", "push_recent"], "kinds": ["gauss", "bern"], "Y": np.stack([y, yb], 1),
         "mu": mu[:, None], "sigma": np.full((N, 1), s), "p": np.full((N, 1), 0.3), "epi": np.repeat(np.arange(n_e), T),
         "t": t, "events": np.stack([t, (t > 10).astype(float), np.zeros(N), np.full(N, np.nan)], 1),
         "event_names": ["t_since_start", "slip_seen", "sat_seen", "t_to_fall"]}
    prior = {"vx": {"mu": 0.0, "sd": 1.0}, "push_recent": {"p": 0.3}}
    sc = scoring.score_pred(d, prior, rules(cells_min_episodes=50))
    g = sc["cells"]["all"]["vx"]
    want = math.log(1 / s) + 0.5 * (1 + 0) - 0.5 * 1          # E[prior nll - model nll] = ln(1/s) + (1 - 1) / 2
    assert abs(g["gain"] - want) < 0.03 and g["se"] is not None and g["n_epi"] == n_e, (g, want)
    assert abs(sc["cells"]["all"]["push_recent"]["gain"]) < 1e-9          # p = prior -> 0
    assert sc["cells"]["before"]["vx"]["n_epi"] == n_e and not sc["cells"]["all"]["vx"]["insufficient"]
    assert abs(sc["calib"]["vx"]["cover1"] - 0.683) < 0.02
    est, se, ne = scoring.block_se(
        np.r_[np.ones(10), -np.ones(10)], np.r_[np.zeros(10), np.ones(10)], bootstrap_count=2000
    )
    assert abs(est) < 1e-12 and 0.6 < se < 1.4 and ne == 2, se             # episode blocks, not rows (~0.22)
    assert scoring.win_rule({"a": (1.0, 0.1), "b": (0.5, 0.1)})[:2] == ("winner", "a")
    v, w, tie = scoring.win_rule({"a": (1.0, 0.1), "b": (0.9, 0.1), "c": (0.1, 0.1)})
    assert v == "tie" and set(tie) == {"a", "b"}, tie
    return f"vx gain {g['gain']:.4f} vs ln 2 = {want:.4f}; block SE {se:.2f}"


@check("telemetry: stub rows every interval without nvidia-smi; real rows parsed; read back")
def _():
    d = OUT / "tel"
    tel = telemetry.Telemetry(d, gpus=(0, 1), progress=lambda: {"ups": 12.5, "projected_finish_s": 40.0},
                              settings=telemetry.TelemetrySettings(every_s=0.05, smi=lambda: None))
    tel.start()
    time.sleep(0.4)
    tel.stop()
    rows = telemetry.read(d / "telemetry.csv")
    assert tel.samples >= 4 and len(rows) == 2 * tel.samples and {r["source"] for r in rows} == {"stub"}, len(rows)
    assert rows[-1]["ups"] == 12.5 and math.isnan(rows[-1]["util_pct"])
    card_row = {"gpu": 0, "util_pct": 91.0, "mem_used_mib": 70000.0, "mem_total_mib": 81920.0, "power_w": 300.0}
    t2 = telemetry.Telemetry(OUT / "tel2", settings=telemetry.TelemetrySettings(smi=lambda: [card_row]))
    t2.sample()
    r2 = telemetry.read(OUT / "tel2" / "telemetry.csv")[0]
    assert r2["source"] == "nvidia-smi" and r2["util_pct"] == 91.0
    return f"{tel.samples} samples in 0.4 s; this machine's nvidia-smi: {telemetry.nvidia_smi() is not None}"


def fake_trainer(config, data_view, out_dir, device, stream=None):
    """Module-level, so a spawned worker process can import it."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    json.dump({"status": "done", "pid": os.getpid(), "view": data_view, "device": device,
               "cuda_visible": os.environ.get("CUDA_VISIBLE_DEVICES")}, open(out / "DONE.json", "w"))
    return out


def fake_loader(data, device):
    return {"data": data, "loaded_in": os.getpid()}, {"ok": True, "rows": 7}


@check("GPU worker: a spawned process per card loads data once, runs jobs in threads, routes errors")
def _():
    options = gpu_worker.WorkerOptions(device="cpu", trainer="tests.training.test_s2job:fake_trainer",
                                       loader="tests.training.test_s2job:fake_loader")
    pool = gpu_worker.Pool([0, 1], "DATA", options=options)
    try:
        assert pool.load(0)["rows"] == 7 and pool.load(1)["rows"] == 7
        outs = []
        th = [threading.Thread(target=lambda i=i: outs.append(pool.run(i % 2, {"x": i}, OUT / "gw" / f"r{i}")))
              for i in range(4)]
        [t.start() for t in th]
        [t.join() for t in th]
        recs = [json.load(open(OUT / "gw" / f"r{i}" / "DONE.json")) for i in range(4)]
        pids = {r["pid"] for r in recs}
        assert len(outs) == 4 and len(pids) == 2 and os.getpid() not in pids, pids
        assert all(r["view"]["loaded_in"] == r["pid"] for r in recs)         # the data lives in the worker
        try:
            pool.run(0, {"x": 1}, "/proc/forbidden/run")
        except RuntimeError as e:
            assert "Error" in str(e)
        else:
            raise AssertionError("a failing run did not raise")
    finally:
        pool.close()
    lp = gpu_worker.local_pool([0], "D", options=gpu_worker.WorkerOptions(trainer=fake_trainer, loader=fake_loader))
    lp.run(0, {}, OUT / "gw" / "local")
    assert json.load(open(OUT / "gw" / "local" / "DONE.json"))["pid"] == os.getpid()
    return "2 worker processes, 4 runs, data loaded once per process"


@check("adapters on the dry trainer: S1A LR rule + bf16 branch, E1 contract, PK packing, K1/K2/K3 rules")
def _():
    r = rules(**{k: v for k, v in dry.DRY_RULES.items() if k not in ("status_every_s",)})
    ctx = context.GraphContext(
        r,
        OUT / "adapt",
        gpus=(0,),
        pool=gpu_worker.local_pool(
            [0], None, options=gpu_worker.WorkerOptions(trainer=dry.make_trainer(r, 0.0), loader=dry.loader)
        ),
    )
    sch = Scheduler([], ctx, SchedulerOptions(cpus=2, poll_s=0.01))

    def call(t):
        return Call(sch, t, 0, 1)
    t = task_model.Task(id="S1A", key="S1A[tcn]", resource="gpu", scope="ARM", rule="", arm="tcn")
    res = gpu_runs.s1a(call(t), t)
    assert res["ok"] and res["best_lr"] == 0.001 and res["precision"] == "bf16" and res["ups"] > 0, res
    ctx.state["S1A[tcn]"] = "PASS"
    ctx.results["S1A[tcn]"] = res
    assert training_runs.lr_of_family(ctx, "conv") == 0.001
    e = task_model.Task(
        id="E1",
        key="E1[tcn/s0]",
        resource="gpu",
        scope="ARM",
        rule="",
        arm="tcn",
        seed=0,
        params={"variant": "e1"},
    )
    re1 = gpu_runs.e1(call(e), e)
    assert re1["ok"] and re1["checkpoint_ok"] and re1["updates"] == r["updates"], re1
    pk = task_model.Task(id="PK", key="PK", resource="gpu", scope="FALLBACK", rule="")
    rp = packing.pk(call(pk), pk)
    assert rp["ok"] and rp["pack"]["per_gpu"] in r["pack"]["try"], rp
    ctx.results["C2"] = dry.c2(call(pk), pk)
    k1 = task_model.Task(
        id="K1", key="K1", resource="gpu", scope="HEAD", rule="", params={"arm": "H1_noH5"}
    )
    assert gpu_runs.k1(call(k1), k1)["ok"]
    k2 = task_model.Task(
        id="K2", key="K2", resource="gpu", scope="ALL", rule="", params={"arm": "H1_noH5"}
    )
    assert gpu_runs.k2(call(k2), k2)["ok"]
    return f"best lr 0.001, bf16 kept, pack {rp['pack']['per_gpu']} (ups {rp['ups']})"


@check("real leaf adapters on CPU: FRZ hashes, STG sha256sum manifest (a changed file fails), G0 scan == loop")
def _():
    import hashlib
    d = OUT / "pre"
    (d / "staged" / "a").mkdir(parents=True, exist_ok=True)
    (d / "staged" / "a" / "f1.npz").write_bytes(b"x" * 1000)
    (d / "staged" / "f2.json").write_text("{}")
    man = "".join(f"{hashlib.sha256(p.read_bytes()).hexdigest()}  ./{p.relative_to(d / 'staged')}\n"
                  for p in sorted((d / "staged").rglob("*")) if p.is_file())
    (d / "m.sha256").write_text(man)
    (d / "card.md").write_text("card")
    r = rules(
        pre={"staged_manifest": str(d / "m.sha256"), "staged_root": str(d / "staged")},
        frozen={str(d / "card.md"): rules_loader.sha256_file(d / "card.md")},
    )
    ctx = context.GraphContext(r, d / "job", gpus=(0,))
    sch = Scheduler([], ctx, SchedulerOptions(cpus=2))

    def call(tid):
        return Call(
            sch, task_model.Task(id=tid, key=tid, resource="cpu", scope="ALL", rule=""), 0, 2
        ), task_model.Task(id=tid, key=tid, resource="cpu", scope="ALL", rule="")
    assert preflight.pre_frz(*call("FRZ"))["ok"] and preflight.pre_stg(*call("STG"))["ok"]
    (d / "staged" / "a" / "f1.npz").write_bytes(b"y" * 1000)
    (d / "card.md").write_text("card edited")
    st, fz = preflight.pre_stg(*call("STG")), preflight.pre_frz(*call("FRZ"))
    assert not st["ok"] and st["n_bad"] == 1 and not fz["ok"], (st, fz)
    try:
        preflight.pre_b0(*call("B0"))
    except task_model.NotWired:
        pass
    else:
        raise AssertionError("B0 with no record did not say NotWired")
    g = preflight.g0(*call("G0"))
    assert g["ok"] and g["scan_err"] < 1e-4 and g["device"] == "cpu", g
    return f"STG catches 1 changed file; FRZ catches the edit; G0 scan error {g['scan_err']:.1e}"


def _dry(out, *extra, timeout=240):
    cmd = [sys.executable, "-m", "deep.training.job.run", "--dry", "--out", str(out), "--gpus", "0,1", "--cpus", "6",
           "--rules-override", json.dumps({"run_curves_for": [], "status_every_s": 1.0,
                                           "l6": {"switches": ["stores"]}}), *extra]
    return subprocess.Popen(cmd, cwd=str(PIPE), stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)


def _starts(path, after_marker):
    ev = [json.loads(line) for line in open(path)]
    idx = [i for i, e in enumerate(ev) if e["kind"] == "job_start"][after_marker]
    return {e["task"] for e in ev[idx:] if e["kind"] == "start"}


@check("whole job dry run (graph v2, subprocess): SIGTERM -> partial report, exit 2; resume -> finishes, "
       "skips PASS tasks; planted failure blocks only its scope")
def _():
    d = OUT / "dryjob"
    p = _dry(d, "--plant", "E1[tok/s1]=hang,C1A[lru_wide]=fail")
    t0 = time.time()
    while time.time() - t0 < 120:                    # wait until the planted hang is running, then send SIGTERM
        if (d / "events.jsonl").exists() and '"start", "task": "E1[tok/s1]"' in (d / "events.jsonl").read_text():
            break
        time.sleep(0.2)
    time.sleep(0.5)
    p.send_signal(signal.SIGTERM)
    so, se = p.communicate(timeout=120)
    assert p.returncode == 2, (p.returncode, so[-2000:], se[-3000:])
    rep = json.load(open(d / "report" / "report.json"))
    st = json.load(open(d / "state.json"))["state"]
    assert rep["partial"] and rep["stop"] == "SIGTERM" and st["R"] == "PASS", rep["stop"]
    assert st["C1A[lru_wide]"] == "FAIL" and st["S1A[lru_wide]"] == "MASKED" and st["S1A[lru]"] == "PASS", \
        {k: v for k, v in st.items() if "lru" in k}
    n_pass = sum(v == "PASS" for v in st.values())
    p2 = _dry(d, "--plant", "C1A[lru_wide]=fail")
    so2, se2 = p2.communicate(timeout=240)
    assert p2.returncode == 0, (p2.returncode, so2[-2000:], se2[-3000:])
    st2 = json.load(open(d / "state.json"))["state"]
    again = _starts(d / "events.jsonl", -1)
    first_pass = {k for k, v in st.items() if v == "PASS" and k != "R"}
    assert not (again & first_pass), sorted(again & first_pass)[:5]
    assert st2["E1[tok/s1]"] == "PASS" and st2["C1A[lru_wide]"] == "FAIL" and all(
        v == "MASKED" for k, v in st2.items() if "lru_wide" in k and not k.startswith("C1A")), st2
    assert all(v in ("PASS", "MASKED") for k, v in st2.items() if k != "C1A[lru_wide]"), \
        {k: v for k, v in st2.items() if v not in ("PASS", "MASKED")}
    rep2 = json.load(open(d / "report" / "report.json"))
    g4 = {k: v["verdict"] for k, v in rep2["gates"].items() if k.startswith("GATE4")}
    assert not rep2["partial"] and all(v in ("winner", "tie") for v in g4.values()), g4
    figs = [f for f in rep2["figures"] if f.endswith(".png")]
    for f in figs:
        stem = (d / "report" / f).with_suffix("")
        assert stem.with_suffix(".csv").exists() and stem.with_suffix(".json").exists(), f
    assert (d / "status.html").exists() and (d / "telemetry.csv").exists()
    need = {"heat_all.png", "gain_vs_time.png", "before_after.png", "calibration.png", "probe_retention.png",
            "ceilings.png", "seed_bars.png", "theory_vs_outcome.png", "gpu_timeline.png", "gpu_hours.png", "graph.png"}
    assert need <= {Path(f).name for f in figs}, need - {Path(f).name for f in figs}
    return (f"run 1: {n_pass} PASS then SIGTERM (exit 2, partial report); run 2: {len(again)} tasks ran, "
            f"{sum(v == 'PASS' for v in st2.values())} PASS; GATE4 {g4}; {len(figs)} figures, each with CSV + JSON")


def run(out=None):
    global OUT
    OUT = Path(out) if out else Path(tempfile.mkdtemp())
    OUT.mkdir(parents=True, exist_ok=True)
    res = []
    for name, fn in CHECKS:
        try:
            res.append((name, "pass", fn() or ""))
        except Exception as e:                       # noqa: BLE001
            res.append((name, "FAIL", f"{type(e).__name__}: {e}\n{traceback.format_exc(limit=4)}"))
    return res


if __name__ == "__main__":
    res = run(sys.argv[1] if len(sys.argv) > 1 else None)
    for name, status, msg in res:
        print(f"[{status}] {name}" + (f"\n       {msg}" if msg else ""))
    json.dump([{"check": n, "status": s, "note": m} for n, s, m in res], open(OUT / "test_results.json", "w"), indent=1)
    sys.exit(int(any(s == "FAIL" for _, s, _ in res)))
