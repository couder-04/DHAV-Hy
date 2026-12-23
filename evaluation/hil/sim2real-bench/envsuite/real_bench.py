"""Hardware-readiness benchmark: run a policy under the real-world factors.

    python -m envsuite real --policy submission_rma8_p2/final.pt --out real_report

What it does (all on top of existing environments, nothing is added to the frozen suites):

1. ``sweep``       - each modelled factor, one at a time, at its 4 levels, on a few scenarios.
                     Output: per-factor *margin* = the highest level the policy still survives.
2. ``combined``    - low-discrepancy (Halton) samples of ALL factors at once, up to a chosen level.
3. ``adversarial`` - random + local search for the factor combination that hurts the policy most.
4. ``parity``      - the exported policy file is what is scored; float32/float64 and (optional)
                     reference-vs-export action agreement are checked.
5. ``report``      - bench.json + report.html with the gate table.

The factor ranges come from ``envsuite.factors`` (all "assumed" until fitted to a real robot);
pass ``--ranges ranges.yaml`` to override levels without editing code.

Gates (fixed here, before any result is looked at):
    baseline   no-factor success rate                  >= GATES["baseline"]
    margin     every factor passes its first GATES["min_margin"] levels
    combined   success rate of the combined set        >= GATES["combined"]
    parity     max |action diff| float32 vs float64    <= GATES["parity"]
"""

from __future__ import annotations

import json
import math
import multiprocessing as mp
import zlib
from concurrent.futures import ProcessPoolExecutor
from dataclasses import fields, replace
from pathlib import Path

import numpy as np

from . import factors as F
from .bench_scenarios import (  # noqa: F401
    BENCH_SCENARIOS, DEFAULT_MAX_TRIALS, PRESETS, SCENARIO_BUILDERS, SCENARIOS_BENCH, SCENARIOS_CORE,
    SCENARIOS_DEFAULT, SCENARIOS_FULL, SCENARIOS_QUICK, build_scenario, default_limits, expand_scenarios)
from .realism import Realism
from .scenarios import Stress

FELL = {"tilt", "base_height", "trunk_contact", "sim_unstable"}
PROGRESS_MIN = 0.5
"""A trial that survives but covers < 50 % of the commanded forward speed is not a success."""

GATES = {
    "baseline": 0.9,       # success rate with no factor applied
    "min_margin": 2,       # each factor must pass its first 2 levels (mild, moderate)
    "pass_rate": 0.9,      # a level "passes" when this fraction of (scenario x seed) runs succeed
    "combined": 0.8,       # success rate of the combined set (sampled up to level index 1)
    "parity": 1e-3,        # max |action(float32) - action(float64)|
}

# scenarios: see envsuite/bench_scenarios.py


# ----------------------------------------------------------------------
# stress composition: an environment's own stress is kept, never overwritten
# ----------------------------------------------------------------------
def compose_stress(env_stress: Stress | None, factor_stress: Stress | None) -> Stress | None:
    """Combine the stress an environment already defines with the stress a factor sweep applies.

    Per field of ``Stress``:
      * the factor leaves it at nominal -> the environment's value is kept;
      * the environment leaves it at nominal -> the factor's value is used;
      * both set it -> multiplicative fields (nominal 1.0: voltage, kt, kp_scale) are multiplied,
        additive fields (nominal 0.0: the delays) are added.
    So ``stress_voltage`` with a factor that also lowers the voltage ends up with both reductions.
    """
    if factor_stress is None:
        return env_stress
    if env_stress is None:
        return factor_stress
    out = {}
    for f in fields(Stress):
        nominal = f.default
        a, b = getattr(env_stress, f.name), getattr(factor_stress, f.name)
        if b == nominal:
            out[f.name] = a
        elif a == nominal:
            out[f.name] = b
        else:
            out[f.name] = a * b if nominal == 1.0 else a + b
    return Stress(**out)


# ----------------------------------------------------------------------
# per-process context (policy / config loaded once per worker)
# ----------------------------------------------------------------------
def _command_limits(spec, policy, cfg, profile, overrides):
    """RC full-stick speeds: explicit > policy deploy.yaml > config.yaml > suite default (as `envsuite run`)."""
    from .policy import find_deploy_yaml
    from .suites import resolve_command_limits
    deploy_raw, src = getattr(policy.contract, "deploy_raw", None), str(policy.contract.source)
    if deploy_raw is None and isinstance(spec, (str, Path)) and Path(str(spec)).is_file():
        dy = find_deploy_yaml(Path(str(spec)))
        if dy is not None:
            import yaml
            deploy_raw, src = yaml.safe_load(dy.read_text(encoding="utf-8")) or {}, str(dy)
    return resolve_command_limits(deploy_raw, cfg.commands, overrides or {}, deploy_source=src,
                                  config_source=str(cfg.config_path or "config.yaml"), profile=profile)


class _Ctx:
    def __init__(self, spec, deploy, assets_dir, suite, limits=None):
        from .config import load_config
        from .policy import load_policy
        from .run import check_policy_rate, effective_contract
        from .suites import get_profile
        limits = dict(limits or {})
        self.profile = get_profile(suite)
        self.cfg = load_config(assets_dir)
        self.policy = load_policy(spec, deploy=deploy)
        self.contract, _ = effective_contract(self.policy.contract, self.profile, None)
        check_policy_rate(self.contract, self.profile)
        self.mrs = limits.pop("mrs", None)
        self.cmd_limits = _command_limits(spec, self.policy, self.cfg, self.profile, limits)
        self._scen, self._models = {}, {}

    def scenario(self, key):
        if key not in self._scen:
            self._scen[key] = build_scenario(key, self.cmd_limits, self.mrs)
        return self._scen[key]

    def model(self, key):
        if key not in self._models:
            from .scenarios import trial_terrain
            from .sim import build_model
            env, trial = self.scenario(key)
            self._models[key] = build_model(
                self.cfg, env, trial.payload, offscreen=(64, 48), profile=self.profile,
                joint_names=self.contract.joint_names, terrain=trial_terrain(env, trial))
        return self._models[key]


_CTX: _Ctx | None = None


def _init_worker(spec, deploy, assets_dir, suite, limits=None):
    global _CTX
    _CTX = _Ctx(spec, deploy, assets_dir, suite, limits)


def _summarise(log, trial: Trial) -> dict:
    a = log.arrays()
    n = len(a["t"])
    if n == 0:
        return dict(success=False, fell=True, term=log.termination, t_end=0.0, tilt_deg=90.0,
                    sat_frac=0.0, limit_hits=0, progress=0.0, bad=11.0)
    fell = log.termination in FELL
    tilt = float(np.degrees(np.abs(a["rpy"][:, :2]).max()))
    meas = a["measure"].astype(bool)
    cmd_vx = a["cmd"][meas, 0] if meas.any() else np.zeros(1)
    if cmd_vx.mean() > 0.1:
        progress = float(np.clip(a["lin_vel_b"][meas, 0].mean() / cmd_vx.mean(), -1.0, 1.5))
    else:
        progress = 1.0
    t_end = float(a["t"][-1])
    ok_term = log.termination in ("timeout", "completed")
    success = bool(ok_term and progress >= PROGRESS_MIN)
    if fell:
        bad = 10.0 + (1.0 - min(t_end / max(trial.duration, 1e-6), 1.0))
    else:
        bad = tilt / 70.0 + (1.0 - min(max(progress, 0.0), 1.0))
    return dict(success=success, fell=bool(fell), term=log.termination, t_end=t_end, tilt_deg=tilt,
                sat_frac=float(np.mean(a["torque_saturated"])), limit_hits=int(sum(log.joint_limit_counts.values())),
                progress=progress, bad=float(bad))


def run_case(scen_key: str, stress, realism, tag: str, seed: int) -> dict:
    """Run one trial of ``scen_key`` with the given Stress / Realism. Uses the worker's context."""
    from .sim import run_trial
    ctx = _CTX
    env, trial = ctx.scenario(scen_key)
    if stress is not None:          # the environment's own stress is kept and combined, never replaced
        trial = replace(trial, stress=compose_stress(trial.stress, stress))
    seed32 = (seed * 7919 + zlib.crc32(f"{scen_key}/{tag}".encode())) & 0x7FFFFFFF
    log = run_trial(ctx.model(scen_key), env, trial, ctx.policy, ctx.contract, rng_seed=seed32,
                    profile=ctx.profile, realism=realism)
    return _summarise(log, trial)


def _task(t):
    scen, stress, realism, tag, seed = t
    return run_case(scen, stress, realism, tag, seed)


class Runner:
    """Runs batches of cases serially (workers <= 1) or in a spawn process pool."""

    def __init__(self, spec, deploy=None, assets_dir=None, suite=None, workers=1, limits=None):
        self.args = (spec, deploy, assets_dir, suite, limits)
        self.workers = max(1, int(workers))
        self.pool = None
        if self.workers > 1:
            self.pool = ProcessPoolExecutor(self.workers, mp_context=mp.get_context("spawn"),
                                            initializer=_init_worker, initargs=self.args)
        else:
            _init_worker(*self.args)

    def map(self, tasks):
        if self.pool is None:
            return [_task(t) for t in tasks]
        return list(self.pool.map(_task, tasks, chunksize=1))

    def close(self):
        if self.pool is not None:
            self.pool.shutdown()


# ----------------------------------------------------------------------
# 1. one-at-a-time sweep
# ----------------------------------------------------------------------
def _rate(rows) -> float:
    return float(np.mean([r["success"] for r in rows])) if rows else float("nan")


def sweep(runner: Runner, scenarios, factors, seeds: int = 1) -> dict:
    tasks, keys = [], []
    for s in scenarios:                                     # nominal
        for k in range(seeds):
            tasks.append((s, None, None, "nominal", k)); keys.append(("nominal", None, s))
    for f in factors:
        for li, val in enumerate(f.levels):
            st, rz = F.apply((None, None), f, val)
            for s in scenarios:
                for k in range(seeds):
                    tasks.append((s, st, rz, f"{f.name}/{li}", k)); keys.append((f.name, li, s))
    res = runner.map(tasks)
    nominal = [r for (n, _, _), r in zip(keys, res) if n == "nominal"]
    nominal_scen = [s for (n, _, s) in keys if n == "nominal"]
    # a scenario counts toward the margins only if the policy passes it with NO factor applied;
    # otherwise a scenario the policy already fails would make every factor look fatal
    ok_scen = {s for s in scenarios
               if _rate([r for r, sc in zip(nominal, nominal_scen) if sc == s]) >= GATES["pass_rate"]}
    out = {"nominal": nominal, "factors": {}, "nominal_scenario_ok": {s: s in ok_scen for s in scenarios},
           "scored_scenarios": sorted(ok_scen)}
    for f in factors:
        levels = []
        for li, val in enumerate(f.levels):
            allrows = [(sc, r) for (n, l, sc), r in zip(keys, res) if n == f.name and l == li]
            rows = [r for sc, r in allrows if sc in ok_scen]
            levels.append({"level": li, "value": val,
                           "success_rate": _rate(rows) if rows else 0.0,
                           "success_rate_all_scenarios": _rate([r for _, r in allrows]),
                           "worst_tilt_deg": max(r["tilt_deg"] for r in rows) if rows else float("nan"),
                           "mean_sat_frac": float(np.mean([r["sat_frac"] for r in rows])) if rows else float("nan"),
                           "limit_hits": int(sum(r["limit_hits"] for r in rows)),
                           "terminations": sorted({r["term"] for r in rows}),
                           "per_scenario": {sc: r["term"] + ("" if r["success"] else " (fail)") for sc, r in allrows}})
        out["factors"][f.name] = {"group": f.group, "unit": f.unit, "source": f.source,
                                  "levels": levels, "margin": margin(levels)}
    out["nominal_rate"] = _rate(nominal)
    return out


def margin(levels, pass_rate: float | None = None) -> dict:
    """Highest consecutive passing level (index, -1 if even level 0 fails)."""
    pr = GATES["pass_rate"] if pass_rate is None else pass_rate
    last = -1
    for lv in levels:
        if lv["success_rate"] >= pr:
            last = lv["level"]
        else:
            break
    return {"passed_levels": last + 1, "of": len(levels),
            "max_value": levels[last]["value"] if last >= 0 else None,
            "beyond_range": last == len(levels) - 1}


# ----------------------------------------------------------------------
# 2./3. combined + adversarial
# ----------------------------------------------------------------------
def _first_primes(n: int) -> list[int]:
    out, k = [], 2
    while len(out) < n:
        if all(k % p for p in out if p * p <= k):
            out.append(k)
        k += 1
    return out




def halton(n: int, dims: int, seed: int = 0) -> np.ndarray:
    """n x dims Halton points with a seeded random shift (Cranley-Patterson)."""
    pts = np.zeros((n, dims))
    primes = _first_primes(dims)          # one prime base per dimension, any number of factors
    for d in range(dims):
        b = primes[d]
        for i in range(n):
            f, x, k = 1.0, 0.0, i + 1
            while k > 0:
                f /= b
                x += f * (k % b)
                k //= b
            pts[i, d] = x
    shift = np.random.default_rng(seed).random(dims)
    return (pts + shift) % 1.0


def _lvl(f, idx: int) -> float:
    return f.levels[min(idx, len(f.levels) - 1)]


def point_to_case(factors, u, severity_idx: int):
    """Map u in [0,1]^k to (Stress, Realism): value = nominal + u * (level[severity] - nominal)."""
    base = (None, None)
    for f, ui in zip(factors, u):
        val = f.nominal + float(ui) * (_lvl(f, severity_idx) - f.nominal)
        base = F.apply(base, f, val)
    return base


def combined(runner: Runner, scenarios, factors, n: int, severity_idx: int = 1, seed: int = 0) -> dict:
    U = halton(n, len(factors), seed)
    tasks = []
    for i, u in enumerate(U):
        st, rz = point_to_case(factors, u, severity_idx)
        for s in scenarios:
            tasks.append((s, st, rz, f"combined/{severity_idx}/{i}", seed))
    res = runner.map(tasks)
    ok = int(sum(r["success"] for r in res))
    lo, hi = wilson(ok, len(res))
    return {"n_points": n, "severity_level": severity_idx, "runs": len(res), "success": ok,
            "success_rate": ok / max(len(res), 1), "ci95": [lo, hi],
            "falls": int(sum(r["fell"] for r in res))}


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return 0.0, 1.0
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def adversarial(runner: Runner, scenarios, factors, budget: int = 24, severity_idx: int = 2,
                seed: int = 0) -> dict:
    """Random search then local refinement for the factor mix with the highest 'badness'."""
    rng = np.random.default_rng(seed + 17)
    k = len(factors)

    def score(us, tag):
        tasks = []
        for j, u in enumerate(us):
            st, rz = point_to_case(factors, u, severity_idx)
            for s in scenarios:
                tasks.append((s, st, rz, f"adv/{tag}/{j}", seed))
        res = runner.map(tasks)
        per = np.array([r["bad"] for r in res]).reshape(len(us), len(scenarios))
        falls = np.array([r["fell"] for r in res]).reshape(len(us), len(scenarios))
        return per.mean(1), falls.any(1)

    n0 = max(4, budget * 2 // 3)
    U0 = rng.random((n0, k))
    s0, f0 = score(U0, "rand")
    best_i = int(np.argmax(s0))
    best_u, best_s, best_f, evals = U0[best_i], float(s0[best_i]), bool(f0[best_i]), n0
    n1 = max(2, budget - n0)
    U1 = np.clip(best_u + rng.normal(0, 0.15, (n1, k)), 0, 1)
    s1, f1 = score(U1, "local")
    evals += n1
    if float(s1.max()) > best_s:
        j = int(np.argmax(s1))
        best_u, best_s, best_f = U1[j], float(s1[j]), bool(f1[j])
    vals = {f.name: round(f.nominal + float(u) * (_lvl(f, severity_idx) - f.nominal), 6)
            for f, u in zip(factors, best_u)}
    top = sorted(zip(factors, best_u), key=lambda p: -p[1])[:5]
    return {"evaluations": evals, "severity_level": severity_idx, "worst_badness": best_s,
            "worst_case_fell": best_f, "worst_case_values": vals,
            "strongest_factors": [f.name for f, _ in top]}


# ----------------------------------------------------------------------
# 4. deploy parity
# ----------------------------------------------------------------------
class _Tap:
    """Wraps a policy and records every observation it sees."""

    def __init__(self, policy):
        self.p, self.obs = policy, []
        self.contract = policy.contract

    def reset(self, *a, **k):
        if hasattr(self.p, "reset"):
            try:
                self.p.reset(*a, **k)
            except TypeError:
                self.p.reset()

    def act(self, obs):
        self.obs.append(np.array(obs, dtype=np.float64))
        return self.p.act(obs)


def parity_check(spec, deploy=None, assets_dir=None, suite=None, reference=None, limits=None) -> dict:
    """Run the exported file on a nominal trial, then replay the recorded observations as
    float32 vs float64, and (optionally) against ``reference`` (e.g. the training checkpoint)."""
    from .policy import load_policy
    from .sim import run_trial
    ctx = _Ctx(spec, deploy, assets_dir, suite, limits)
    env, trial = ctx.scenario("flat_cruise")
    tap = _Tap(ctx.policy)
    run_trial(ctx.model("flat_cruise"), env, trial, tap, ctx.contract, rng_seed=1, profile=ctx.profile)
    pol = load_policy(spec, deploy=deploy)
    a32 = np.array([np.asarray(pol.act(o.astype(np.float32)), dtype=np.float64) for o in tap.obs])
    a64 = np.array([np.asarray(pol.act(o), dtype=np.float64) for o in tap.obs])
    out = {"steps": len(tap.obs), "finite": bool(np.all(np.isfinite(a64))),
           "max_abs_action": float(np.abs(a64).max()),
           "policy_hz": round(1.0 / float(ctx.contract.policy_dt), 3),
           "max_diff_f32_vs_f64": float(np.abs(a32 - a64).max())}
    if reference:
        ref = load_policy(reference, deploy=deploy)
        ar = np.array([np.asarray(ref.act(o), dtype=np.float64) for o in tap.obs])
        out["max_diff_vs_reference"] = float(np.abs(ar - a64).max())
    out["pass"] = bool(out["finite"] and out["max_diff_f32_vs_f64"] <= GATES["parity"]
                       and out.get("max_diff_vs_reference", 0.0) <= 1e-3)
    return out


HISTORY_FILLS = ("current", "standing", "zeros")
START_WINDOW_S = 2.0


def history_start_check(spec, deploy=None, assets_dir=None, suite=None, limits=None) -> dict:
    """F1: start the policy with every history fill an evaluator might use (copies of the first
    frame, standing frames, zeros) and require: no fall and no leg-leg collision in the first 2 s."""
    from .run import effective_contract
    from .scenarios import Segment, Trial
    from .sim import run_trial
    ctx = _Ctx(spec, deploy, assets_dir, suite, limits)
    env, _ = ctx.scenario("flat_cruise")
    model = ctx.model("flat_cruise")
    out = {"window_s": START_WINDOW_S, "fills": {}}
    for fill in HISTORY_FILLS:
        c, _ = effective_contract(ctx.policy.contract, ctx.profile, fill)
        trial = Trial("start", [Segment(START_WINDOW_S, 0.0, 0.0, 0.0, settle=0.5, label="stand")])
        log = run_trial(model, env, trial, ctx.policy, c, rng_seed=1, profile=ctx.profile)
        leg_hit = bool(any(log.leg_collision))
        fell = log.termination in FELL
        out["fills"][fill] = {"fell": bool(fell), "leg_collision": leg_hit, "termination": log.termination,
                              "pass": bool(not fell and not leg_hit)}
    out["declared"] = {"history_init": getattr(ctx.policy.contract, "backfill_first_frame", None)}
    out["pass"] = all(v["pass"] for v in out["fills"].values())
    return out


def layout_check(spec, deploy=None, assets_dir=None, suite=None, limits=None) -> dict:
    """F3: build the history term-major (what the benchmark feeds) and step-major, and compare what the
    policy does with each. The benchmark only supports ``term_major_oldest_first`` (``contract.py``
    rejects any other ``history_layout``), so the check reports how much the policy *cares*: if the two
    layouts give clearly different actions, a layout mismatch on the real robot would change behaviour,
    and ``deploy.yaml`` must declare ``history_layout``."""
    from .contract import OBS_DIMS
    from .policy import load_policy
    from .sim import run_trial
    ctx = _Ctx(spec, deploy, assets_dir, suite, limits)
    env, trial = ctx.scenario("flat_cruise")
    tap = _Tap(ctx.policy)
    run_trial(ctx.model("flat_cruise"), env, trial, tap, ctx.contract, rng_seed=1, profile=ctx.profile)
    c = ctx.contract
    h = int(c.history_size)
    dims = [OBS_DIMS[n] for n in c.obs_order]
    perm = []                                        # step-major index -> term-major index
    starts = np.concatenate([[0], np.cumsum([d * h for d in dims])])
    for f in range(h):
        for ti, d in enumerate(dims):
            perm.extend(range(int(starts[ti]) + f * d, int(starts[ti]) + (f + 1) * d))
    pol = load_policy(spec, deploy=deploy)
    a_tm = np.array([np.asarray(pol.act(o.astype(np.float32)), dtype=np.float64) for o in tap.obs])
    a_sm = np.array([np.asarray(pol.act(o[perm].astype(np.float32)), dtype=np.float64) for o in tap.obs])
    diff = float(np.abs(a_tm - a_sm).max())
    declared = None
    if not deploy:                                  # same lookup the policy loader uses: deploy.yaml next to the file
        from .policy import find_deploy_yaml
        try:
            deploy = find_deploy_yaml(Path(str(spec))) if Path(str(spec)).is_file() else None
        except Exception:                           # noqa: BLE001
            deploy = None
    if deploy:
        try:
            import yaml
            declared = (yaml.safe_load(Path(deploy).read_text(encoding="utf-8")) or {}).get("history_layout")
        except Exception:                           # noqa: BLE001 - report, never fail the benchmark
            declared = None
    sensitive = diff > GATES["parity"]
    return {"layout_used": "term_major_oldest_first", "declared_in_deploy": declared,
            "max_action_diff_other_layout": diff, "layout_sensitive": bool(sensitive),
            "pass": bool(not sensitive or declared == "term_major_oldest_first")}


# ----------------------------------------------------------------------
# 5. gates + report
# ----------------------------------------------------------------------
def evaluate_gates(doc: dict) -> dict:
    sw = doc["sweep"]
    g = {"baseline": {"value": sw["nominal_rate"], "need": GATES["baseline"],
                      "failing_scenarios": [k for k, ok in sw.get("nominal_scenario_ok", {}).items() if not ok],
                      "pass": sw["nominal_rate"] >= GATES["baseline"]}}
    weak = [n for n, f in sw["factors"].items() if f["margin"]["passed_levels"] < GATES["min_margin"]]
    g["margin"] = {"weak_factors": weak, "need_levels": GATES["min_margin"], "pass": not weak}
    if doc.get("combined"):
        c = doc["combined"]
        g["combined"] = {"value": c["success_rate"], "need": GATES["combined"],
                         "pass": c["success_rate"] >= GATES["combined"]}
    if doc.get("parity"):
        g["parity"] = {"value": doc["parity"]["max_diff_f32_vs_f64"], "need": GATES["parity"],
                       "pass": doc["parity"]["pass"]}
    if doc.get("history_start"):
        g["history_start"] = {"fills": {k: v["pass"] for k, v in doc["history_start"]["fills"].items()},
                              "pass": doc["history_start"]["pass"]}
    if doc.get("layout"):
        g["history_layout"] = {"sensitive": doc["layout"]["layout_sensitive"],
                               "declared": doc["layout"]["declared_in_deploy"], "pass": doc["layout"]["pass"]}
    g["overall"] = all(v["pass"] for v in g.values())
    return g


def write_report(doc: dict, out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "bench.json").write_text(json.dumps(doc, indent=2, default=float), encoding="utf-8")
    g = doc["gates"]
    rows = []
    for name, f in sorted(doc["sweep"]["factors"].items(), key=lambda kv: kv[1]["margin"]["passed_levels"]):
        m = f["margin"]
        bar = "".join("&#9632;" if i < m["passed_levels"] else "&#9633;" for i in range(m["of"]))
        mv = "-" if m["max_value"] is None else f'{m["max_value"]:g} {f["unit"]}'
        note = "beyond tested range" if m["beyond_range"] else ""
        rows.append(f"<tr><td>{name}</td><td>{f['group']}</td><td>{bar}</td><td>{mv}</td>"
                    f"<td>{f['source']}</td><td>{note}</td></tr>")
    gate_rows = "".join(
        f"<tr><td>{k}</td><td>{'PASS' if v['pass'] else 'FAIL'}</td><td>{json.dumps({a: b for a, b in v.items() if a != 'pass'}, default=float)}</td></tr>"
        for k, v in g.items() if k != "overall")
    adv = doc.get("adversarial")
    adv_html = ""
    if adv:
        adv_html = (f"<h2>Worst case found</h2><p>fell: {adv['worst_case_fell']}, badness "
                    f"{adv['worst_badness']:.2f}, strongest factors: {', '.join(adv['strongest_factors'])}</p>")
    html = f"""<!doctype html><html><head><meta charset="utf-8"><title>Hardware readiness</title>
<style>body{{font:14px system-ui;margin:24px;max-width:960px}}table{{border-collapse:collapse;width:100%}}
td,th{{border-bottom:1px solid #ccc;padding:4px 8px;text-align:left}}.ok{{color:#0a7a2f}}.bad{{color:#b00020}}</style></head><body>
<h1>Hardware-readiness report</h1>
<p>policy: <code>{doc['policy']}</code> &middot; scenarios: {', '.join(doc['scenarios'])} &middot; seeds: {doc['seeds']}</p>
<h2 class="{'ok' if g['overall'] else 'bad'}">Overall: {'PASS' if g['overall'] else 'NOT READY'}</h2>
<p><b>Ranges are assumed values, not measurements of the robot.</b> A pass here means the policy tolerates the tested
guesses; it is not proof of hardware success.</p>
<h2>Gates</h2><table><tr><th>gate</th><th>result</th><th>detail</th></tr>{gate_rows}</table>
<h2>Margin per factor (weakest first)</h2>
<table><tr><th>factor</th><th>group</th><th>levels passed</th><th>largest tolerated</th><th>range source</th><th></th></tr>{''.join(rows)}</table>
{adv_html}</body></html>"""
    p = out_dir / "report.html"
    p.write_text(html, encoding="utf-8")
    return p


def _checkpoint(doc: dict, out_dir) -> None:
    """Write what is finished so far, so a crash or shutdown cannot lose completed phases."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "bench_partial.json").write_text(json.dumps(doc, indent=2, default=float), encoding="utf-8")


CPU_S_PER_SIM_S = 0.4
"""Rough cost: seconds of CPU per simulated second on a laptop (measured 0.37 with a GPU policy). Policy and machine dependent."""


def plan(scenarios, factors, *, seeds=1, workers=1, n_combined=24, n_adversarial=24,
         max_trials=DEFAULT_MAX_TRIALS, include_dash=False, suite=None, limits=None) -> dict:
    """What a run would do and a rough cost, without loading a policy or running anything."""
    from .suites import get_profile, resolve_command_limits
    keys, notes = expand_scenarios(scenarios, max_trials, include_dash)
    lim = dict(limits or {})
    mrs = lim.pop("mrs", None)
    cmd_limits = resolve_command_limits(None, None, lim, profile=get_profile(suite))
    dur = {}
    for k in keys:
        env, trial = build_scenario(k, cmd_limits, mrs)
        dur[k] = round(float(trial.duration), 1)
    n_levels = sum(len(f.levels) for f in factors)
    sweep_cases = (1 + n_levels) * seeds
    extra_cases = (n_combined + (max(6, n_adversarial) if n_adversarial else 0))
    sim_s = sum(d * (sweep_cases + extra_cases) for d in dur.values())
    cpu_s = sim_s * CPU_S_PER_SIM_S
    return {"scenarios": keys, "durations_s": dur, "notes": notes, "n_factors": len(factors),
            "cases_per_scenario": sweep_cases + extra_cases, "total_cases": (sweep_cases + extra_cases) * len(keys),
            "simulated_s": round(sim_s), "est_cpu_min": round(cpu_s / 60, 1),
            "est_wall_min": round(cpu_s / 60 / max(workers, 1), 1)}


def _names(scenarios) -> list[str]:
    if isinstance(scenarios, str):
        return [n.strip() for n in scenarios.split(",") if n.strip()]
    return list(scenarios)


def _add_graphs(doc, spec, out_dir, deploy, assets_dir, suite, limits, ranges, log) -> None:
    """Draw the ideal-vs-real graphs into report.html. Any problem here is reported and never fails the benchmark."""
    try:
        from . import viz
    except ImportError as e:
        log(f"graphs skipped ({e}); install matplotlib to get them: pip install 'dhav-envsuite[plots]'")
        return
    try:
        viz.generate(doc, spec, Path(out_dir), deploy=deploy, assets_dir=assets_dir, suite=suite, limits=limits,
                     ranges=ranges, log=log)
    except Exception as e:  # the verdict and bench.json are already written
        log(f"graphs failed ({e!r}); report.html was written without them")


def run_benchmark(spec, out_dir, *, scenarios=SCENARIOS_DEFAULT, factor_names=None, seeds=1, workers=1,
                  n_combined=24, n_adversarial=24, ranges=None, reference=None, deploy=None,
                  assets_dir=None, suite=None, quiet=False, max_trials=DEFAULT_MAX_TRIALS,
                  include_dash=False, vx_max=None, vy_max=None, wz_max=None, mrs=None,
                  dry_run=False, graphs=True) -> dict:
    """Run the hardware-readiness benchmark.

    ``scenarios``: preset names (quick, default, core, bench, full), built-in scenarios, any original
    environment id, or ``env_id:trial_name`` (string "a,b" or a list). ``max_trials`` samples
    multi-trial environments (<= 0: all trials). ``vx_max / vy_max / wz_max`` set the full-stick speeds
    for RC-mode environments and ``mrs`` the top speed for dash / turn environments (defaults: the
    policy's deploy.yaml, else the suite defaults). ``dry_run`` returns the plan and runs nothing.
    ``graphs`` (default on) draws the ideal-vs-real graphs into report.html after the run (``envsuite.viz``;
    needs matplotlib, adds roughly one extra trial per factor plus a few combined runs; never fails the benchmark)."""
    facs = F.load_factors(ranges)
    facs = tuple(f for f in facs if f.owner != "todo" and (not factor_names or f.name in factor_names))
    if not facs:
        raise ValueError("no factors selected")
    log = (lambda *a: None) if quiet else (lambda *a: print(*a, flush=True))
    limits = {k: v for k, v in (("vx_max", vx_max), ("vy_max", vy_max), ("wz_max", wz_max), ("mrs", mrs))
              if v is not None}
    p = plan(_names(scenarios), facs, seeds=seeds, workers=workers, n_combined=n_combined,
             n_adversarial=n_adversarial, max_trials=max_trials, include_dash=include_dash,
             suite=suite, limits=limits)
    keys = p["scenarios"]
    if dry_run:
        log(f"DRY RUN: {len(keys)} scenarios x {p['cases_per_scenario']} cases = {p['total_cases']} trials, "
            f"~{p['simulated_s']} s simulated, ~{p['est_wall_min']} min with {workers} worker(s) (rough)")
        for k in keys:
            log(f"  {k:<40s} {p['durations_s'][k]:>6.1f} s")
        for e, n in p["notes"].items():
            log(f"  note: {e}: {n}")
        if graphs:
            log(f"  graphs: about {len(facs) + 4} extra single runs for the ideal-vs-real graphs (pass --no-graphs to skip)")
        return {"plan": p}
    doc = {"policy": str(spec), "scenarios": keys, "scenario_notes": p["notes"], "seeds": seeds,
           "factors_tested": [f.name for f in facs], "ranges_source": str(ranges or "built-in (assumed)"),
           "plan": p, "command_limits_override": limits}
    log(f"{len(keys)} scenarios: {', '.join(keys)}")
    log("parity check ...")
    doc["parity"] = parity_check(spec, deploy, assets_dir, suite, reference, limits)
    log("history-start and layout checks ...")
    doc["history_start"] = history_start_check(spec, deploy, assets_dir, suite, limits)
    doc["layout"] = layout_check(spec, deploy, assets_dir, suite, limits)
    runner = Runner(spec, deploy, assets_dir, suite, workers, limits)
    try:
        log(f"sweep: {len(facs)} factors x levels x {len(keys)} scenarios x {seeds} seeds ...")
        doc["sweep"] = sweep(runner, keys, facs, seeds)
        _checkpoint(doc, out_dir)
        if n_combined:
            log(f"combined: {n_combined} points ...")
            doc["combined"] = combined(runner, keys, facs, n_combined)
            _checkpoint(doc, out_dir)
        if n_adversarial:
            log(f"adversarial: budget {n_adversarial} ...")
            doc["adversarial"] = adversarial(runner, keys, facs, n_adversarial)
    finally:
        runner.close()
    doc["gates"] = evaluate_gates(doc)
    path = write_report(doc, Path(out_dir))
    if graphs:
        _add_graphs(doc, spec, out_dir, deploy, assets_dir, suite, limits, ranges, log)
    log(f"overall: {'PASS' if doc['gates']['overall'] else 'NOT READY'} -> {path}")
    return doc
