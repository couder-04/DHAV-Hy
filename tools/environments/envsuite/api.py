"""Public Python API: ``evaluate`` a policy on the suite and write results.json."""

from __future__ import annotations

import datetime as _dt
import hashlib
import json
import math
import platform as _platform
import sys
import time
import warnings
from pathlib import Path
from typing import Iterable

from . import __version__, normalise_suite, suite_env_ids

SCHEMA_VERSION = 1
MANIFEST_PATH = Path(__file__).resolve().parent / "manifest_v1.json"
"""The suite v1 manifest (kept for compatibility; see ``manifest_path``)."""

# Score weights (documented in README, "Score").
W_TRACK, W_EFF = 0.6, 0.4
FALL_PENALTY = 0.5
# v1.1 dash score. The speed term's reference (the average 100 m speed that
# earns the full term) is per suite: SuiteProfile.dash_ref_speed, 3.5 m/s for
# v1.1 / v1.2 and 5.0 m/s (= the default vx_max) for v1.2.1.
DASH_REF_SPEED = 3.5         # legacy (v1.1 / v1.2) reference; default of dash_score()
W_DASH_SPEED, W_DASH_QUALITY, W_DASH_STOP = 0.6, 0.25, 0.15
DASH_STOP_TAU = 2.0          # s
# v1.1 standing push score
STAND_REC_TAU, STAND_DRIFT_TAU = 1.0, 0.5   # s, m
# v1.1 leg-leg collision penalty: score x (1 - 0.5 * min(1, contact seconds / 1 s))
LEG_COLLISION_PENALTY, LEG_COLLISION_FULL_S = 0.5, 1.0


def list_scenarios(suite: str | None = None) -> list[str]:
    """The scenario names of ``suite`` (default: the latest), in canonical order."""
    return list(suite_env_ids(suite))


def manifest_path(suite: str | None = None) -> Path:
    from .suites import get_profile
    return get_profile(suite).manifest_path


def manifest_sha256(suite: str | None = "v1") -> str:
    """sha256 of the frozen manifest file of ``suite`` (default "v1" for compatibility)."""
    return hashlib.sha256(manifest_path(suite).read_bytes()).hexdigest()


def _commanded_path(env) -> float:
    return sum(s.duration * math.hypot(s.vx, s.vy) for t in env.trials for s in t.schedule)


def _num(x, nd=4):
    return None if x is None else round(float(x), nd)


def scenario_score(m: dict) -> float:
    """0..100. progress x fall factor x (tracking/efficiency blend)."""
    if m["rmse_vx"] is None or m["rmse_vy"] is None or m["rmse_yaw"] is None:
        tracking = 0.0
    else:
        tracking = math.exp(-(m["rmse_vx"] + m["rmse_vy"] + 0.5 * m["rmse_yaw"]))
    efficiency = 0.0 if m["cot"] is None else 1.0 / (1.0 + m["cot"])
    fall_frac = m["falls"] / max(1, m["trials"])
    return 100.0 * m["progress"] * (1.0 - FALL_PENALTY * fall_frac) * (W_TRACK * tracking + W_EFF * efficiency)


def dash_score(m: dict, ref_speed: float = DASH_REF_SPEED) -> float:
    """0..100 for the dash envs (README, "Score"); ``ref_speed`` is the suite's
    ``dash_ref_speed`` (v1.2.1: 5.0 m/s, older suites 3.5)."""
    d = m["dash"]
    crossed = bool(d.get("crossed"))
    completion = 1.0 if crossed else 0.5 * (d.get("progress_frac") or 0.0)
    speed = min(1.0, (d.get("avg_speed_mps") or 0.0) / ref_speed) if crossed else 0.0
    parts = [d.get("rmse_vy"), d.get("rmse_yaw_rate"), d.get("yaw_drift_deg"), d.get("lateral_offset_m")]
    if any(v is None for v in parts):
        quality = 0.0
    else:
        quality = math.exp(-(parts[0] + 0.5 * parts[1] + 2.0 * abs(math.radians(parts[2]))
                             + abs(parts[3]) / 2.5))
    stop = math.exp(-d["stop_time_s"] / DASH_STOP_TAU) if d.get("stopped") else 0.0
    fall_frac = m["falls"] / max(1, m["trials"])
    return 100.0 * completion * (1.0 - FALL_PENALTY * fall_frac) * (
        W_DASH_SPEED * speed + W_DASH_QUALITY * quality + W_DASH_STOP * stop)


def stand_score(m: dict) -> float:
    """0..100 for the standing push env (README, "Score")."""
    st = m["stand"]
    rec = st["recovery_times_s"]
    rec_term = (sum(math.exp(-r / STAND_REC_TAU) if r is not None else 0.0 for r in rec) / len(rec)) if rec else 0.0
    drift = st.get("max_drift_m")
    drift_term = math.exp(-drift / STAND_DRIFT_TAU) if drift is not None else 0.0
    fall_frac = m["falls"] / max(1, m["trials"])
    return 100.0 * m["progress"] * (1.0 - FALL_PENALTY * fall_frac) * (0.5 * rec_term + 0.5 * drift_term)


def _summarise(env, docs: list[dict], leg_penalty: bool = False,
               dash_ref_speed: float = DASH_REF_SPEED) -> dict:
    """Collapse one or more episode docs (same scenario) into the results.json metrics."""
    def mean(vals):
        v = [x for x in vals if x is not None]
        return sum(v) / len(v) if v else None

    per = []
    for d in docs:
        h = d["metrics"]
        if env.score_kind == "dash":
            progress = (h.get("dash") or {}).get("progress_frac") or 0.0
        elif env.score_kind == "stand":
            sched = sum(t.duration for t in env.trials)
            progress = min(1.0, (h.get("episode_length_s") or 0.0) / sched)
        elif env.course_end is not None:
            progress = h.get("course_progress_frac") or 0.0
        else:
            cmd = _commanded_path(env)
            path = sum((t.get("path_length_m") or 0.0) for t in d["trials"])
            progress = min(1.0, max(0.0, path / cmd)) if cmd > 0 else 1.0
        per.append({
            "falls": h["falls"], "trials": h["trials"], "progress": progress,
            "mean_vx": h.get("forward_speed_mps"), "rmse_vx": h.get("rmse_vx"),
            "rmse_vy": h.get("rmse_vy"), "rmse_yaw": h.get("rmse_yaw_rate"), "cot": h.get("cot"),
            "duration_s": h.get("episode_length_s"), "max_vx": h.get("max_forward_speed_mps"),
            "max_stable_vx": h.get("max_stable_speed_mps"), "completed": h.get("completed"),
            "termination": h.get("termination_reason"),
            "leg_collision_s": h.get("leg_collision_s") or 0.0,
            "leg_collision_steps": h.get("leg_collision_steps") or 0,
            "dash": h.get("dash"), "max_drift": h.get("max_drift_m"),
            "pushes": [p for t in d["trials"] for p in t.get("pushes", [])],
            "torque_ok": h.get("torque_within_limits", True),
        })
    m = {
        "fell": any(p["falls"] > 0 for p in per),
        "falls": sum(p["falls"] for p in per),
        "trials": sum(p["trials"] for p in per),
        "episodes": len(per),
        "mean_vx": _num(mean(p["mean_vx"] for p in per)),
        "rmse_vx": _num(mean(p["rmse_vx"] for p in per)),
        "rmse_vy": _num(mean(p["rmse_vy"] for p in per)),
        "rmse_yaw": _num(mean(p["rmse_yaw"] for p in per)),
        "cot": _num(mean(p["cot"] for p in per)),
        "progress": _num(mean(p["progress"] for p in per)),
        "duration_s": _num(mean(p["duration_s"] for p in per), 3),
        "max_vx": _num(max((p["max_vx"] for p in per if p["max_vx"] is not None), default=None)),
        "termination_reason": per[0]["termination"],
    }
    if env.course_end is not None:
        m["completed"] = all(bool(p["completed"]) for p in per)
    if any(p["max_stable_vx"] is not None for p in per):
        m["max_stable_vx"] = _num(mean(p["max_stable_vx"] for p in per))
    m["leg_collision_steps"] = sum(p["leg_collision_steps"] for p in per)
    m["leg_collision_s"] = _num(mean(p["leg_collision_s"] for p in per), 3)
    m["torque_within_limits"] = all(p["torque_ok"] for p in per)
    if env.score_kind == "dash":
        m["dash"] = _dash_summary([p["dash"] or {} for p in per])
        # every seed's own outcome: the mean above is None as soon as one seed does not cross, and speed scoring needs the others
        m["dash"]["seeds"] = [{"crossed": bool((p["dash"] or {}).get("crossed")) and not p["falls"],
                               "time_to_distance_s": (p["dash"] or {}).get("time_to_distance_s")} for p in per]
        base = dash_score(m, dash_ref_speed)
    elif env.score_kind == "stand":
        recs = [p.get("recovery_time_s") for q in per for p in q["pushes"] if p.get("applied")]
        m["stand"] = {"pushes_applied": len(recs),
                      "pushes_recovered": sum(r is not None for r in recs),
                      "recovery_times_s": recs,
                      "mean_recovery_time_s": _num(mean(recs), 3),
                      "max_drift_m": _num(mean(p["max_drift"] for p in per), 3)}
        base = stand_score(m)
    else:
        base = scenario_score(m)
    if leg_penalty:
        frac = min(1.0, (m["leg_collision_s"] or 0.0) / LEG_COLLISION_FULL_S)
        base *= 1.0 - LEG_COLLISION_PENALTY * frac
    m["score"] = round(base, 3)
    return m


def _dash_summary(ds: list[dict]) -> dict:
    """Mean over episodes of the numeric dash metrics; flags are all/any."""
    if len(ds) == 1:
        return dict(ds[0])
    out: dict = {}
    for k in ds[0]:
        vals = [d.get(k) for d in ds]
        if all(isinstance(v, bool) for v in vals):
            out[k] = all(vals) if k in ("crossed", "stopped", "stop_commanded") else any(vals)
        elif all(isinstance(v, (int, float)) or v is None for v in vals):
            v = [x for x in vals if x is not None]
            out[k] = _num(sum(v) / len(v)) if v and len(v) == len(vals) else None
        else:
            out[k] = vals[0]
    return out


def _platform_info() -> dict:
    import mujoco
    import numpy
    return {"system": _platform.system(), "release": _platform.release(), "machine": _platform.machine(),
            "python": sys.version.split()[0], "mujoco": mujoco.__version__, "numpy": numpy.__version__}


def evaluate(policy, scenarios: Iterable[str] | None = None, out_dir="results", seed: int = 0,
             video: bool = True, episodes: int | None = None, *, assets_dir=None, quiet: bool = True,
             suite: str | None = None, history_init: str | None = None, deploy=None,
             vx_max: float | None = None, vy_max: float | None = None,
             wz_max: float | None = None, workers: int = 1, step_logs: bool = True,
             plots: str = "first", video_scenarios: Iterable[str] | None = None,
             deadline_s: float | None = None, farm: str | None = None) -> dict:
    """Evaluate ``policy`` and write ``out_dir/results.json`` (+ ``videos/<scenario>.mp4``).

    ``policy`` is an object with ``act(obs)`` (and optional ``reset()``) or anything
    accepted by ``envsuite.load_policy`` (path or spec string). ``suite`` is
    one of ``envsuite.SUITES`` (default: the latest, "v1.2.2"); ``scenarios`` defaults to every scenario of the
    suite. Each scenario is run ``episodes`` times with seeds ``seed, seed+1,
    ...``; the video is recorded for the first episode only.

    v1.1 options: ``history_init`` ("standing", "current", "zeros" or "deploy";
    default: the suite's, "standing" for v1.2.1 and "current" for v1.1 / v1.2),
    ``deploy`` (explicit deploy.yaml for the policy) and ``vx_max`` /
    ``vy_max`` / ``wz_max`` (the full-stick command for RC scenarios; default
    from the policy's deploy.yaml, then config.yaml ``commands:``, then the
    suite defaults: vx_max 5.0 for v1.2.1, 3.0 before; vy_max 0.5, wz_max 1.0).
    Returns the results dict.

    v1.2 options: ``episodes`` defaults to the suite's seed count (3 for v1.2,
    1 before); ``workers`` runs (scenario, seed) jobs in that many processes
    (policies given as a path / spec string only); ``step_logs`` writes
    ``logs/<scenario>_s<seed>.npz``; ``plots`` ("first", "all" or "none")
    draws the standard plots into ``plots/``. v1.2 results add the
    ``selection`` block (benchmark section 5 order, domain subscores, raw
    metrics, simple sum) and ``results.csv`` / ``scenarios.csv``.

    Speed / robustness options: ``video_scenarios`` limits the videos to those
    scenarios (default None: every scenario when ``video`` is on); rendering is
    most of the wall time on a CPU-only machine and never changes a score.
    ``deadline_s`` is a wall-clock budget in seconds: once it is used up no new
    (scenario, seed) job starts, scenarios that did not finish every episode are
    left out, ``aggregate.complete_suite`` is False and ``res["incomplete"]``
    says why. With ``workers > 1`` a crashed worker pool is not fatal: the jobs
    it did not finish run again in this process. Scores do not depend on
    ``workers`` or on which scenarios are filmed.

    ``farm`` runs a farm's environments under its physics rules, and adds a ``farm``
    block with its release, scoring file and score. It replaces ``suite``.
    """
    from .config import load_config
    from .policy import find_deploy_yaml, load_policy, policy_sha256
    from .render import probe_rendering
    from .run import evaluate_env
    from .suites import get_profile, history_init_choice, resolve_command_limits

    farm_spec = None
    if farm is not None:
        from .farms import load_farm
        farm_spec = load_farm(farm)
        suite = farm_spec.suite
    suite = normalise_suite(suite)
    profile = get_profile(suite)
    ids = list(farm_spec.envs) if farm_spec else list(profile.env_ids)
    names = ids if scenarios is None else [s.strip() for s in
                                           (scenarios.split(",") if isinstance(scenarios, str) else scenarios)
                                           if s and s.strip()]
    bad = [s for s in names if s not in ids]
    if bad or not names:
        raise ValueError(f"unknown scenario(s) {bad} for suite {suite}; choose from {ids}")
    if episodes is None:
        episodes = profile.default_episodes
    if episodes < 1:
        raise ValueError("episodes must be >= 1")
    v12 = profile.v12_rules
    if workers > 1 and not isinstance(policy, (str, Path)):
        warnings.warn("workers > 1 needs a policy path or spec string; running in one process",
                      RuntimeWarning)
        workers = 1

    cfg = load_config(assets_dir)
    if isinstance(policy, (str, Path)):
        pol_info = {"path": str(policy), "sha256": policy_sha256(policy)}
        pol = load_policy(policy, deploy=deploy, seed=seed)
    else:
        pol = load_policy(policy, deploy=deploy, seed=seed)
        src = getattr(policy, "path", None) or getattr(sys.modules.get(type(policy).__module__), "__file__", None)
        pol_info = {"path": str(src) if src else type(policy).__name__,
                    "sha256": policy_sha256(src) if src else None}

    # RC command limits: explicit > policy deploy.yaml > config.yaml > default
    deploy_raw, deploy_src = getattr(pol.contract, "deploy_raw", None), str(pol.contract.source)
    if deploy_raw is None and isinstance(policy, (str, Path)) and Path(str(policy)).is_file():
        dy = find_deploy_yaml(Path(str(policy)))
        if dy is not None:
            import yaml
            deploy_raw, deploy_src = yaml.safe_load(dy.read_text(encoding="utf-8")) or {}, str(dy)
    cmd_limits = resolve_command_limits(
        deploy_raw, cfg.commands, {"vx_max": vx_max, "vy_max": vy_max, "wz_max": wz_max},
        deploy_source=deploy_src, config_source=str(cfg.config_path or "config.yaml"), profile=profile)
    hist = history_init_choice(history_init or cfg.history_init, profile)

    t_start = time.monotonic()
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    if video_scenarios is not None:
        vset = {s.strip() for s in (video_scenarios.split(",") if isinstance(video_scenarios, str)
                                     else video_scenarios) if s and s.strip()}
        unknown = sorted(vset - set(ids))
        if unknown:
            raise ValueError(f"unknown video scenario(s) {unknown} for suite {suite}; choose from {ids}")
    else:
        vset = set(names)
    if video and not (vset & set(names)):
        video = False  # nothing to film: skip the GL probe too
    if video:
        ok, msg = probe_rendering()
        if not ok:
            warnings.warn(f"offscreen rendering unavailable, continuing without video ({msg})", RuntimeWarning)
            video = False

    from .scenarios import get_env
    vid_cfg = dict(cfg.video)
    results_s, videos = {}, {}
    docs_by: dict[str, list] = {}
    mrs_info: dict = {}

    skipped: list[str] = []  # (scenario, seed) jobs not run because of ``deadline_s``

    def out_of_time() -> bool:
        return deadline_s is not None and time.monotonic() - t_start >= float(deadline_s)

    def job(name, k, mrs):
        first = k == 0
        film = video and first and name in vset
        vpath = out / "videos" / f"{name}.mp4"
        kw = dict(video=film, vpath=vpath if film else None,
                  mpath=(out / "details" / f"{name}.json") if first else
                  ((out / "details" / f"{name}_s{seed + k}.json") if v12 else None),
                  lpath=(out / "logs" / f"{name}_s{seed + k}.npz") if (v12 and step_logs) else None,
                  seed=seed + k, mrs=mrs)
        return name, k, kw

    def run_serial(jobs):
        for n, k, kw in jobs:
            if out_of_time():
                skipped.append(f"{n}_s{seed + k}")
                continue
            docs_by.setdefault(n, {})[k] = evaluate_env(
                n, pol, cfg, None, kw["video"], vid_cfg, kw["seed"], quiet=quiet,
                video_path=kw["vpath"], metrics_path=kw["mpath"], suite=suite,
                cmd_limits=cmd_limits, history_init=hist, mrs=kw["mrs"], step_log_path=kw["lpath"])

    def run_jobs(jobs):
        if not (workers > 1 and len(jobs) > 1):
            return run_serial(jobs)
        import multiprocessing as mp
        from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
        from concurrent.futures.process import BrokenProcessPool
        spec = dict(policy=str(policy), deploy=None if deploy is None else str(deploy),
                    assets_dir=None if assets_dir is None else str(assets_dir), suite=suite,
                    cmd_limits=cmd_limits, hist=hist, vid_cfg=vid_cfg, quiet=quiet, seed=seed)
        # filmed jobs are the slowest: start them first so they do not end up last
        order = sorted(jobs, key=lambda j: not j[2]["video"])
        todo, broken = list(order), None
        ex = ProcessPoolExecutor(max_workers=min(workers, len(jobs)), mp_context=mp.get_context("spawn"))
        running: dict = {}
        try:
            while todo or running:
                while todo and len(running) < workers and not out_of_time():
                    n, k, kw = todo.pop(0)
                    running[ex.submit(_worker, spec, n, k, kw)] = (n, k, kw)
                if not running:
                    break  # out of time: what is left in ``todo`` is skipped
                tmo = None if deadline_s is None else max(1.0, float(deadline_s) - (time.monotonic() - t_start))
                fin, _ = wait(list(running), timeout=tmo, return_when=FIRST_COMPLETED)
                if not fin and out_of_time():
                    break  # jobs still running at the deadline are abandoned below
                for f in fin:
                    n, k, kw = running.pop(f)
                    try:
                        docs_by.setdefault(n, {})[k] = f.result()
                    except BrokenProcessPool as e:
                        broken = e
                        todo.insert(0, (n, k, kw))
                if broken is not None:
                    todo = [j for j in running.values()] + todo
                    running.clear()
                    break
        finally:
            ex.shutdown(wait=broken is None and not running, cancel_futures=True)
            if running:  # deadline hit with jobs in flight: stop the workers now
                for p in list((getattr(ex, "_processes", None) or {}).values()):
                    p.terminate()
        for n, k, _ in (running.values() if running else []):
            skipped.append(f"{n}_s{seed + k}")
        if broken is not None:
            warnings.warn(f"evaluation worker pool crashed ({broken}); running the {len(todo)} remaining "
                          f"job(s) in this process", RuntimeWarning)
            run_serial(todo)
        else:
            skipped.extend(f"{n}_s{seed + k}" for n, k, _ in todo)

    later = [n for n in names if get_env(n).command_mode == "mrs"]
    first_ph = [n for n in names if n not in later]
    run_jobs([job(n, k, None) for n in first_ph for k in range(episodes)])
    if later and out_of_time():
        skipped.extend(f"{n}_s{seed + k}" for n in later for k in range(episodes))
    elif later:
        from .selection import by_trial, mrs_from
        pts = {n: [[t["v12"] for t in docs_by[n][k]["trials"]] for k in sorted(docs_by[n])] for n in docs_by}
        mi = mrs_from(by_trial(pts))
        mrs = mi["mrs_mps"]
        if mrs is None or mrs <= 0:
            mrs_info = {"mrs_mps": cmd_limits.vx_max, "source": "fallback: vx_max (" + mi["source"] + ")",
                        "fallback": True}
            mrs = cmd_limits.vx_max
        else:
            mrs_info = {"mrs_mps": mrs, "source": mi["source"], "fallback": False}
        run_jobs([job(n, k, mrs) for n in later for k in range(episodes)])
    done_names = [n for n in names if len(docs_by.get(n, {})) == episodes]
    incomplete = None
    if len(done_names) != len(names):
        incomplete = {"reason": f"deadline_s={deadline_s} reached after "
                                f"{round(time.monotonic() - t_start, 1)} s",
                      "skipped_scenarios": [n for n in names if n not in done_names],
                      "skipped_jobs": sorted(set(skipped))}
        for n in names:
            if n not in done_names:
                docs_by.pop(n, None)
        warnings.warn(f"evaluation incomplete: {incomplete['reason']}; left out "
                      f"{incomplete['skipped_scenarios']}", RuntimeWarning)
    for name in done_names:
        env = get_env(name)
        docs = [docs_by[name][k] for k in range(episodes)]
        if video and name in vset:
            videos[name] = f"videos/{name}.mp4"
        results_s[name] = _summarise(env, docs, leg_penalty=profile.leg_collision_penalty,
                                     dash_ref_speed=profile.dash_ref_speed)
        if not quiet:
            m = results_s[name]
            print(f"[{name}] score={m['score']:.1f} fell={m['fell']} progress={m['progress']} "
                  f"vx={m['mean_vx']} rmse_vx={m['rmse_vx']} cot={m['cot']}", flush=True)

    # unscored scenarios (v1.2.1 stress_stairs / stress_drop) never enter the aggregate
    from . import UNSCORED_ENV_IDS
    scored = {n: m for n, m in results_s.items() if n not in UNSCORED_ENV_IDS}
    for n in results_s:
        if n in UNSCORED_ENV_IDS:
            results_s[n]["unscored"] = True

    def mean_of(key):
        v = [m[key] for m in scored.values() if m[key] is not None]
        return round(sum(v) / len(v), 4) if v else None

    res = {
        "schema_version": SCHEMA_VERSION,
        "suite_version": suite,
        "envsuite_version": __version__,
        "manifest_sha256": manifest_sha256(suite),
        "seed": seed,
        "episodes": episodes,
        "created_utc": _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "platform": _platform_info(),
        "policy": pol_info,
        "scenarios": results_s,
        "aggregate": {
            "score": round(sum(m["score"] for m in scored.values()) / len(scored), 3) if scored else None,
            "falls": sum(m["falls"] for m in scored.values()),
            "mean_rmse_vx": mean_of("rmse_vx"),
            "mean_cot": mean_of("cot"),
            "scenarios_run": len(scored),
            "complete_suite": ([n for n in done_names if n not in UNSCORED_ENV_IDS]
                               == [i for i in ids if i not in UNSCORED_ENV_IDS]),
        },
        "videos": videos,
    }
    if suite != "v1":
        c = pol.contract
        res["suite_config"] = {
            "command_limits": cmd_limits.to_dict(),
            "history_init": hist,
            "policy_hz": round(1.0 / float(c.policy_dt), 6),
            "hw_torque_nm": list(profile.hw_torque_nm or ()),
            "hw_velocity_rads": list(profile.hw_velocity_rads or ()),
            "friction_priority": profile.friction_priority,
        }
        res["aggregate"]["leg_collision_steps"] = sum(m["leg_collision_steps"] for m in scored.values())
        if len(scored) != len(results_s):
            res["aggregate"]["unscored_run"] = [n for n in done_names if n in UNSCORED_ENV_IDS]
    if incomplete is not None:
        res["incomplete"] = incomplete
    if v12:
        res["episodes"] = episodes
        res["seeds"] = [seed + k for k in range(episodes)]
        res["timing"] = {"workers": workers,
                         "sim_wall_s": round(sum(d["wall_time_s"] for v in docs_by.values() for d in v.values()), 2)}
        _v12_block(res, docs_by, done_names, cmd_limits, pol, mrs_info, out, step_logs, plots)
    if farm_spec is not None:
        res["farm"] = farm_block(farm_spec, res)
    (out / "results.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    if v12:
        write_csv(res, out)
    return res


def _worker(spec, name, k, kw):
    """Process-pool entry (spawn): reload config and policy, run one scenario seed."""
    from .config import load_config
    from .policy import load_policy
    from .run import evaluate_env
    cfg = load_config(spec["assets_dir"])
    # same policy seed as the serial path (the base seed), so workers never change a score
    pol = load_policy(spec["policy"], deploy=spec["deploy"], seed=spec.get("seed", kw["seed"]))
    return evaluate_env(name, pol, cfg, None, kw["video"], spec["vid_cfg"], kw["seed"], quiet=spec["quiet"],
                        video_path=kw["vpath"], metrics_path=kw["mpath"], suite=spec["suite"],
                        cmd_limits=spec["cmd_limits"], history_init=spec["hist"], mrs=kw["mrs"],
                        step_log_path=kw["lpath"])


def second_sim_check(pol) -> dict:
    """Second-simulator replay is a documented stub: only the interface is checked
    (16 actions, 50 Hz policy, observation size matches the contract)."""
    c = pol.contract
    ok = len(c.action_joint_order) == 16 and abs(float(c.policy_dt) - 0.02) < 1e-9
    try:
        import numpy as np
        a = np.asarray(pol.act(np.zeros(c.num_obs, dtype=np.float32)))
        ok = ok and a.shape == (16,) and bool(np.all(np.isfinite(a)))
        if hasattr(pol, "reset"):
            pol.reset()
    except Exception:  # noqa: BLE001
        ok = False
    return {"status": "stub", "engine": None, "interface_check": "pass" if ok else "fail",
            "note": "no second simulator is bundled; replay the exported policy there before the hidden-sim round"}


def farm_block(farm, res: dict) -> dict:
    """Which farm, release and scoring produced these results, and the score they give."""
    from .scoring_md import parse_scoring
    got = parse_scoring(farm.scoring_path).score(res)
    return {"name": farm.name, "release": farm.release, "scoring": farm.scoring_path.name, "score": got.value,
            "lower_is_better": farm.lower_is_better,
            "parts": {k: v for k, v in got.parts.items() if isinstance(v, (int, float, list))},
            "missing": got.missing, "note": got.note}


def _v12_block(res, docs_by, names, cmd_limits, pol, mrs_info, out, step_logs, plots) -> None:
    from .selection import selection
    pts = {n: [[t["v12"] for t in docs_by[n][k]["trials"]] for k in sorted(docs_by[n])] for n in names}
    scen_scores = {n: res["scenarios"][n]["score"] for n in names}
    for n in names:
        res["scenarios"][n]["points"] = pts[n]
    sel = selection(pts, cmd_limits.to_dict(), second_sim_check(pol), scenario_scores=scen_scores,
                    legacy=res["scenarios"])
    if mrs_info:
        sel["mrs_used_for_dash_and_turn"] = mrs_info
    res["selection"] = sel
    res["aggregate"]["simple_sum"] = sel["simple_sum"]
    res["aggregate"]["domains"] = sel["domains"]["scores"]
    if step_logs:
        res["step_logs"] = {n: [f"logs/{n}_s{res['seeds'][k]}.npz" for k in sorted(docs_by[n])] for n in names}
    if plots and plots != "none":
        try:
            from .plots import plot_run
            res["plots"] = plot_run(out, res, which=plots)
        except ImportError as e:
            warnings.warn(f"plots skipped ({e}); install envsuite[plots]", RuntimeWarning)


def write_csv(res: dict, out: Path) -> None:
    """results.csv (one summary row) and scenarios.csv (one row per scenario point)."""
    import csv

    from .selection import flat_row
    row = flat_row(res)
    with open(out / "results.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(row))
        w.writeheader()
        w.writerow(row)
    keys = ["scenario", "seed", "trial", "axis", "value", "inside_training_range", "survival",
            "mean_vx_mps", "rmse_vx", "rmse_vy", "rmse_wz", "peak_vx_mps", "cot", "peak_tilt_deg",
            "sat95_share", "sat80_max_run_s", "self_collision_s", "yaw_drift_deg", "lateral_drift_m",
            "energy_j", "mass_kg", "termination_reason"]
    rows = []
    for n, m in res["scenarios"].items():
        for seed_i, tl in enumerate(m.get("points") or []):
            for p in tl:
                meta = p.get("meta") or {}
                rows.append({"scenario": n, "seed": res["seeds"][seed_i], "trial": p["trial"],
                             "axis": meta.get("axis"), "value": meta.get("value"),
                             "inside_training_range": meta.get("inside_training_range"),
                             **{k: p.get(k) for k in keys[6:]}})
    with open(out / "scenarios.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
