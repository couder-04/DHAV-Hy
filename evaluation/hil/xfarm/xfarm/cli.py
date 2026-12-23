"""xfarm command line. Run ``xfarm <command> -h`` for details."""

from __future__ import annotations

import argparse
import getpass
import json
import sys
from pathlib import Path

from . import __version__
from .config import load_config


def _table(rows: list[dict], cols: list[str]) -> str:
    if not rows:
        return "(none)"
    w = {c: max(len(c), *(len(str(r.get(c, ""))) for r in rows)) for c in cols}
    head = "  ".join(c.ljust(w[c]) for c in cols)
    return "\n".join([head, "  ".join("-" * w[c] for c in cols),
                      *("  ".join(str(r.get(c, "")).ljust(w[c]) for c in cols) for r in rows)])


def cmd_new(cfg, a):
    from .experiment import scaffold
    d = scaffold(cfg, a.name, from_exp=a.from_exp, force=a.force)
    print(f"created {d.relative_to(cfg.root)}/ (fill in train_card.yaml, edit config.yaml, policy.py; "
          f"then `xfarm card {a.name}`)")


def _card_errors(cfg, name):
    from .experiment import exp_dir
    from .intake import validate_card
    return validate_card(exp_dir(cfg, name))


def _require_card(cfg, name):
    errors = _card_errors(cfg, name)
    if errors:
        raise SystemExit(f"{name}: train_card.yaml is not ready, so training will not start:\n  " + "\n  ".join(errors))


def cmd_card(cfg, a):
    errors = _card_errors(cfg, a.name)
    if errors:
        print("Not ready:\n  " + "\n  ".join(errors))
        return 1
    print(f"{a.name}: train_card.yaml is complete.")
    return 0


def cmd_terrains(cfg, a):
    """The terrains an experiment trains on, and how many bots each gets."""
    from mjlab.tasks.registry import load_env_cfg
    from .experiment import exp_dir, load
    from .intake import apply_bot_distribution, apply_card, load_card, terrain_table
    from .terrain_set import apply_terrain_set
    from .train import register_task
    exp, _ = load(cfg, a.name)
    exp = apply_card(exp, load_card(exp_dir(cfg, a.name)))
    env_cfg = load_env_cfg((exp.get("task") or {}).get("task_id") or register_task(cfg))
    env_cfg.scene.num_envs = int(exp["task"]["num_envs"])
    apply_terrain_set(env_cfg, exp)
    apply_bot_distribution(env_cfg, exp)
    for name, bots in terrain_table(env_cfg):
        print(f"{name:28s} {bots:6d} bots")
    return 0


def cmd_plots(cfg, a):
    from .intake import finish_run
    r = finish_run(a.run)
    print(f"graphs: {', '.join(r['plots']) or 'none'}" + (f" ({r['note']})" if r.get("note") else ""))
    print(f"flat curves: {', '.join(f['metric'] for f in r['flags']) or 'none'}")
    return 0


def cmd_smoke(cfg, a):
    from .smoke import smoke
    r = smoke(cfg, a.name, iterations=a.iterations, scenarios=a.scenarios.split(",") if a.scenarios else None,
              device=a.device)
    t, ag = r.get("train") or {}, r.get("aggregate") or {}
    print(json.dumps({"status": r["status"], "iterations": t.get("iterations"), "train_s": t.get("train_seconds"),
                      "obs_dim": t.get("obs_dim"), "onnx": t.get("onnx"), "score": ag.get("score"),
                      "falls": ag.get("falls"), "wall_s": r.get("smoke_wall_s"), "out": r["out_dir"],
                      "error": r.get("error")}, indent=2))
    return 0 if r["status"] == "done" else 1


def local_train_job(cfg, name: str, profile: str = "default", force: bool = False,
                    budget_h: float | None = None, specs: dict | None = None, jid: str | None = None) -> dict:
    """Job record for training on this machine, after the spec gate (Linux + CUDA GPU).

    The gate may scale ``task.num_envs`` to the GPU's VRAM; the verdict is stored in the job
    (and so in ``job_result.json``). Raises RuntimeError when the machine can't train (and not ``force``).
    """
    from .experiment import apply_profile, load
    from .queue import new_job_id
    from .specs import gate
    exp, files = load(cfg, name)
    eff = apply_profile(exp, profile)
    n = int(eff["task"]["num_envs"])
    v = gate("train", force=force, num_envs=n, specs=specs, disk_path=cfg.runs_dir)
    from . import gitutil
    job = {"id": jid or new_job_id(name), "experiment": name, "target": "local", "profile": profile,
           "commit": gitutil.head_commit(cfg.root), "files": files, "budget_h": float(budget_h if budget_h is not None else eff["budget"]["gpu_hours"]),
           "local_specs": {k: v.get(k) for k in ("ok", "forced", "reasons", "warnings", "vram_gb", "num_envs")}}
    job["local_specs"]["gpus"] = v["specs"].get("gpus")
    job["local_specs"]["os"] = v["specs"].get("os")
    if v.get("num_envs") and v["num_envs"] != n:
        job["num_envs"] = v["num_envs"]
    return job


def cmd_train(cfg, a):
    import os
    import time
    from .experiment import exp_dir
    from .intake import finish_run, load_card, run_entry, write_docs
    from .runjob import execute
    _require_card(cfg, a.name)
    card = load_card(exp_dir(cfg, a.name))
    if card.get("entry"):       # the person's own training script, whatever its structure
        out = cfg.runs_dir / a.name / time.strftime("%Y%m%d-%H%M%S")
        write_docs(exp_dir(cfg, a.name), out)
        rc = run_entry(exp_dir(cfg, a.name), out, card)
        finish_run(out)
        print(f"run folder: {out}")
        return rc
    job = local_train_job(cfg, a.name, a.profile, force=a.force, budget_h=a.budget_h)
    if not os.environ.get("XFARM_SESSION_DEADLINE"):  # same budget rule as a remote session
        os.environ["XFARM_SESSION_DEADLINE"] = str(time.time() + job["budget_h"] * 3600)
    from .runjob import train_mode
    job["mode"] = train_mode(cfg)
    out = cfg.runs_dir / a.name / job["id"]
    r = execute(cfg, job, out, device=a.device, skip_eval=a.no_eval, isolate=True)
    if job["mode"] == "split" and r["status"] == "done" and not a.no_eval:
        # the training child has exited (os._exit, no env.close); score here, in a fresh process state
        from .evaljob import eval_settings, evaluate_in_place
        print("[xfarm] training done; evaluating the exported policy", flush=True)
        evaluate_in_place(cfg, out, r, eval_settings(job["files"], a.profile), cfg["envsuite"].get("suite_version"),
                          a.profile)
        (out / "job_result.json").write_text(json.dumps(r, indent=2), encoding="utf-8")
    write_docs(exp_dir(cfg, a.name), out)
    finish_run(out)
    print(json.dumps({k: r.get(k) for k in ("status", "aggregate", "wall_s", "error")}, indent=2))
    print(f"run folder: {cfg.runs_dir / a.name / job['id']} (xfarm fetch/publish/render work on it)")
    return 0 if r["status"] == "done" else 1


def cmd_specs(cfg, a):
    from .specs import report
    n = None
    if a.exp:
        from .experiment import apply_profile, load
        n = int(apply_profile(load(cfg, a.exp)[0], a.profile)["task"]["num_envs"])
    return report(as_json=a.json, num_envs=n)


def _eval_overrides(a) -> dict:
    o = {"scenarios": a.scenarios.split(",") if a.scenarios else None,
         "seed": a.seed or None, "episodes": a.episodes,
         "workers": None if a.workers in (None, "", "auto") else int(a.workers),
         "timeout_min": a.time_limit_min, "suite": a.suite}
    if a.video or a.video_all:
        o["video"] = True
        o["video_scenarios"] = "all" if a.video_all else "dash"
    return o


def cmd_eval_queue(cfg, a) -> int:
    """``xfarm eval <job-id | run | final.pt> [--target kaggle|colab]``: queue a ``kind: eval`` job."""
    from .evaljob import EvalJobError, make_eval_job, resolve_source
    from .jobs import code_warnings
    from .queue import QueueStore
    store = QueueStore.from_config(cfg)
    try:
        src = resolve_source(cfg, a.policy, store)
        if a.local or a.target == "local":
            if src.get("run_dir") is None:
                raise EvalJobError("nothing to evaluate here")
            a.policy, a.target = str(src["run_dir"]), None
            return cmd_eval(cfg, a)
        target = a.target or (src.get("parent") or {}).get("target") or "kaggle"
        if target == "local":
            a.policy, a.target = str(src["run_dir"]), None
            return cmd_eval(cfg, a)
        job = make_eval_job(cfg, src, target, _eval_overrides(a), experiment=a.experiment)
    except EvalJobError as e:
        raise SystemExit(f"xfarm eval: {e}")
    for w in code_warnings(cfg):
        print(f"[warn] {w}")
    what = job["parent"] or a.policy
    if a.dry_run:
        print(f"dry run: {job['id']} evaluates {what} (suite {job['eval']['suite']}) on {target}, "
              f"results -> runs/{job['eval']['run']}; queued nothing")
        return 0
    job = store.submit(job, by=cfg.worker_name)
    if job.get("parent"):
        try:
            store.update(job["parent"], cfg.worker_name, owner_check=False, note=f"eval queued: {job['id']}",
                         eval_job=job["id"])
        except Exception:  # noqa: BLE001 - a run folder without a queue record
            pass
    print(f"queued {job['id']} (eval of {what} on {target}, budget {job['budget_h']}h). A worker runs it, then "
          f"merges the scores into runs/{job['eval']['run']}.")
    return 0


def cmd_eval(cfg, a):
    from .evaluate import record_eval, run_dir_of, run_eval, summary_line
    from .specs import gate
    if getattr(a, "target", None) not in (None, "local") or not Path(a.policy).exists():
        return cmd_eval_queue(cfg, a)
    run = run_dir_of(Path(a.policy))
    out = Path(a.out) if a.out else (run / "eval" if run else Path("results"))
    v = gate("eval", force=a.force, disk_path=out)
    workers = a.workers
    if workers in (None, "", "auto"):
        from .evaluate import resolve_workers
        workers = min(resolve_workers("auto"), v["workers"])
    else:
        workers = min(max(1, int(workers)), v["workers"])
    video = bool(getattr(a, "video", False)) and not a.no_video
    if (a.episodes is not None and a.episodes < 3) or a.seed != 0:
        print("[xfarm][warn] the leaderboard needs the frozen seeds 0,1,2 (default --seed 0 and --episodes): "
              "this eval can't be published")
    res = run_eval(cfg, a.policy, out, scenarios=a.scenarios.split(",") if a.scenarios else None,
                   seed=a.seed, video=video, episodes=a.episodes, suite=a.suite,
                   workers=workers, video_scenarios=("all" if a.video_all else "dash") if video else "none",
                   deadline_s=a.time_limit_min * 60 if a.time_limit_min else None)
    print(summary_line(res), f"-> {out / 'results.json'}")
    # the eval ran as asked (no video unless --video): ok; no_video is kept for "video asked, render failed"
    if run and out.resolve() == (run / "eval").resolve() and record_eval(run, res, video=True):
        st = "partial" if res.get("incomplete") else "ok"
        extra = "" if video or res.get("incomplete") else ", no video asked"
        print(f"updated {run / 'job_result.json'} (eval_status {st}{extra})")
    from .orgcheck import record, run_orgcheck, settings, summary_line, warning_of
    if settings(cfg)["enabled"] and not a.no_orgcheck and a.scenarios is None:
        try:
            block = run_orgcheck(cfg, a.policy, (run / "orgcheck") if run else out / "orgcheck")
            print(summary_line(block))
            if warning_of(block):
                print(f"[warn] {warning_of(block)}")
            in_run = run and out.resolve() == (run / "eval").resolve()
            record(run if in_run else None, block, results_path=out / "results.json")
        except Exception as e:  # noqa: BLE001 - unscored extra
            print(f"[warn] orgcheck failed: {type(e).__name__}: {e} (unscored; eval unaffected)")


def cmd_render(cfg, a):
    from .publish import find_run
    from .render import RenderError, make_render_job, render_run, suite_of, suite_scenarios
    if a.list:
        suite = suite_of(find_run(cfg, a.run) if a.run else None, cfg)
        print(f"scenarios of suite {suite}:")
        for s in suite_scenarios(suite):
            print(f"  {s}")
        return 0
    if not a.run:
        raise SystemExit("xfarm render: give a run (runs/<exp>/<id>, <exp>/<id> or a job id prefix)")
    try:
        if a.target == "local":
            rec = render_run(cfg, a.run, a.scenarios, seed=a.seed, do_upload=not a.no_upload,
                             timeout_min=a.timeout_min, workers=a.workers)
        else:
            from .jobs import code_warnings
            from .queue import QueueStore
            for w in code_warnings(cfg):
                print(f"[warn] {w}")
            job = make_render_job(cfg, a.run, a.scenarios, a.target, seed=a.seed)
            if a.dry_run:
                print(f"dry run: {job['id']} renders {', '.join(job['render']['scenarios'])} "
                      f"(seed {a.seed}) of {job['render']['run']} on {a.target}; queued nothing")
                return 0
            job = QueueStore.from_config(cfg).submit(job, by=cfg.worker_name)
            print(f"queued {job['id']} (render on {a.target}, budget {job['budget_h']}h). A worker runs it, then "
                  f"copies the videos to {job['render']['run']}/renders/ and the shared Drive.")
            return 0
    except RenderError as e:
        raise SystemExit(f"xfarm render: {e}")
    rd = Path(rec["run"]) / "renders"
    for v in rec["videos"]:
        print(f"  {rd / v}")
    if rec["missing"]:
        print(f"[warn] no video for {', '.join(rec['missing'])}: {rec.get('error')}")
    d = rec.get("drive")
    if d:
        print(f"uploaded to Drive: {d['drive_path']}/" if d.get("uploaded") else f"not uploaded: {d['why']}")
    print("scores unchanged (renders never touch eval/ or job_result.json)")
    return 0 if rec["videos"] else 1


def cmd_run_job(cfg, a):
    from .runjob import execute
    job = json.loads(Path(a.job).read_text(encoding="utf-8"))
    r = execute(cfg, job, Path(a.out), device=a.device, isolate=not a.no_isolate)
    code = 0 if r["status"] == "done" else 1
    if (job.get("kind") == "eval" or job.get("mode") == "split") and not a.no_hard_exit:
        # results are on disk: leave now, so no leftover env thread / CUDA handle keeps the session alive
        from . import osutil
        print(f"[xfarm] run-job finished ({r['status']}); exiting", flush=True)
        osutil.hard_exit(code, sync=Path(a.out))
    return code


def cmd_submit(cfg, a):
    from .jobs import code_warnings, submit
    _require_card(cfg, a.name)
    for w in code_warnings(cfg):
        print(f"[warn] {w}")
    job = submit(cfg, a.name, a.target, profile=a.profile, dry_run=a.dry_run, force=a.force)
    if a.dry_run:
        print(f"dry run: {job['id']} target={job['target']} -> {json.dumps(job.get('remote'), default=str)}")
    else:
        print(f"queued {job['id']} (target={job['target']}, budget={job['budget_h']}h). A worker picks it up; "
              "`xfarm status` to follow.")


def _store(cfg):
    from .queue import QueueStore
    return QueueStore.from_config(cfg)


def cmd_status(cfg, a):
    st = _store(cfg)
    notes: dict = {}
    if not getattr(a, "no_refresh", False):
        from .worker import refresh_running
        try:
            notes = refresh_running(cfg, st, cfg.worker_name)
        except Exception as e:  # noqa: BLE001 - listing must still work offline
            print(f"[xfarm][warn] could not refresh running jobs: {e} (use --no-refresh to skip)")
    jobs = st.list_jobs()
    if a.name:
        jobs = [j for j in jobs if j["experiment"] == a.name]
    if not a.all:
        jobs = [j for j in jobs if j["state"] in ("queued", "claimed", "running")] + \
               [j for j in jobs if j["state"] in ("done", "failed", "cancelled")][-10:]
    rows = [{"id": j["id"], "kind": j.get("kind") or "train", "target": j["target"], "profile": j.get("profile"), "state": j["state"],
             "worker": j.get("claimed_by") or "", "account": (j.get("kaggle") or {}).get("account", ""),
             "score": ((j.get("result") or {}).get("aggregate") or {}).get("score", ""),
             "eval": (j.get("result") or {}).get("eval_status") or "",
             "updated": j.get("updated", j["created"])} for j in jobs]
    print(_table(rows, ["id", "kind", "target", "profile", "state", "worker", "account", "score", "eval",
                        "updated"]))
    for line in _links(st.list_jobs(sync=False), jobs):
        print(line)
    for jid, n in notes.items():
        print(f"  {jid}: {n}")


def _links(every: list[dict], shown: list[dict]) -> list[str]:
    """``train -> eval`` lines for split-mode jobs among ``shown``."""
    by_id = {j["id"]: j for j in every}
    out, seen = [], set()
    for j in shown:
        t = by_id.get(j.get("parent")) if j.get("kind") == "eval" else j
        if t is None or t["id"] in seen or (t.get("kind") or "train") != "train":
            continue
        evals = [e for e in every if e.get("kind") == "eval" and e.get("parent") == t["id"]]
        if not evals and not t.get("eval_job"):
            continue
        seen.add(t["id"])
        if not out:
            out.append("train -> eval:")
        parts = [f"{e['id']} ({e['state']}" + (f", {((e.get('result') or {}).get('aggregate') or {}).get('score')}"
                                               if e["state"] == "done" else "") + ")" for e in evals]
        out.append(f"  {t['id']} ({t['state']}) -> " + (", ".join(parts) or f"{t['eval_job']} (not in queue)"))
    return out


def cmd_logs(cfg, a):
    from .kaggle_logs import run_logs
    return run_logs(cfg, _store(cfg).get(a.job), a)


def cmd_cancel(cfg, a):
    from .runners import get_runner
    st = _store(cfg)
    job = st.get(a.job)
    res = {"stopped": True, "how": "nothing was running"}
    if job["state"] in ("running",) and job.get("remote"):
        try:
            res = get_runner(job["target"], cfg).cancel(job) or res
        except Exception as e:  # noqa: BLE001
            res = {"stopped": False, "how": f"remote cancel failed: {e}"}
    from .worker import _ledger_release
    note = "cancelled" if res.get("stopped") else "cancelled in the queue; remote session may still run"
    st.update(job["id"], cfg.worker_name, state="cancelled", owner_check=False, note=note,
              ledger_fn=_ledger_release(job), remote_stopped=bool(res.get("stopped")))
    print(f"cancelled {job['id']} in the queue")
    if not res.get("stopped"):
        print(f"  the remote session is NOT stopped: {res.get('how', '')}")
        if res.get("url"):
            print(f"  {res['url']}")


def _remote_running(cfg, job) -> bool:
    if job["state"] != "running" or not job.get("remote"):
        return False
    from .runners import get_runner
    try:
        return get_runner(job["target"], cfg).poll(job) == "running"
    except Exception as e:  # noqa: BLE001 - unknown: treat as running, --force overrides
        print(f"[warn] could not check the remote session: {e}")
        return True


def cmd_retry(cfg, a):
    st = _store(cfg)
    job = st.get(a.job)
    if _remote_running(cfg, job) and not a.force:
        raise SystemExit(f"{job['id']} is still running remotely ({job.get('remote')}). Requeueing would start a "
                         "second session and orphan this one. Wait, `xfarm cancel` it, or pass --force.")
    from .worker import _ledger_release
    extra = {"eval_job": None} if (job.get("kind") or "train") == "train" and job.get("eval_job") else {}
    st.update(job["id"], cfg.worker_name, state="queued", owner_check=False, note="retry", remote=None, **extra,
              kaggle=None, ledger_fn=_ledger_release(job), fetch_attempts=0, next_fetch_at=None, submit_attempts=0)
    print(f"requeued {job['id']}")


def cmd_collect(cfg, a):
    from .runners import get_runner
    from .worker import finish
    st = _store(cfg)
    job = st.get(a.job)
    if a.src:
        job = st.update(job["id"], cfg.worker_name, owner_check=False, remote={"collect_from": str(Path(a.src).resolve())})
    if job["state"] == "claimed":
        job = st.update(job["id"], cfg.worker_name, state="running", owner_check=False)
    finish(cfg, st, job, cfg.worker_name, get_runner(job["target"], cfg), "done")


def cmd_ship(cfg, a):
    from .ship import ShipError, ship
    try:
        r = ship(cfg, a.run, out=Path(a.out) if a.out else None, dark=Path(a.dark) if a.dark else None,
                 into=a.into_dark, force=a.force, no_check=a.no_check, fix_velocity=a.fix_velocity)
    except ShipError as e:
        raise SystemExit(f"[xfarm] ship refused: {e}")
    print(json.dumps(r["manifest"], indent=2, default=str))
    for w in r["manifest"]["warnings"]:
        print(f"[xfarm][warn] {w}")
    print(f"shipped {r['submission']} (copy the folder over the organiser repo's submission/)")


def cmd_worker(cfg, a):
    from .worker import run_worker
    run_worker(cfg, a.targets.split(",") if a.targets else None, once=a.once)


def _org_cells(o: dict) -> dict:
    """Unscored organiser-sweep cells for `xfarm results` (status, achieved/commanded vx, falls)."""
    if not o:
        return {"org": "", "org_vx": "", "org_falls": ""}
    vx = (f"{o.get('org_vx_max_achieved')}/{o.get('org_vx_max_cmd')}"
          if o.get("org_vx_max_achieved") is not None else "")
    falls = f"{o.get('org_falls')}/{o.get('org_runs')}" if o.get("org_runs") is not None else ""
    return {"org": o.get("org_status", ""), "org_vx": vx, "org_falls": falls}


def cmd_orgcheck(cfg, a):
    from .evaluate import run_dir_of
    from .orgcheck import record, run_orgcheck, summary_line
    run = run_dir_of(Path(a.policy))
    block = run_orgcheck(cfg, a.policy, Path(a.out) if a.out else None, terrain=a.terrain, vx_max=a.vx_max,
                         timeout_min=a.timeout_min)
    print(summary_line(block))
    if block.get("org_status") != "skipped" or (Path(block["dir"]) / "orgcheck.json").is_file():
        print(f"-> {Path(block['dir']) / 'orgcheck.json'}")
    for p in record(run, block):
        print(f"updated {p} (orgcheck: unscored, never in score/rank/gate)")
    return 0


def cmd_results(cfg, a):
    from .publish import bench_dir
    from .results import dash_time, flat_row, load_entries, local_runs, rank_key, ranked, suite_of
    rows = [{"experiment": r["experiment"], "run": r["run_id"], "profile": r["profile"], "status": r["status"],
             "suite": r.get("suite", "-"), "score": r["aggregate"].get("score", ""),
             "falls": r["aggregate"].get("falls", ""), "full": r["aggregate"].get("complete_suite", ""),
             **_org_cells(r.get("orgcheck") or {})}
            for r in local_runs(cfg.runs_dir, a.name) if not a.suite or r.get("suite") == a.suite]
    print("local runs:\n" + _table(rows, ["experiment", "run", "profile", "status", "suite", "score", "falls", "full",
                                          "org", "org_vx", "org_falls"]))
    try:
        ents = load_entries(bench_dir(cfg))
        suites = [a.suite] if a.suite else sorted({suite_of(e) or "?" for e in ents}, reverse=True)
        for sv in suites or [cfg["envsuite"].get("suite_version")]:
            es = [e for e in ranked(ents, sv) if not a.name or e["experiment"] == a.name]
            lb = []
            v12 = bool(es) and all(rank_key(e["results"]) is not None for e in es)
            for i, e in enumerate(es[: a.top], 1):
                dt = dash_time(e["results"])
                r = flat_row(e["results"])
                lb.append({"#": i, "experiment": e["experiment"], "run": e["run_id"],
                           "score": e["results"]["aggregate"]["score"], "falls": e["results"]["aggregate"]["falls"],
                           "dash_100m": f"{dt:.2f}s" if dt is not None else "-",
                           "gate": "pass" if r["gate"] else "FAIL", "robust": r["robust_speed_mps"],
                           "mrs": r["mrs_mps"], "degr": r["degradation"], "hw": r["hardware_load"],
                           "simple_sum": r["simple_sum"], **_org_cells(e["results"].get("orgcheck") or {})})
            cols = (["#", "experiment", "run", "gate", "robust", "mrs", "degr", "dash_100m", "hw", "simple_sum"]
                    if v12 else ["#", "experiment", "run", "score", "falls", "dash_100m"])
            if any(x["org"] for x in lb):
                cols += ["org", "org_vx", "org_falls"]
            order = "section 5 rank order" if v12 else "score order"
            print(f"\nleaderboard (suite {sv}, {order}; suites are ranked separately):\n" + _table(lb, cols))
    except Exception as e:  # noqa: BLE001
        print(f"\n(leaderboard unavailable: {e})")


def cmd_publish(cfg, a):
    from .publish import publish
    print(json.dumps(publish(cfg, a.run, push=a.push, allow_partial=a.allow_partial), indent=2))


def cmd_leaderboard(cfg, a):
    from .publish import bench_dir
    from .results import leaderboard_csv, load_entries, render_leaderboard
    b = bench_dir(cfg)
    ents = load_entries(b)
    text = render_leaderboard(ents)
    (b / "LEADERBOARD.md").write_text(text, encoding="utf-8")
    (b / "LEADERBOARD.csv").write_text(leaderboard_csv(ents), encoding="utf-8")
    from .publish import write_speed_board
    write_speed_board(b, ents)
    print(render_leaderboard(ents, a.suite) if a.suite else text)


def cmd_promote(cfg, a):
    from .jobs import check_gate, submit
    ok, why, info = check_gate(cfg, a.name, Path(a.run) if a.run else None)
    print(f"gate: {'PASS' if ok else 'FAIL'} - {why}")
    if not ok and not a.force:
        return 1
    job = submit(cfg, a.name, "param", profile="full", dry_run=a.dry_run)
    print(f"{'dry run' if a.dry_run else 'queued'} full PARAM run {job['id']}")


def cmd_pool(cfg, a):
    from .pool import Pool, get_password, mask
    path = Path(a.file) if a.file else cfg.get_path("kaggle", "pool_file")
    if a.pool_cmd == "init":
        p = Pool(path, get_password(confirm=True))
        p.init(force=a.force)
        print(f"created {path} (commit it; share the password out of band)")
        return
    p = Pool(path)
    if a.pool_cmd == "add":
        name = a.name or input("account label (e.g. acct07): ").strip()
        user = getpass.getpass("kaggle username (hidden): ").strip()
        key = getpass.getpass("kaggle API key (hidden): ").strip()
        p.add(name, user, key, a.hours)
        print(f"added {name}")
    elif a.pool_cmd == "import":
        print(f"imported {p.import_json(Path(a.src))} accounts; now delete {a.src}")
    elif a.pool_cmd == "list":
        rows = [{"name": x["name"], "username": mask(x["username"]), "quota_h": x.get("weekly_gpu_hours"),
                 "enabled": x.get("enabled", True)} for x in p.accounts(enabled_only=False)]
        print(_table(rows, ["name", "username", "quota_h", "enabled"]))
    elif a.pool_cmd in ("remove", "enable", "disable"):
        if a.pool_cmd == "remove":
            p.remove(a.name)
        else:
            p.set_enabled(a.name, a.pool_cmd == "enable")
        print(f"{a.pool_cmd}d {a.name}")
    elif a.pool_cmd == "check":
        from .doctor import starter_access_checks
        rows = starter_access_checks(cfg, pool=p)
        for name, ok, msg in rows:
            print(f"[{'ok  ' if ok else ('warn' if ok is None else 'FAIL')}] {name:<20} {msg}")
        return 1 if any(ok is False for _n, ok, _m in rows) else 0
    elif a.pool_cmd == "usage":
        from .queue import week_key
        from .scheduler import usage_table
        wk = a.week or week_key()
        rows = usage_table(p.accounts(enabled_only=False), _store(cfg).ledger(), wk,
                           float(cfg["kaggle"].get("weekly_gpu_hours", 30.0)))
        print(f"week {wk}\n" + _table(rows, ["account", "quota_h", "used_h", "reserved_h", "remaining_h", "enabled"]))


def cmd_param(cfg, a):
    from .runners.param import ParamRunner, load_param_config, missing
    r = ParamRunner(cfg)
    if a.param_cmd == "check":
        gaps = missing(load_param_config(cfg))
        print("config/param.yaml complete" if not gaps else f"placeholders: {', '.join(gaps)}")
        return 1 if gaps else 0
    import shlex
    import subprocess
    for c in r.build_wheelhouse(a.python):
        print("+", shlex.join(c))
        if not a.dry_run:
            subprocess.run(c, check=True)


def cmd_check(cfg, a):
    from .checks import format_checks, run_checks
    r = run_checks(a.policy, cfg, deploy=a.deploy, checkpoint=a.checkpoint)
    print(json.dumps(r, indent=2, default=str) if a.json else format_checks(r))
    return 1 if r["status"] == "fail" else 0


def cmd_export(cfg, a):
    from .export import export
    r = export(a.src, a.out, cfg, name=a.name, checkpoint=a.checkpoint, deploy=a.deploy,
               contact=a.contact, force=a.force)
    from .checks import format_checks
    print(format_checks(r["checks"]))
    print(f"exported {r['out']} ({len(r['files'])} files, checks {r['checks']['status']}, "
          f"numpy runner vs TorchScript max err {r['max_abs_err']:.1e}, commands {r['commands']})")
    print("hand in the whole folder; model.card summarises it")
    return 0


def _export_assets_dir(cfg) -> None:
    """Expose ``paths.assets_dir`` to envsuite (its asset-folder environment variable), unless set."""
    import os

    assets = cfg.get_path("paths", "assets_dir")
    if assets and not os.environ.get("DHAV_ASSETS_DIR"):
        os.environ["DHAV_ASSETS_DIR"] = str(assets)


def cmd_teleop(cfg, a):
    from .teleop import teleop
    _export_assets_dir(cfg)
    return teleop(a.policy, a.env, headless=a.headless, script=a.script, video=a.video, seconds=a.seconds,
                  suite=a.suite or cfg["envsuite"].get("suite_version"), deploy=a.deploy,
                  history_init=a.history_init, vx_max=a.vx_max, vy_max=a.vy_max, wz_max=a.wz_max)


def cmd_combined(cfg, a):
    """Combined robust table over run / policy folders: envsuite eval (E), orgcheck (O), sprint stress (R)."""
    from . import combined
    from .evaluate import find_policy
    _export_assets_dir(cfg)
    suite = a.suite or cfg["envsuite"].get("suite_version")
    entries = []
    for t in a.targets:
        run = Path(t)
        sprint = run / "combined" / "sprint.json"
        if a.full:  # E: envsuite (suite seeds, no video), O: starter-kit sweep with terrain
            import time

            from .evaluate import run_eval, summary_line
            from .orgcheck import run_orgcheck
            from .orgcheck import summary_line as org_line
            t0 = time.time()
            res = run_eval(cfg, run, run / "eval", video=False, suite=suite, workers=a.workers)
            print(f"[combined] {run.name} E: {summary_line(res)} ({(time.time() - t0) / 60:.0f} min)", flush=True)
            t0 = time.time()
            try:
                block = run_orgcheck(cfg, run, run / "orgcheck", terrain=True)
                print(f"[combined] {run.name} O: {org_line(block)} ({(time.time() - t0) / 60:.0f} min)", flush=True)
            except Exception as e:  # noqa: BLE001 - the table marks O as missing
                print(f"[combined] {run.name} O failed: {type(e).__name__}: {e}", flush=True)
        if a.sprint or a.full:
            combined.run_sprint(str(find_policy(run)), sprint, vx=a.vx, suite=suite, workers=a.workers)
        e, o = run / "eval", run / "orgcheck"
        entries.append((run.name, str(e) if (e / "results.json").is_file() else "-",
                        str(o) if (o / "orgcheck.json").is_file() else "-",
                        str(sprint) if sprint.is_file() else "-"))
    rows = combined.table(entries)
    print(combined.render(rows))
    if a.csv:
        import csv
        with open(a.csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    if a.json:
        Path(a.json).write_text(json.dumps(rows, indent=1), encoding="utf-8")
    return 0


def cmd_doctor(cfg, a):
    from .doctor import doctor
    return doctor(cfg)


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="xfarm", description="Train + evaluate DHAV-Hy policies as a team.")
    ap.add_argument("--version", action="version", version=f"xfarm {__version__}")
    ap.add_argument("--config", help="path to xfarm.yaml (default config/xfarm.yaml)")
    sp = ap.add_subparsers(dest="cmd", required=True)

    p = sp.add_parser("new", help="scaffold experiments/<name>/")
    p.add_argument("name"); p.add_argument("--from", dest="from_exp"); p.add_argument("--force", action="store_true")
    p.set_defaults(fn=cmd_new)

    p = sp.add_parser("card", help="check that an experiment's train_card.yaml is complete")
    p.add_argument("name"); p.set_defaults(fn=cmd_card)

    p = sp.add_parser("terrains", help="the terrains an experiment trains on and the bots on each")
    p.add_argument("name"); p.set_defaults(fn=cmd_terrains)

    p = sp.add_parser("plots", help="graphs and flat-curve flags from a run's metrics.jsonl")
    p.add_argument("run", type=Path); p.set_defaults(fn=cmd_plots)

    p = sp.add_parser("smoke", help="few CPU iterations + eval on 2 scenarios")
    p.add_argument("name"); p.add_argument("--iterations", type=int); p.add_argument("--scenarios")
    p.add_argument("--device", default="cpu"); p.set_defaults(fn=cmd_smoke)

    p = sp.add_parser("train", help="train + eval on this machine (needs Linux + CUDA GPU; see xfarm specs)")
    p.add_argument("name"); p.add_argument("--profile", default="default", choices=["default", "smoke", "full"])
    p.add_argument("--local", action="store_true", help="explicit: run here (the default for `train`)")
    p.add_argument("--force", action="store_true", help="run even if the spec check fails")
    p.add_argument("--budget-h", type=float, help="time budget in hours (default budget.gpu_hours), eval included")
    p.add_argument("--device", default="auto"); p.add_argument("--no-eval", action="store_true")
    p.set_defaults(fn=cmd_train)

    p = sp.add_parser("eval", help="evaluate a policy (file, folder, run folder) here, or queue an eval of a job")
    p.add_argument("policy", help="policy file, its folder, a run folder (runs/<exp>/<id>, <run>/out), "
                                  "or a finished train job id (queues an eval job)")
    p.add_argument("--out", help="results folder (default <run>/eval for a run folder, else ./results)")
    p.add_argument("--scenarios")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--episodes", type=int, default=None, help="seeds per scenario (default: the suite's, 3 for v1.2+)")
    p.add_argument("--workers", default="auto",
                   help="parallel scenario/seed workers (default auto: CPUs, free RAM, and the spec check); 1 = serial")
    p.add_argument("--video", action="store_true", help="record videos (off by default since 2.0: about 2x slower)")
    p.add_argument("--video-all", action="store_true",
                   help="with --video, film every scenario (default: only the dash scenarios)")
    p.add_argument("--no-video", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--suite", help="suite version (default envsuite.suite_version in xfarm.yaml)")
    p.add_argument("--local", action="store_true", help="explicit: run here (the default for `eval`)")
    p.add_argument("--force", action="store_true", help="run even if the spec check fails")
    p.add_argument("--time-limit-min", type=float, help="stop after N minutes with partial results")
    p.add_argument("--target", choices=["local", "kaggle", "colab"],
                   help="kaggle/colab: queue an eval job (default for a job id: the train job's target)")
    p.add_argument("--experiment", help="experiment name for a queued eval of a bare policy file")
    p.add_argument("--dry-run", action="store_true", help="with a queued eval: show the job, queue nothing")
    p.add_argument("--no-orgcheck", action="store_true",
                   help="skip the organiser starter-kit sweep that follows a full eval (orgcheck.enabled)")
    p.set_defaults(fn=cmd_eval)

    p = sp.add_parser("render", help="film chosen scenarios of a finished run (videos only, scores untouched)")
    p.add_argument("run", nargs="?", help="run folder, <exp>/<id> or job id prefix")
    p.add_argument("--scenarios", help="comma-separated scenario names of the run's suite, or 'all' (see --list)")
    p.add_argument("--seed", type=int, default=0, help="episode seed to film (the eval scores seeds 0,1,2)")
    p.add_argument("--list", action="store_true", help="list the scenario names and exit")
    p.add_argument("--target", default="local", choices=["local", "kaggle", "colab"],
                   help="local: render here now (default); kaggle|colab: queue a small render job")
    p.add_argument("--no-upload", action="store_true", help="keep the videos in <run>/renders/ only")
    p.add_argument("--workers", default="auto"); p.add_argument("--timeout-min", type=float, default=60)
    p.add_argument("--dry-run", action="store_true", help="with --target kaggle|colab: build the job, queue nothing")
    p.set_defaults(fn=cmd_render)

    p = sp.add_parser("orgcheck", help="organiser starter-kit sweep on a policy (unscored extra check)")
    p.add_argument("policy", help="run folder, policy folder or TorchScript final.pt/policy.pt")
    p.add_argument("--out", help="output folder (default <run>/orgcheck, else orgcheck/ next to the policy)")
    p.add_argument("--terrain", action=argparse.BooleanOptionalAction, default=None,
                   help="also run the all-terrain pass (default orgcheck.terrain)")
    p.add_argument("--vx-max", type=float, help="forward sweep top (default deploy.yaml commands.vx_max, else 5.0)")
    p.add_argument("--timeout-min", type=float, help="whole check timeout (default orgcheck.timeout_min)")
    p.set_defaults(fn=cmd_orgcheck)

    p = sp.add_parser("combined", help="combined robust table: envsuite + orgcheck + sprint stress (v2)")
    p.add_argument("targets", nargs="+", help="run or policy folders (each may hold eval/, orgcheck/, combined/)")
    p.add_argument("--sprint", action="store_true", help="first run the sprint stress points (writes combined/sprint.json)")
    p.add_argument("--full", action="store_true",
                   help="first run everything: envsuite eval (no video) + orgcheck --terrain + sprint, per target")
    p.add_argument("--workers", type=int, default=1, help="parallel processes for eval and sprint (about 0.5 GB each)")
    p.add_argument("--vx", type=float, default=3.0, help="sprint command, m/s (default 3.0)")
    p.add_argument("--suite", help="envsuite suite for the sprint points (default the pinned one)")
    p.add_argument("--csv"); p.add_argument("--json"); p.set_defaults(fn=cmd_combined)

    p = sp.add_parser("check", help="deployability checks: one 16-output net, 50 Hz, CPU latency, action std")
    p.add_argument("policy", help="policy.pt, its folder, or a run folder")
    p.add_argument("--deploy"); p.add_argument("--checkpoint", help="training model_*.pt (for action std)")
    p.add_argument("--json", action="store_true"); p.set_defaults(fn=cmd_check)

    p = sp.add_parser("export", help="submission folder: TorchScript + architecture/runner + model.card")
    p.add_argument("src", help="run folder, policy folder or policy.pt"); p.add_argument("--out", required=True)
    p.add_argument("--name"); p.add_argument("--checkpoint"); p.add_argument("--deploy")
    p.add_argument("--contact", default="<team>", help="team contact for the card (default <team>)")
    p.add_argument("--force", action="store_true"); p.set_defaults(fn=cmd_export)

    p = sp.add_parser("ship", help="save a trained+evaluated run in the organiser repo's submission/ layout")
    p.add_argument("run", help="run folder, <exp>/<run_id>, or a run/job id (prefix); fetched if not local")
    p.add_argument("--out", help="output folder (default ship/ in the xfarm checkout)")
    p.add_argument("--dark", help="organiser repo checkout: sanity-run scripts/eval_hs_dhav1w.sh in a clean copy")
    p.add_argument("--into-dark", action="store_true",
                   help="also copy into DARK/submission on a new local branch submission/<run_id> and commit (never pushes)")
    p.add_argument("--fix-velocity", action="store_true",
                   help="rewrite deploy.yaml twist_command to the trained velocity limits instead of refusing")
    p.add_argument("--force", action="store_true", help="ship a run not evaluated on the current suite; overwrite")
    p.add_argument("--no-check", action="store_true", help="skip the organiser eval run in --dark")
    p.set_defaults(fn=cmd_ship)

    p = sp.add_parser("teleop", help="drive a policy by keyboard/gamepad in the MuJoCo viewer")
    p.add_argument("policy"); p.add_argument("--env", default="flat_tracking", help="envsuite scenario terrain")
    p.add_argument("--headless", action="store_true", help="scripted drive, no viewer")
    p.add_argument("--script", help="headless commands 'sec:vx,vy,yaw;...' as -1..1 stick fractions")
    p.add_argument("--video", help="headless: write an mp4"); p.add_argument("--seconds", type=float)
    p.add_argument("--suite"); p.add_argument("--deploy")
    p.add_argument("--history-init", choices=["standing", "current", "zeros", "deploy"])
    p.add_argument("--vx-max", type=float); p.add_argument("--vy-max", type=float); p.add_argument("--wz-max", type=float)
    p.set_defaults(fn=cmd_teleop)

    p = sp.add_parser("run-job", help="(remote entrypoint) run one job JSON")
    p.add_argument("job"); p.add_argument("--out", required=True); p.add_argument("--device", default="auto")
    p.add_argument("--no-isolate", action="store_true",
                   help="train in this process (default: a child process, so a teardown crash keeps the eval)")
    p.add_argument("--no-hard-exit", action="store_true",
                   help="split/eval jobs: return normally instead of os._exit after the results are written")
    p.set_defaults(fn=cmd_run_job)

    p = sp.add_parser("submit", help="queue a job for kaggle|colab|param|local")
    p.add_argument("name"); p.add_argument("--target", choices=["kaggle", "colab", "param", "local"])
    p.add_argument("--profile", default="default", choices=["default", "smoke", "full"])
    p.add_argument("--dry-run", action="store_true", help="render kernel/notebook/sbatch locally, queue nothing")
    p.add_argument("--force", action="store_true", help="--target local: run even if the worker's spec check fails")
    p.set_defaults(fn=cmd_submit)

    p = sp.add_parser("status", help="list jobs"); p.add_argument("name", nargs="?")
    p.add_argument("--no-refresh", action="store_true", help="do not poll running remote jobs first")
    p.add_argument("--all", action="store_true"); p.set_defaults(fn=cmd_status)
    p = sp.add_parser("logs", help="print a job's log; a running Kaggle kernel is read live")
    p.add_argument("job", help="job id or prefix")
    p.add_argument("--live", action="store_true", help="read the live stream until it pauses (default when running)")
    p.add_argument("--follow", action="store_true", help="keep reconnecting until the kernel ends (no duplicate lines)")
    p.add_argument("--idle-timeout", type=float, default=15, help="seconds without new output before a read stops")
    p.add_argument("--connect-timeout", type=float, default=10, help="seconds to connect to the Kaggle API")
    p.add_argument("--max-time", type=float, default=3600, help="overall limit in seconds (0 = none)")
    p.add_argument("--tail", type=int, help="print only the last N lines (of the first read)")
    p.add_argument("--out", help="also save the printed lines to this file (UTF-8, appended)")
    p.set_defaults(fn=cmd_logs)
    p = sp.add_parser("cancel"); p.add_argument("job"); p.set_defaults(fn=cmd_cancel)
    p = sp.add_parser("retry"); p.add_argument("job")
    p.add_argument("--force", action="store_true", help="requeue even if the remote session still runs")
    p.set_defaults(fn=cmd_retry)
    p = sp.add_parser("collect", help="finish a job from a downloaded/Drive output folder")
    p.add_argument("job"); p.add_argument("--from", dest="src"); p.set_defaults(fn=cmd_collect)

    p = sp.add_parser("worker", help="claim + run queued jobs from this laptop")
    p.add_argument("--targets", help="comma list (default worker.targets)"); p.add_argument("--once", action="store_true")
    p.set_defaults(fn=cmd_worker)

    p = sp.add_parser("results", help="local runs + leaderboard"); p.add_argument("name", nargs="?")
    p.add_argument("--top", type=int, default=15); p.add_argument("--suite", help="only this suite version")
    p.set_defaults(fn=cmd_results)
    p = sp.add_parser("publish", help="add a run to the benchmarks clone + regenerate LEADERBOARD.md")
    p.add_argument("run"); p.add_argument("--push", action="store_true")
    p.add_argument("--allow-partial", action="store_true"); p.set_defaults(fn=cmd_publish)
    p = sp.add_parser("leaderboard", help="regenerate LEADERBOARD.md/.csv (one section per suite version) and LEADERBOARD_SPEED.md/.csv")
    p.add_argument("--suite", help="print only this suite version"); p.set_defaults(fn=cmd_leaderboard)
    p = sp.add_parser("promote", help="gate vs baseline, then queue a full PARAM run")
    p.add_argument("name"); p.add_argument("--run"); p.add_argument("--dry-run", action="store_true")
    p.add_argument("--force", action="store_true", help="admin override of a failed gate")
    p.set_defaults(fn=cmd_promote)

    p = sp.add_parser("pool", help="encrypted Kaggle account pool")
    p.add_argument("--file", help="pool file (default kaggle.pool_file)")
    ps = p.add_subparsers(dest="pool_cmd", required=True)
    q = ps.add_parser("init"); q.add_argument("--force", action="store_true")
    q = ps.add_parser("add"); q.add_argument("name", nargs="?"); q.add_argument("--hours", type=float, default=30.0)
    q = ps.add_parser("import"); q.add_argument("src")
    ps.add_parser("list")
    ps.add_parser("check", help="can each enabled account see kaggle.starter_dataset? (Kaggle API)")
    q = ps.add_parser("usage"); q.add_argument("--week")
    for c in ("remove", "enable", "disable"):
        ps.add_parser(c).add_argument("name")
    p.set_defaults(fn=cmd_pool)

    p = sp.add_parser("param", help="PARAM helpers")
    ps = p.add_subparsers(dest="param_cmd", required=True)
    ps.add_parser("check")
    q = ps.add_parser("wheelhouse", help="download linux wheels for an offline login node")
    q.add_argument("--python", default="3.12"); q.add_argument("--dry-run", action="store_true")
    p.set_defaults(fn=cmd_param)

    p = sp.add_parser("doctor", help="check toolchain + config + local specs"); p.set_defaults(fn=cmd_doctor)
    p = sp.add_parser("specs", help="hardware (OS, CPU, RAM, disk, GPU/CUDA/MPS) + local train/eval verdicts")
    p.add_argument("--json", action="store_true"); p.add_argument("--exp", help="show num_envs scaling for this experiment")
    p.add_argument("--profile", default="default", choices=["default", "smoke", "full"]); p.set_defaults(fn=cmd_specs)
    return ap


def main(argv: list[str] | None = None) -> int:
    a = build_parser().parse_args(argv)
    from .gitutil import GitError
    from .pool import PoolError
    from .queue import QueueError
    cfg = load_config(path=Path(a.config) if a.config else None)
    try:
        rc = a.fn(cfg, a)
    except KeyboardInterrupt:
        return 130
    except (FileNotFoundError, FileExistsError, ValueError, RuntimeError, PoolError, QueueError, GitError) as e:
        print(f"xfarm: error: {e}", file=sys.stderr)
        return 2
    return int(rc or 0)
