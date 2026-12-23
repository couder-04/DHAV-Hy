"""Split mode: the eval as its own queued job (``kind: eval``).

A split train job trains, exports and leaves with ``os._exit`` (see ``xfarm.runjob``). Once the
worker has fetched its outputs and ``policy/final.pt`` is there, it queues an eval job:

* the policy travels inside the job JSON like a render job's (``render.pack_policy``: final.pt +
  its yaml sidecars as a base64 tar.gz, a few hundred kB), so no Drive or dataset is involved;
* the eval runs the frozen suite exactly as a combined job would (same suite, seeds 0..2, the
  experiment's ``eval:`` block) and leaves with ``os._exit`` after writing its results;
* the worker merges ``eval/`` (+ ``orgcheck/``) and the scores into the original run folder
  ``runs/<exp>/<train job id>``, so publish and the leaderboard see one run, as before.

``xfarm eval <job-id>`` queues one by hand (any finished train job, also combined-mode jobs
whose eval failed), ``xfarm eval <final.pt> --target kaggle`` does the same for a local file.
"""

from __future__ import annotations

import json
import shutil
import time
import traceback
from pathlib import Path

from . import __version__
from .config import Config

# the experiment's eval settings a queued eval carries (counts and seeds are the suite's)
EVAL_KEYS = ("scenarios", "seed", "video", "episodes", "workers", "timeout_min", "video_scenarios")
DEFAULT_BUDGET_H = 2.0


class EvalJobError(Exception):
    pass


def eval_budget_h(cfg: Config) -> float:
    return float((cfg.get("eval_job") or {}).get("budget_h", DEFAULT_BUDGET_H))


def eval_settings(files: dict | None, profile: str = "default", overrides: dict | None = None) -> dict:
    """The ``eval:`` block a combined job would have used (experiment + profile), then CLI overrides."""
    ev: dict = {}
    if files:
        from .experiment import apply_profile, parse
        ev = dict(apply_profile(parse(files), profile or "default").get("eval") or {})
    ev = {k: ev[k] for k in EVAL_KEYS if k in ev}
    for k, v in (overrides or {}).items():
        if v is not None and k != "suite":
            ev[k] = v
    return ev


def _run_dir_of_job(cfg: Config, job: dict) -> Path:
    return cfg.runs_dir / job["experiment"] / job["id"]


def resolve_source(cfg: Config, what: str, store=None) -> dict:
    """``what`` = a queue job id (prefix), a run folder / ``<exp>/<id>``, or a policy file.

    Returns {run_dir, parent (queue record or None), experiment, run_id, policy_dir}."""
    from .evaluate import find_policy, run_dir_of
    p = Path(what)
    if p.exists():
        if p.is_file():
            run = run_dir_of(p.parent.parent) if p.parent.name == "policy" else None
            if run is not None and (run / "job_result.json").is_file():
                return _from_run(cfg, run, store)
            return {"run_dir": None, "parent": None, "experiment": None, "run_id": None, "policy": p}
        run = run_dir_of(p) or (p if (p / "policy").is_dir() else None)
        if run is not None and (run / "job_result.json").is_file():
            return _from_run(cfg, run, store)
        return {"run_dir": None, "parent": None, "experiment": None, "run_id": None, "policy": find_policy(p)}
    if (cfg.runs_dir / what / "job_result.json").is_file():
        return _from_run(cfg, cfg.runs_dir / what, store)
    if store is None:
        raise EvalJobError(f"{what!r} is not a file, a run folder or a job id")
    from .queue import QueueError
    try:
        job = store.get(what)
    except QueueError:
        raise EvalJobError(f"{what!r} is not a file, a run folder or a job id in the queue") from None
    if job.get("kind") in ("eval", "render"):
        raise EvalJobError(f"{job['id']} is a {job['kind']} job; give the train job it belongs to"
                           + (f" ({job.get('parent')})" if job.get("parent") else ""))
    if job["state"] != "done":
        raise EvalJobError(f"{job['id']} is {job['state']}: only a finished (done) train job can be evaluated"
                           + ("; `xfarm retry` it first" if job["state"] == "failed" else ""))
    run = _run_dir_of_job(cfg, job)
    if not (run / "policy").is_dir():
        raise EvalJobError(f"{job['id']} is done but its outputs are not in {run}: `xfarm collect {job['id']}` first")
    return {**_from_run(cfg, run, None), "parent": job}


def _from_run(cfg: Config, run: Path, store) -> dict:
    from .evaluate import find_policy
    jr = json.loads((run / "job_result.json").read_text(encoding="utf-8"))
    parent = None
    if store is not None:
        from .queue import QueueError
        try:
            parent = store.get(run.name)
            parent = parent if parent["id"] == run.name else None
        except QueueError:
            parent = None
    return {"run_dir": run, "parent": parent, "experiment": jr.get("experiment") or run.parent.name,
            "run_id": run.name, "policy": find_policy(run), "profile": jr.get("profile")}


def _pack(policy: Path) -> dict:
    from .render import pack_policy
    return pack_policy(policy.parent if policy.name in ("final.pt", "policy.pt") else policy)


def make_eval_job(cfg: Config, src: dict, target: str, overrides: dict | None = None,
                  experiment: str | None = None, auto: bool = False) -> dict:
    """A queued ``kind: eval`` job for ``src`` (from :func:`resolve_source`)."""
    from . import gitutil
    from .queue import new_job_id
    from .render import suite_of
    parent = src.get("parent") or {}
    exp = src.get("experiment") or experiment or "adhoc"
    jid = new_job_id(f"{exp}-eval")
    run_id = src.get("run_id") or jid  # a bare policy file gets a run folder of its own
    policy = Path(src["policy"])
    if policy.name not in ("final.pt", "policy.pt") and policy.parent.name != "policy":
        raise EvalJobError(f"ship a final.pt / policy.pt (or its policy folder); got {policy}")
    profile = parent.get("profile") or src.get("profile") or "default"
    ev = eval_settings(parent.get("files"), profile, overrides)
    suite = (overrides or {}).get("suite") or suite_of(src.get("run_dir"), cfg)
    acct = (parent.get("kaggle") or {}).get("account")
    return {"id": jid, "kind": "eval", "experiment": exp, "target": target, "profile": profile,
            "mode": "split", "parent": parent.get("id") or (src.get("run_id") if src.get("run_dir") else None),
            "commit": gitutil.head_commit(cfg.root), "files": {}, "budget_h": eval_budget_h(cfg),
            "time_limit_min": None, "prefer_account": acct if target == "kaggle" else None,
            "auto": bool(auto),
            "eval": {"run": f"{exp}/{run_id}", "run_id": run_id, "suite": suite, "settings": ev,
                     "policy": _pack(policy)}}


# ---- remote side ---------------------------------------------------------------------------
def evaluate_in_place(cfg: Config, out_dir: Path, result: dict, settings: dict, suite: str | None,
                      profile: str = "default") -> None:
    """Score ``out_dir/policy`` into ``out_dir/eval`` (+ orgcheck), filling ``result``."""
    from .runjob import _eval, _orgcheck
    _eval(cfg, {"eval": dict(settings)}, out_dir, result, suite=suite)
    if profile != "smoke" and not settings.get("scenarios"):
        try:
            _orgcheck(cfg, out_dir, result)
        except Exception as e:  # noqa: BLE001 - unscored extra
            result["warnings"].append(f"orgcheck failed: {type(e).__name__}: {e} (unscored; job unaffected)")


def execute_eval(cfg: Config, job: dict, out_dir: Path) -> dict:
    """``run-job`` for ``kind: eval``: unpack the shipped policy, run the frozen suite, write
    ``job_result.json`` + DONE/FAILED. ``xfarm run-job`` then leaves with ``os._exit``."""
    from .render import unpack_policy
    from .runjob import _write, artifacts
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    e = job["eval"]
    result = {"job_id": job.get("id"), "kind": "eval", "experiment": job.get("experiment"),
              "eval_of": job.get("parent"), "run_id": e.get("run_id"), "profile": job.get("profile"),
              "xfarm_version": __version__, "commit": job.get("commit"), "status": "failed", "warnings": []}
    try:
        pol = unpack_policy(e["policy"], out_dir / "policy")
        for n in ("final.pt", "policy.pt"):  # byte-identical aliases (export writes both)
            if not (out_dir / "policy" / n).is_file():
                shutil.copy2(pol, out_dir / "policy" / n)
        result["eval_status"] = "pending"
        _write(out_dir, result, t0, done=False)
        evaluate_in_place(cfg, out_dir, result, e.get("settings") or {}, e.get("suite"), job.get("profile") or "default")
        if (out_dir / "eval" / "results.json").is_file() and result.get("eval_status") != "failed":
            result["status"] = "done"
        else:
            result["error"] = next((w for w in result["warnings"] if w.startswith("eval failed")), "eval failed")
    except Exception as ex:  # noqa: BLE001
        result["error"] = f"{type(ex).__name__}: {ex}"
        result["traceback"] = traceback.format_exc()[-4000:]
        print(result["traceback"])
    result["artifacts"] = artifacts(out_dir)
    for w in result["warnings"]:
        print(f"[xfarm][warn] {w}")
    _write(out_dir, result, t0, done=True)
    return result


# ---- worker side ---------------------------------------------------------------------------
SCORE_KEYS = ("aggregate", "suite_version", "envsuite_version", "eval_status", "eval", "eval_incomplete",
              "orgcheck")


def merge_into_run(run_dir: Path, src: Path, result: dict, eval_job_id: str) -> None:
    """Copy ``src/eval`` (+ ``orgcheck``) into ``run_dir`` and the scores into its job_result.json."""
    run_dir.mkdir(parents=True, exist_ok=True)
    for d in ("eval", "orgcheck"):
        if (src / d).is_dir():
            shutil.rmtree(run_dir / d, ignore_errors=True)
            shutil.copytree(src / d, run_dir / d)
    if not (run_dir / "policy").is_dir() and (src / "policy").is_dir():  # bare policy file: a run of its own
        shutil.copytree(src / "policy", run_dir / "policy")
    p = run_dir / "job_result.json"
    jr = json.loads(p.read_text(encoding="utf-8")) if p.is_file() else {
        "job_id": result.get("run_id"), "experiment": result.get("experiment"), "status": "done",
        "profile": result.get("profile"), "commit": result.get("commit"), "warnings": []}
    for k in SCORE_KEYS:
        if k in result:
            jr[k] = result[k]
        elif k == "eval_incomplete":
            jr.pop(k, None)
    jr["eval_job"] = eval_job_id
    jr["eval_where"] = "eval job"
    jr.pop("local_eval", None)
    old = [w for w in (jr.get("warnings") or []) if not w.startswith(("eval ", "eval:", "orgcheck"))]
    jr["warnings"] = old + [w for w in (result.get("warnings") or []) if w not in old]
    tmp = p.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(jr, indent=2), encoding="utf-8")
    tmp.replace(p)


def finish_eval(cfg: Config, store, job: dict, me: str, runner, outcome: str, retry_fetch: bool = False) -> dict:
    """Fetch into ``runs/_evals/<job>``, merge into ``runs/<exp>/<train id>``, settle, publish."""
    from .runjob import local_eval_cmd
    from .runners.base import TransientError, find_result_dir
    from .worker import FetchRetry, _flatten, _ledger_settle, _rel
    fetched = cfg.runs_dir / "_evals" / job["id"]
    e = job["eval"]
    cf = (job.get("remote") or {}).get("collect_from")
    try:
        try:
            res_dir = (find_result_dir(Path(cf), job["id"]) if cf and job["target"] != "colab"
                       else runner.fetch(job, fetched))
        except (TransientError, OSError) as ex:
            if retry_fetch:
                raise FetchRetry(str(ex)) from ex
            raise
        _flatten(res_dir, fetched)
        result = json.loads((fetched / "job_result.json").read_text(encoding="utf-8"))
    except FetchRetry:
        raise
    except Exception as ex:  # noqa: BLE001
        result = {"status": "failed", "error": f"fetch: {ex}"}
    has_res = (fetched / "eval" / "results.json").is_file()
    state = "done" if result.get("status") == "done" and has_res else "failed"
    run_dir = cfg.runs_dir / e["run"]
    note = result.get("error", "") or ""
    if has_res:  # partial scores are still worth keeping next to the run
        merge_into_run(run_dir, fetched, result, job["id"])
        note = f"eval {result.get('eval_status')} -> {_rel(cfg, run_dir)}"
    elif state == "failed":
        note = (note or "eval failed") + f"; evaluate locally: {local_eval_cmd(_rel(cfg, run_dir), e.get('suite'))}"
    used = runner.used_hours(job)
    if job["target"] == "kaggle" and result.get("wall_s"):
        used = float(result["wall_s"]) / 3600 + 0.1
    summary = {"aggregate": result.get("aggregate"), "error": result.get("error"), "wall_s": result.get("wall_s"),
               "eval_status": result.get("eval_status") if has_res else "failed",
               "warnings": list(result.get("warnings") or [])[:5]}
    job = store.update(job["id"], me, state=state, note=note[:200], result=summary, used_h=round(used, 3),
                       ledger_fn=_ledger_settle(job, used))
    print(f"[worker] {job['id']}: eval {state} {result.get('aggregate') or note}")
    parent = None
    if job.get("parent"):
        from .queue import QueueError
        try:
            parent = store.get(job["parent"], sync=False)
            if parent["id"] != job["parent"]:
                parent = None
        except QueueError:
            parent = None
    if parent is not None and has_res:
        parent = store.update(parent["id"], me, owner_check=False, note=f"scored by {job['id']}",
                              result={"aggregate": result.get("aggregate"), "eval_status": result.get("eval_status"),
                                      "local_eval": None}, eval_job=job["id"])
    if (state == "done" and cfg["worker"].get("auto_publish")
            and (result.get("aggregate") or {}).get("complete_suite")):
        from .publish import publish
        try:
            print("[worker] published:", publish(cfg, str(run_dir), push=bool(cfg["worker"].get("auto_push")),
                                                 job=parent or job))
        except Exception as ex:  # noqa: BLE001
            print(f"[worker] publish skipped: {ex}")
    return job


def maybe_spawn(cfg: Config, store, job: dict, run_dir: Path, me: str, result: dict) -> dict | None:
    """After a split train job is fetched: queue its eval (once). None when nothing to do."""
    if job.get("kind") in ("eval", "render") or job.get("mode") != "split" or job.get("eval_job"):
        return None
    if (result.get("aggregate") or {}).get("score") is not None:
        return None  # already scored (e.g. the run was evaluated locally)
    if not (Path(run_dir) / "policy" / "final.pt").is_file():
        print(f"[worker] {job['id']}: no policy/final.pt in {run_dir}; no eval queued")
        return None
    src = {"run_dir": Path(run_dir), "parent": job, "experiment": job["experiment"], "run_id": job["id"],
           "policy": Path(run_dir) / "policy" / "final.pt"}
    ej = make_eval_job(cfg, src, job["target"], auto=True)
    ej = store.submit(ej, by=me)
    store.update(job["id"], me, owner_check=False, note=f"eval queued: {ej['id']}", eval_job=ej["id"])
    print(f"[worker] {job['id']}: trained; eval queued as {ej['id']} ({ej['target']})")
    return ej
