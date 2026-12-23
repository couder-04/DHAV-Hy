"""``xfarm worker``: any laptop can run one. Each tick:

1. return stale claims to the queue;
2. advance this worker's jobs: submit claimed ones, poll running ones, fetch + settle finished ones;
3. claim new jobs for this worker's targets (Kaggle: reserve quota on the best account atomically).
"""

from __future__ import annotations

import datetime as dt
import json
import time
from pathlib import Path

from .config import Config
from .queue import ACTIVE, QueueError, QueueStore, week_key
from .runners import get_runner
from .runners.base import AccountBusy, RunnerError, TransientError, find_result_dir
from .scheduler import choose_account, release, reserve, settle

FULL = 10 ** 6  # "running" count for an account whose push was refused for the session limit


def kaggle_prepare(cfg: Config, accounts: list[dict], running: dict | None = None, notes: list | None = None):
    """Pick + reserve an account at claim time. ``running`` ({name: live sessions}, read from the
    Kaggle API) excludes accounts already at ``kaggle.max_running_kernels``; each pick bumps it."""
    limit = int(cfg["kaggle"].get("max_running_kernels", 2))

    def prepare(job: dict, d: Path):
        if job["target"] != "kaggle":
            return True
        led = QueueStore.read_ledger(d)
        week = week_key()
        free = [a for a in accounts if running is None or running.get(a["name"], 0) < limit]
        need, quota = float(job.get("budget_h", 1.0)), float(cfg["kaggle"].get("weekly_gpu_hours", 30.0))
        pref = [a for a in free if a["name"] == job.get("prefer_account")]  # an eval: its train job's account
        name = (choose_account(pref, led, week, need, quota) if pref else None) or \
            choose_account(free, led, week, need, quota)
        if name is None:  # leave it queued
            if notes is not None and not notes:
                notes.append(_no_account_note(accounts, running or {}, limit, free))
            return False
        reserve(led, week, name, job["id"], float(job.get("budget_h", 1.0)))
        QueueStore.write_ledger(d, led)
        job["kaggle"] = {"account": name, "week": week}
        if running is not None:
            running[name] = running.get(name, 0) + 1
        return True
    return prepare


def _no_account_note(accounts: list[dict], running: dict, limit: int, free: list[dict]) -> str:
    busy = [a["name"] for a in accounts if a.get("enabled", True) and running.get(a["name"], 0) >= limit]
    if busy and not free:
        live = ", ".join(f"{n} ({running[n]} running)" if running[n] < FULL else f"{n} (push refused: session limit)"
                         for n in busy)
        return (f"all {len(busy)} kaggle pool accounts are busy (Kaggle allows {limit} running GPU sessions "
                f"per account): {live}. Kaggle jobs stay queued until a session ends.")
    if busy:
        return (f"kaggle: {', '.join(busy)} at the {limit}-session limit and the other accounts are out of "
                f"weekly GPU quota. Kaggle jobs stay queued.")
    return "kaggle: no pool account has enough weekly GPU quota left for this job. Kaggle jobs stay queued."


def _ledger_settle(job: dict, used: float):
    k = job.get("kaggle") or {}

    def fn(led: dict, _job: dict):
        if k.get("account"):
            settle(led, k["week"], k["account"], job["id"], used)
    return fn


def _ledger_release(job: dict):
    k = job.get("kaggle") or {}

    def fn(led: dict, _job: dict):
        if k.get("account"):
            release(led, k["week"], k["account"], job["id"])
    return fn


def _policy_root(roots: list[Path]) -> Path | None:
    """The shallowest dir under ``roots`` holding ``policy/<final.pt|policy.pt|...>``."""
    from .runjob import has_policy
    hits = []
    for r in roots:
        if r and Path(r).is_dir():
            hits += [q.parent.parent for q in Path(r).rglob("policy/*") if has_policy(q.parent.parent)]
    return min(hits, key=lambda q: len(q.parts)) if hits else None


def _merge_move(src: Path, dst: Path, overwrite: bool = False) -> None:
    """Move ``src``'s contents into ``dst`` without duplicating checkpoints on disk.
    ``overwrite``: files in ``src`` replace same-named files in ``dst`` (a fresh download)."""
    import shutil
    dst.mkdir(parents=True, exist_ok=True)
    for c in sorted(src.iterdir()):
        t = dst / c.name
        if c.is_dir() and t.is_dir():
            _merge_move(c, t, overwrite)
        elif not t.exists():
            shutil.move(str(c), str(t))
        elif overwrite and c.is_file() and t.is_file():
            c.replace(t)
    if not any(src.iterdir()):
        src.rmdir()


def _flatten(res_dir: Path, dest: Path) -> None:
    """Put the fetched run into ``runs/<exp>/<id>/`` exactly once (no ``out/`` copy beside it)."""
    import shutil
    res_dir, dest = Path(res_dir), Path(dest)
    if res_dir.resolve() == dest.resolve():
        return
    fetch_dir = dest / ".fetch"
    if dest.resolve() in res_dir.resolve().parents:  # e.g. dest/.fetch/out from `kaggle kernels output`
        _merge_move(res_dir, dest, overwrite=True)
        if fetch_dir.is_dir():  # what is left: the host's own (truncated) log
            for f in fetch_dir.rglob("*.log"):
                (dest / "logs").mkdir(exist_ok=True)
                f.replace(dest / "logs" / f"host-{f.name}")
            shutil.rmtree(fetch_dir, ignore_errors=True)
    else:  # a local/colab job folder: copy, the source stays
        shutil.copytree(res_dir, dest, dirs_exist_ok=True)


# ---- submitted-but-not-recorded handles -------------------------------------------------
# A push that worked followed by a queue update that failed (network, conflict) must not be
# pushed again: that would start a second Kaggle session. The handle is journaled locally
# first and replayed into the queue on the next tick.
def _journal(cfg: Config) -> Path:
    return cfg.runs_dir / "_pending"


def _claim_at(job: dict) -> str | None:
    """When the current claim started (a retried job gets a new one)."""
    for h in reversed(job.get("history") or []):
        if h.get("state") == "claimed":
            return h.get("at")
    return None


def _journal_put(cfg: Config, job: dict, handle: dict) -> None:
    d = _journal(cfg)
    d.mkdir(parents=True, exist_ok=True)
    (d / f"{job['id']}.json").write_text(json.dumps({"claim_at": _claim_at(job), "handle": handle}),
                                         encoding="utf-8")


def _journal_get(cfg: Config, job: dict) -> dict | None:
    """The journaled handle of *this* claim of the job (an older attempt's is dropped)."""
    p = _journal(cfg) / f"{job['id']}.json"
    try:
        rec = json.loads(p.read_text(encoding="utf-8")) if p.is_file() else None
    except ValueError:
        rec = None
    if rec is None:
        return None
    if rec.get("claim_at") != _claim_at(job):
        p.unlink(missing_ok=True)
        return None
    return rec.get("handle")


def _journal_drop(cfg: Config, job_id: str) -> None:
    (_journal(cfg) / f"{job_id}.json").unlink(missing_ok=True)


def submit_job(cfg: Config, store: QueueStore, job: dict, me: str, runner) -> dict:
    """Submit (or replay a journaled submit) and record ``running``. A failed queue update
    leaves the handle journaled; it is replayed instead of pushing again."""
    handle = _journal_get(cfg, job)
    if handle is None:
        handle = runner.submit(job)
        _journal_put(cfg, job, handle)
    else:
        print(f"[worker] {job['id']}: already submitted ({handle.get('kernel') or handle}); recording it")
    job = store.update(job["id"], me, state="running", remote=handle, submit_attempts=0)
    _journal_drop(cfg, job["id"])
    return job


def _submit_failed(cfg: Config, store: QueueStore, job: dict, me: str, e: Exception) -> None:
    """Transient (network / 429 / 5xx): keep the claim and try again next tick, up to
    ``kaggle.cli_retries`` ticks; anything else fails the job and frees the reservation."""
    n = int(job.get("submit_attempts") or 0) + 1
    if isinstance(e, TransientError) and n < max(2, int(cfg["kaggle"].get("cli_retries", 3))):
        print(f"[worker] submit {job['id']}: transient error, retrying next tick ({n}): {str(e)[-200:]}")
        store.update(job["id"], me, note=f"submit retry {n}: {str(e)[:150]}", submit_attempts=n)
        return
    print(f"[worker] submit {job['id']} failed: {e}")
    store.update(job["id"], me, state="failed", note=str(e)[:300], ledger_fn=_ledger_release(job))


class FetchRetry(Exception):
    """Outputs could not be downloaded yet: try again later (backoff)."""


def fetch_backoff_min(attempt: int) -> float:
    return float(min(60, 2 ** max(1, attempt)))


def _now() -> dt.datetime:
    return dt.datetime.now(dt.timezone.utc)


def _fetch_due(job: dict) -> bool:
    t = job.get("next_fetch_at")
    if not t:
        return True
    from .queue import parse_ts
    return parse_ts(t) <= _now()


def recover_policy_only(job: dict, dest: Path, roots: list[Path], why: str, prev: dict | None = None) -> dict | None:
    """A run that trained + exported but has no (successful) job_result.json, e.g. run-job segfaulted
    in the in-kernel eval/video stage. Collect it as done without eval; None if there is no policy."""
    import shutil

    from .runjob import artifacts
    src = _policy_root([*roots, dest])
    if src is None:
        return None
    if src.resolve() != dest.resolve():
        if dest.resolve() in src.resolve().parents:  # e.g. dest/out from `kaggle kernels output`
            _merge_move(src, dest)
        else:
            shutil.copytree(src, dest, dirs_exist_ok=True)
    prev = prev or {}
    res = {**{k: v for k, v in prev.items() if k not in ("traceback",)},
           "job_id": job["id"], "experiment": job["experiment"], "profile": job.get("profile", "default"),
           "commit": job.get("commit"), "status": "done", "eval_status": "failed", "recovered": True,
           "warnings": [*prev.get("warnings", []), f"collected without eval: {why}"],
           "artifacts": artifacts(dest)}
    ts = dest / "train_summary.json"
    if "train" not in res and ts.is_file():
        try:
            res["train"] = json.loads(ts.read_text(encoding="utf-8"))
        except ValueError:
            pass
    for k in ("aggregate", "suite_version", "envsuite_version"):
        res.pop(k, None)
    (dest / "job_result.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    return res


def _rel(cfg: Config, p: Path) -> str:
    try:
        return Path(p).resolve().relative_to(Path(cfg.root).resolve()).as_posix()
    except ValueError:
        return str(p)


def eval_status_of(result: dict) -> str:
    """ok / no_video / failed / skipped; results from xfarm < 0.3.1 have no eval_status."""
    st = result.get("eval_status")
    if st == "deferred":  # split mode: scored by a separate eval job
        return "deferred"
    if st == "pending":  # run-job was killed during checks/eval
        return "failed"
    return st or ("ok" if result.get("aggregate") else "failed")


def finish(cfg: Config, store: QueueStore, job: dict, me: str, runner, outcome: str,
           retry_fetch: bool = False) -> dict:
    """Fetch outputs into ``runs/<exp>/<id>/`` and settle the job.

    ``done`` = trained + exported (``job_result.json`` status done, or a policy on disk with no
    usable job_result: collected without eval). Eval problems are warnings, not failures; the
    note and log then say how to evaluate locally.
    """
    if job.get("kind") == "render":  # videos only: no scores, no publish
        from .render import finish_render
        return finish_render(cfg, store, job, me, runner, outcome, retry_fetch)
    if job.get("kind") == "eval":  # scores merged into the train job's run folder
        from .evaljob import finish_eval
        return finish_eval(cfg, store, job, me, runner, outcome, retry_fetch)
    from .runjob import local_eval_cmd
    dest = cfg.runs_dir / job["experiment"] / job["id"]
    result: dict = {}
    cf = (job.get("remote") or {}).get("collect_from")
    roots = [Path(cf)] if cf else []
    try:
        try:
            res_dir = (find_result_dir(Path(cf), job["id"]) if cf and job["target"] != "colab"
                       else runner.fetch(job, dest))
        except (TransientError, OSError) as e:  # download problem, not a result problem
            if retry_fetch and _policy_root([*roots, dest]) is None:
                raise FetchRetry(str(e)) from e
            raise
        _flatten(res_dir, dest)
        result = json.loads((dest / "job_result.json").read_text(encoding="utf-8"))
        if result.get("status") != "done":
            why = f"job_result status {result.get('status')}: {result.get('error', '')}"[:300]
            if (dest / "train_summary.json").is_file():  # training finished; something after it failed
                result = recover_policy_only(job, dest, roots, why, prev=result) or result
    except FetchRetry:  # not downloaded yet: the tick backs off and tries again
        raise
    except Exception as e:  # noqa: BLE001
        result = (recover_policy_only(job, dest, roots, f"no job_result.json ({e})")
                  or {"status": "failed", "error": f"fetch: {e}"})
    state = "done" if result.get("status") == "done" else "failed"
    ev = eval_status_of(result) if state == "done" else None
    warnings = list(result.get("warnings") or [])
    note = result.get("error", "") or ""
    local = None
    if state == "done" and ev == "deferred":
        note = "trained; eval runs as a separate job"
    elif state == "done" and ev != "ok":
        if ev in ("failed", "skipped", "partial"):
            local = local_eval_cmd(_rel(cfg, dest), cfg["envsuite"].get("suite_version"))
        note = f"done with warnings: eval {ev}" + (f"; run `{local}`" if local else "")
    elif state == "done" and warnings:
        note = "done with warnings: " + "; ".join(warnings)
    used = runner.used_hours(job)
    if job.get("state") == "failed" and job.get("used_h") is not None:
        used = float(job["used_h"])  # re-collecting a job that was already settled
    elif job["target"] == "kaggle" and result.get("wall_s"):
        used = float(result["wall_s"]) / 3600 + 0.1  # + install/boot overhead
    job = store.update(job["id"], me, state=state, note=note[:200],
                       result={"aggregate": result.get("aggregate"), "error": result.get("error"),
                               "wall_s": result.get("wall_s"), "eval_status": ev, "warnings": warnings[:5],
                               "local_eval": local}, used_h=round(used, 3),
                       ledger_fn=_ledger_settle(job, used))
    if state == "done" and ev == "deferred":
        print(f"[worker] {job['id']}: trained (split mode) -> {_rel(cfg, dest)}")
    elif state == "done" and ev != "ok":
        print(f"[worker] {job['id']}: done with warnings (eval {ev}) -> {_rel(cfg, dest)}")
        for w in warnings:
            print(f"[worker]   {w}")
        if ev in ("failed", "skipped", "partial"):
            print(f"[worker]   policy collected without a complete eval; evaluate it locally:\n[worker]   {local}")
    else:
        print(f"[worker] {job['id']}: {state} {result.get('aggregate') or result.get('error', '')}")
    if state == "done" and cfg["worker"].get("auto_publish") and (result.get("aggregate") or {}).get("complete_suite"):
        from .publish import publish
        try:
            print("[worker] published:", publish(cfg, str(dest), push=bool(cfg["worker"].get("auto_push")), job=job))
        except Exception as e:  # noqa: BLE001
            print(f"[worker] publish skipped: {e}")
    if state == "done" and job.get("mode") == "split":
        from .evaljob import maybe_spawn
        try:
            ej = maybe_spawn(cfg, store, job, dest, me, result)
            if ej is not None:
                job = store.get(job["id"], sync=False)
        except Exception as e:  # noqa: BLE001 - the train job is settled either way
            print(f"[worker] {job['id']}: could not queue its eval ({e}); run `xfarm eval {job['id']}`")
    return job


def tick(cfg: Config, store: QueueStore, targets: list[str], me: str, accounts: list[dict] | None = None,
         runners: dict | None = None, running: dict | None = None) -> dict:
    """``running`` ({account: live Kaggle sessions}) is read from the Kaggle API when omitted."""
    runners = runners or {}

    def R(t):
        if t not in runners:
            runners[t] = get_runner(t, cfg)
        return runners[t]

    stats = {"requeued": store.requeue_stale(me, float(cfg["queue"].get("stale_claim_min", 45))),
             "submitted": [], "finished": [], "claimed": []}
    for job in store.list_jobs(sync=False):
        if job["state"] not in ACTIVE or job.get("claimed_by") != me:
            continue
        r = R(job["target"])
        try:
            if job["state"] == "claimed":
                try:
                    submit_job(cfg, store, job, me, r)
                except AccountBusy as e:
                    _requeue_busy(store, job, me, e, running)
                    continue
                except (RunnerError, OSError) as e:
                    _submit_failed(cfg, store, job, me, e)
                    continue
                stats["submitted"].append(job["id"])
            elif not _fetch_due(job):
                store.update(job["id"], me)  # heartbeat; outputs are retried later
            else:
                outcome = r.poll(job)
                if outcome == "running":
                    store.update(job["id"], me)  # heartbeat
                else:
                    try:
                        finish(cfg, store, job, me, r, outcome,
                               retry_fetch=int(job.get("fetch_attempts") or 0) < int(cfg["kaggle"].get("fetch_retries", 6)))
                    except FetchRetry as e:
                        n = int(job.get("fetch_attempts") or 0) + 1
                        wait = fetch_backoff_min(n)
                        print(f"[worker] {job['id']}: outputs not downloaded ({str(e)[-200:]}); retry {n} in {wait:.0f} min")
                        store.update(job["id"], me, fetch_attempts=n, note=f"fetch retry {n}: {str(e)[:150]}",
                                     next_fetch_at=(_now() + dt.timedelta(minutes=wait)).strftime("%Y-%m-%dT%H:%M:%SZ"))
                        continue
                    stats["finished"].append(job["id"])
        except (RunnerError, OSError, QueueError) as e:
            print(f"[worker] {job['id']}: {e}")

    jobs = store.list_jobs(sync=False)
    active = sum(1 for j in jobs if j["state"] in ACTIVE and j.get("claimed_by") == me)
    max_active = int(cfg["worker"].get("max_active", 4))
    if (running is None and accounts and "kaggle" in targets and active < max_active
            and cfg["kaggle"].get("check_running", True)
            and any(j["state"] == "queued" and j["target"] == "kaggle" for j in jobs)):
        busy_fn = getattr(R("kaggle"), "busy_accounts", None)
        running = busy_fn(accounts) if busy_fn else None  # one API pass per tick, before claiming
    notes: list[str] = []
    if (accounts and "kaggle" in targets and active < max_active
            and cfg["kaggle"].get("check_starter_access", True)
            and any(j["state"] == "queued" and j["target"] == "kaggle" for j in jobs)):
        blocked_fn = getattr(R("kaggle"), "starter_blocked", None)
        blocked = blocked_fn(accounts) if blocked_fn else {}
        if blocked:
            accounts = [a for a in accounts if a["name"] not in blocked]
            if not accounts:
                notes.append(f"kaggle: no pool account can see the starter dataset "
                             f"({', '.join(sorted(blocked))} skipped). Kaggle jobs stay queued.")
    prepare = kaggle_prepare(cfg, accounts, running, notes) if accounts is not None and "kaggle" in targets else None
    usable = [t for t in targets if t != "kaggle" or accounts]
    bounces = 0
    while active < max_active and usable and bounces <= len(accounts or []):
        job = store.claim(me, usable, prepare=prepare)
        if not job:
            break
        stats["claimed"].append(job["id"])
        active += 1
        try:
            submit_job(cfg, store, job, me, R(job["target"]))
            stats["submitted"].append(job["id"])
        except AccountBusy as e:  # live check / push said the account is full: try the next one
            _requeue_busy(store, job, me, e, running)
            stats["claimed"].remove(job["id"])
            active -= 1
            bounces += 1
        except (RunnerError, OSError) as e:
            _submit_failed(cfg, store, job, me, e)
        except Exception as e:  # noqa: BLE001
            print(f"[worker] submit {job['id']} failed: {e}")
            if _journal_get(cfg, job) is None:  # never fail a job whose push went through
                store.update(job["id"], me, state="failed", note=str(e)[:300], ledger_fn=_ledger_release(job))
    for n in notes:
        print(f"[worker] {n}")
    if notes:
        stats["notes"] = notes
    return stats


def _requeue_busy(store: QueueStore, job: dict, me: str, e: AccountBusy, running: dict | None) -> None:
    """The account turned out to be at its session limit: release the reservation, re-queue the job."""
    print(f"[worker] {job['id']}: {e} -> back to the queue for another account")
    if running is not None:
        running[e.account] = FULL  # treat as full for the rest of this tick
    store.update(job["id"], me, state="queued", note=str(e)[:200], ledger_fn=_ledger_release(job), kaggle=None)


def run_worker(cfg: Config, targets: list[str] | None = None, once: bool = False) -> None:
    targets = targets or list(cfg["worker"].get("targets") or ["kaggle"])
    me = cfg.worker_name
    store = QueueStore.from_config(cfg)
    accounts = None
    if "kaggle" in targets:
        from .pool import Pool
        accounts = Pool(cfg.get_path("kaggle", "pool_file")).accounts()
        print(f"[worker] kaggle pool: {len(accounts)} enabled accounts")
    runners: dict = {}
    print(f"[worker] {me} serving {targets} on {store.remote} ({store.branch})")
    while True:
        st = tick(cfg, store, targets, me, accounts, runners)
        if any(st.values()):
            print(f"[worker] {time.strftime('%H:%M:%S')} {st}")
        if once:
            return
        time.sleep(float(cfg["worker"].get("poll_s", 120)))


def refresh_running(cfg, store, me: str, runner_fn=None) -> dict:
    """``xfarm status``: poll each running remote job once, so a Kaggle kernel that already
    ended (ERROR/COMPLETE) is not shown as running. Jobs claimed by this machine are finished
    here (outputs fetched, state -> done/failed, the same path as a worker tick); jobs claimed by
    another worker are only reported (its owner must finish them). Returns {job_id: note}."""
    runners: dict = {}

    def R(t):
        if t not in runners:
            runners[t] = (runner_fn or get_runner)(t, cfg)
        return runners[t]

    notes: dict = {}
    for job in store.list_jobs(sync=False):
        if job["state"] != "running" or not job.get("remote"):
            continue
        mine = job.get("claimed_by") == me
        if mine and not _fetch_due(job):
            notes[job["id"]] = "outputs fetch retry pending"
            continue
        try:
            outcome = R(job["target"]).poll(job)
        except Exception as e:  # noqa: BLE001 - status must always print
            notes[job["id"]] = f"remote poll failed: {str(e)[:120]}"
            continue
        if outcome == "running":
            continue
        if not mine:
            notes[job["id"]] = (f"remote ended ({outcome}); claimed by {job.get('claimed_by') or '?'}: "
                                f"run `xfarm worker --once` there")
            continue
        try:
            finish(cfg, store, job, me, R(job["target"]), outcome,
                   retry_fetch=int(job.get("fetch_attempts") or 0) < int(cfg["kaggle"].get("fetch_retries", 6)))
            notes[job["id"]] = f"refreshed: remote {outcome}"
        except FetchRetry as e:
            n = int(job.get("fetch_attempts") or 0) + 1
            wait = fetch_backoff_min(n)
            store.update(job["id"], me, fetch_attempts=n, note=f"fetch retry {n}: {str(e)[:150]}",
                         next_fetch_at=(_now() + dt.timedelta(minutes=wait)).strftime("%Y-%m-%dT%H:%M:%SZ"))
            notes[job["id"]] = f"remote {outcome}; outputs not downloaded yet (retry in {wait:.0f} min)"
        except Exception as e:  # noqa: BLE001
            notes[job["id"]] = f"remote {outcome}; refresh failed: {str(e)[:120]}"
    return notes
