"""``xfarm publish <run>``: copy results.json + meta.json into the benchmarks clone,
regenerate LEADERBOARD.md/.csv and commit locally. Pushes only with ``--push``.

Concurrent publishers: the clone is synced with origin (fetch + fast-forward/rebase) before
the run is copied, so the leaderboard is always regenerated from everyone's runs. If the
push is still rejected (someone pushed in between), the local commit is dropped and the
sync/copy/regenerate/commit/push cycle is retried up to ``PUSH_RETRIES`` times. Never forces."""

from __future__ import annotations

import datetime as dt
import json
from pathlib import Path

import yaml

from . import gitutil
from .artifacts import MAX_GIT_BYTES, stash
from .config import Config
from .results import leaderboard_csv, render_leaderboard


class PublishError(RuntimeError):
    pass


PUSH_RETRIES = 3
GENERATED = ("LEADERBOARD.md", "LEADERBOARD.csv", "LEADERBOARD_SPEED.md", "LEADERBOARD_SPEED.csv")
_REJECTED = ("rejected", "non-fast-forward", "fetch first", "failed to update ref", "stale info",
             "cannot lock ref")


def _branch(bench: Path) -> str | None:
    b = gitutil.git("rev-parse", "--abbrev-ref", "HEAD", cwd=bench)
    return None if b == "HEAD" else b


def sync_with_origin(bench: Path) -> bool:
    """Fetch origin and bring the local branch on top of ``origin/<branch>`` (fast-forward,
    else rebase; local unpushed commits are kept, conflicts in the generated leaderboard files
    do not matter because they are regenerated right after). False if there is no origin or
    no remote branch yet (nothing to sync)."""
    if not (bench / ".git").exists() or not gitutil.origin_url(bench):
        return False
    br = _branch(bench)
    if br is None:
        raise PublishError(f"{bench} is on a detached HEAD; check out the main branch first")
    try:
        gitutil.git("fetch", "-q", "origin", cwd=bench)
    except gitutil.GitError as e:
        raise PublishError(f"cannot fetch the benchmarks repo: {e}") from e
    ref = f"origin/{br}"
    if not gitutil.ok("rev-parse", "--verify", "-q", ref, cwd=bench):
        return False  # empty remote: first publish
    if gitutil.ok("merge", "--ff-only", "-q", ref, cwd=bench):
        return True
    try:  # local unpushed commits: replay them on top of origin
        gitutil.git("rebase", "-q", "--autostash", "-X", "theirs", ref, cwd=bench)
    except gitutil.GitError as e:
        gitutil.ok("rebase", "--abort", cwd=bench)
        raise PublishError(f"cannot rebase {bench} onto {ref}; resolve it by hand ({e})") from e
    return True


def write_speed_board(bench: Path, ents: list[dict]) -> None:
    """The speed board needs a dhav-envsuite with farm_speed@2. With an older one, say so and leave the files as they were:
    publishing a run must never fail because of it."""
    from .speedboard import render_speed, speed_csv
    try:
        md, csv_text = render_speed(ents), speed_csv(ents)
    except RuntimeError as e:
        print(f"warning: speed leaderboard not updated: {e}")
        return
    (bench / "LEADERBOARD_SPEED.md").write_text(md, encoding="utf-8")
    (bench / "LEADERBOARD_SPEED.csv").write_text(csv_text, encoding="utf-8")


def _write_and_commit(bench: Path, dest: Path, res: dict, meta: dict, msg: str) -> bool:
    """Copy the run, regenerate LEADERBOARD.md/.csv from every run in the clone, commit."""
    from .results import load_entries
    dest.mkdir(parents=True, exist_ok=True)
    (dest / "results.json").write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    (dest / "meta.json").write_text(json.dumps(meta, indent=2, default=str) + "\n", encoding="utf-8")
    ents = load_entries(bench)
    (bench / "LEADERBOARD.md").write_text(render_leaderboard(ents), encoding="utf-8")
    (bench / "LEADERBOARD.csv").write_text(leaderboard_csv(ents), encoding="utf-8")
    write_speed_board(bench, ents)
    for f in dest.iterdir():
        if f.stat().st_size > MAX_GIT_BYTES:
            raise PublishError(f"{f} > 50 MB; refusing to commit")
    if not (bench / ".git").exists():
        return False
    generated = [g for g in GENERATED if (bench / g).exists()]  # the speed board is skipped on old envsuites
    return gitutil.commit_all(bench, msg, paths=[dest.relative_to(bench).as_posix(), *generated])


def _push(bench: Path) -> str | None:
    """Push HEAD to origin (never forced). None on success, the error text on a rejection
    (someone else pushed first); other failures (auth, network) raise."""
    try:
        gitutil.git("push", "-q", "origin", "HEAD", cwd=bench)
        return None
    except gitutil.GitError as e:
        if any(w in str(e).lower() for w in _REJECTED):
            return str(e)
        raise PublishError(f"push failed: {e}") from e


def bench_dir(cfg: Config) -> Path:
    p = cfg.get_path("paths", "benchmarks_clone")
    if not p or not p.is_dir():
        raise PublishError(f"benchmarks clone not found at {p}; `git clone` it and set paths.benchmarks_clone")
    return p


def find_run(cfg: Config, run: str) -> Path:
    """``run`` = path, ``<experiment>/<run_id>``, or a (prefix of a) run id under runs/."""
    p = Path(run)
    if (p / "job_result.json").is_file():
        return p
    cand = cfg.runs_dir / run
    if (cand / "job_result.json").is_file():
        return cand
    hits = [q.parent for q in cfg.runs_dir.glob("*/*/job_result.json")
            if q.parent.name.startswith(run) and not q.parts[-3].startswith("_")]
    if len(hits) == 1:
        return hits[0]
    raise PublishError(f"run {run!r} not found ({len(hits)} matches) under {cfg.runs_dir}")


def sanitize_results(res: dict) -> dict:
    res = json.loads(json.dumps(res))
    pol = res.get("policy") or {}
    if pol.get("path"):
        pol["path"] = Path(str(pol["path"]).replace("\\", "/")).name  # no local paths in public files
    cl = (res.get("suite_config") or {}).get("command_limits") or {}
    if isinstance(cl.get("source"), str) and ("/" in cl["source"] or "\\" in cl["source"]):
        cl["source"] = Path(cl["source"].replace("\\", "/")).name
    org = res.get("orgcheck")
    if isinstance(org, dict):  # unscored organiser sweep: numbers only (errors can carry local paths)
        # numbers only: errors can carry local paths, and "dir" is the machine's output folder
        res["orgcheck"] = {k: v for k, v in org.items() if k not in ("error", "reason", "dir")}
    return res


MIN_SEEDS = 3


def publish_problems(res: dict, jr: dict | None = None) -> list[str]:
    """Why a result may not go on the leaderboard: a partial suite (smoke), a run cut short by
    the eval time budget, or fewer than ``MIN_SEEDS`` seeds (frozen suite: 0, 1, 2)."""
    jr, agg = jr or {}, res.get("aggregate") or {}
    out = []
    if not agg.get("complete_suite", True):
        out.append("partial suite (smoke?)")
    if res.get("incomplete") or jr.get("eval_incomplete") or jr.get("eval_status") == "partial":
        why = (res.get("incomplete") or {}).get("reason") or "eval stopped at its time budget"
        out.append(f"incomplete evaluation ({why})")
    seeds = res.get("seeds")
    if seeds is None:
        seeds = [res["seed"]] if "seed" in res else []
    if len(set(seeds)) < MIN_SEEDS:
        out.append(f"{len(set(seeds))} seed(s) {sorted(set(seeds))}; the leaderboard needs >= {MIN_SEEDS}")
    return out


def publish(cfg: Config, run: str, push: bool = False, allow_partial: bool = False, job: dict | None = None) -> dict:
    run_dir = find_run(cfg, run)
    jr = json.loads((run_dir / "job_result.json").read_text(encoding="utf-8"))
    rp = run_dir / "eval" / "results.json"
    if jr.get("status") != "done" or not rp.is_file():
        raise PublishError(f"{run_dir} has no successful evaluation (status={jr.get('status')})")
    res = json.loads(rp.read_text(encoding="utf-8"))
    if "orgcheck" not in res and isinstance(jr.get("orgcheck"), dict):
        res["orgcheck"] = jr["orgcheck"]
    res = sanitize_results(res)
    if not allow_partial:
        problems = publish_problems(res, jr)
        if problems:
            raise PublishError("not publishable: " + "; ".join(problems) + " (use --allow-partial to force)")
    exp, run_id = jr["experiment"], run_dir.name
    bench = bench_dir(cfg)
    dest = bench / "runs" / exp / run_id
    exp_cfg = {}
    cp = run_dir / "experiment" / "config.yaml"
    if cp.is_file():
        exp_cfg = yaml.safe_load(cp.read_text(encoding="utf-8"))
    job = job or {}
    meta = {
        "experiment": exp, "run_id": run_id, "job_id": jr.get("job_id"), "profile": jr.get("profile"),
        "git_commit": jr.get("commit") or job.get("commit"), "compute": job.get("target") or jr.get("target")
        or (exp_cfg.get("compute") or {}).get("target"),
        "submitted_by": job.get("submitted_by"), "envsuite_version": res.get("envsuite_version"),
        "suite_version": res.get("suite_version"), "xfarm_version": jr.get("xfarm_version"),
        "train": {k: (jr.get("train") or {}).get(k) for k in ("iterations", "num_envs", "device", "train_seconds")},
        "config": exp_cfg,
        "artifacts": stash(cfg, run_dir, exp, run_id,
                           colab_dir=(job.get("remote") or {}).get("drive_dir_rel")),
        "published": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    msg = f"results: {exp}/{run_id} score={res['aggregate']['score']}"
    sync_with_origin(bench)
    committed = _write_and_commit(bench, dest, res, meta, msg)
    pushed, attempts = False, 0
    if push and (bench / ".git").exists():
        for attempt in range(PUSH_RETRIES + 1):
            attempts = attempt + 1
            err = _push(bench)
            if err is None:
                pushed = True
                break
            if attempt == PUSH_RETRIES:
                raise PublishError(f"push rejected {attempts} times (busy leaderboard?); the commit is kept "
                                   f"locally, rerun `xfarm publish {exp}/{run_id} --push` ({err})")
            if committed:  # drop our commit, take origin's, redo it on top
                gitutil.git("reset", "-q", "--keep", "HEAD~1", cwd=bench)
            sync_with_origin(bench)
            committed = _write_and_commit(bench, dest, res, meta, msg) or committed
    return {"dest": str(dest), "committed": committed, "pushed": bool(pushed and committed),
            "push_attempts": attempts, "score": res["aggregate"]["score"]}
