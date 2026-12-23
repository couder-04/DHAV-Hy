"""Building job records and the submit / promote flows."""

from __future__ import annotations

import json
from pathlib import Path

from . import gitutil
from .config import Config
from .experiment import apply_profile, load
from .queue import QueueStore, new_job_id
from .results import baseline_entry, gate, load_entries


def make_job(cfg: Config, name: str, target: str | None = None, profile: str = "default") -> dict:
    exp, files = load(cfg, name)
    eff = apply_profile(exp, profile)
    target = target or eff["compute"]["target"]
    budget = float(eff["budget"]["gpu_hours"])
    if target == "kaggle":
        budget = min(budget, float(cfg["kaggle"].get("max_session_hours", 11.5)))
    commit = gitutil.head_commit(cfg.root)
    from .runjob import train_mode
    mode = train_mode(cfg)
    tl = eff["budget"].get("time_limit_min")
    if not tl and target == "kaggle":
        if mode == "split":  # the eval is its own job: the session is all training (+ export)
            reserve = 0.0
        else:  # combined: the eval runs in the same session, keep time for it
            reserve = eff["eval"].get("reserve_min")
            reserve = float(cfg["kaggle"].get("eval_reserve_min", 90) if reserve is None else reserve)
        tl = max(10.0, budget * 60 - 20 - reserve)
    return {"id": new_job_id(name), "experiment": name, "target": target, "profile": profile, "mode": mode,
            "commit": commit, "files": files, "budget_h": budget, "time_limit_min": tl}


def code_warnings(cfg: Config) -> list[str]:
    w = []
    if gitutil.head_commit(cfg.root) is None:
        w.append("not a git checkout: remote runs install xfarm from the commit, so commit + push first")
    elif gitutil.is_dirty(cfg.root):
        out = gitutil.git("status", "--porcelain", "--", "xfarm", "pyproject.toml", cwd=cfg.root)
        if out:
            w.append("uncommitted changes in xfarm/ or pyproject.toml are NOT used by remote runs")
    return w


def submit(cfg: Config, name: str, target: str | None = None, profile: str = "default",
           dry_run: bool = False, store: QueueStore | None = None, force: bool = False) -> dict:
    job = make_job(cfg, name, target, profile)
    if force:
        job["force_specs"] = True
    if dry_run:
        from .runners import get_runner
        job["remote"] = get_runner(job["target"], cfg).submit(job, dry_run=True)
        return job
    store = store or QueueStore.from_config(cfg)
    return store.submit(job, by=cfg.worker_name)


def latest_full_run(cfg: Config, name: str) -> Path | None:
    best = None
    for p in sorted(cfg.runs_dir.glob(f"{name}/*/eval/results.json")):
        res = json.loads(p.read_text(encoding="utf-8"))
        if res["aggregate"].get("complete_suite", True):
            best = p.parent.parent
    return best


def check_gate(cfg: Config, name: str, run_dir: Path | None = None) -> tuple[bool, str, dict]:
    run_dir = run_dir or latest_full_run(cfg, name)
    if run_dir is None:
        return False, f"no full-suite evaluated run for {name!r} under {cfg.runs_dir / name} (smoke runs don't count)", {}
    cand = json.loads((run_dir / "eval" / "results.json").read_text(encoding="utf-8"))
    g = cfg["gate"]
    base_res = None
    if g.get("baseline") and g["baseline"] != "leaderboard":
        bp = Path(g["baseline"])
        bp = bp if bp.is_absolute() else cfg.root / bp
        base_res = json.loads(bp.read_text(encoding="utf-8"))
    else:
        from .publish import bench_dir
        try:
            be = baseline_entry(load_entries(bench_dir(cfg)), exclude_experiment=name,
                                suite_version=cand.get("suite_version"))
            base_res = be["results"] if be else None
        except Exception as e:  # noqa: BLE001
            return False, f"cannot read baseline: {e}", {}
    ok, why = gate(cand, base_res, g.get("margin_abs", 0.0), g.get("margin_rel", 0.02), g.get("allow_extra_falls", 0),
                   g.get("require_suite_gate", True))
    return ok, why, {"run_dir": str(run_dir), "candidate": cand["aggregate"],
                     "baseline": (base_res or {}).get("aggregate"),
                     "candidate_rank_key": (cand.get("selection") or {}).get("rank_key"),
                     "baseline_rank_key": ((base_res or {}).get("selection") or {}).get("rank_key")}
