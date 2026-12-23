"""``xfarm render``: videos of chosen scenarios for a finished run, on demand (after its eval).

The eval films only the dash scenarios by default (``eval.video_scenarios: dash``) to stay
fast. ``xfarm render <run> --scenarios a,b [--seed N]`` re-runs just those scenarios with the
run's policy (the same file the eval scored: ``policy/final.pt``, else ``policy.pt`` / ``.onnx``),
films them and writes ``<run>/renders/<scenario>_s<seed>.mp4`` plus ``renders/index.json``.
Scores are never touched: nothing is written to ``eval/`` or ``job_result.json``.

Where it runs: ``--target local`` (default; this machine) or ``kaggle`` / ``colab`` (a small
queued job: the policy is shipped inside the job, a worker runs it and collects the videos).
Upload: the videos are copied into the shared Drive folder (``drive.local_path``, Google
Drive for desktop, or the mounted ``drive.colab_root`` on Colab) under
``runs/<exp>/<run_id>/renders/``, the layout ``xfarm publish`` uses. No link or folder id is
stored; without a Drive folder on the machine the videos stay in ``<run>/renders/``.
"""

from __future__ import annotations

import base64
import datetime as dt
import io
import json
import shutil
import tarfile
from pathlib import Path

from .config import Config, is_placeholder

RENDERS = "renders"


class RenderError(RuntimeError):
    pass


def suite_of(run_dir: Path | None, cfg: Config | None = None) -> str | None:
    """The suite the run was scored on (its eval/results.json), else the pinned one."""
    if run_dir is not None:
        for p in (Path(run_dir) / "eval" / "results.json", Path(run_dir) / "job_result.json"):
            try:
                v = json.loads(p.read_text(encoding="utf-8")).get("suite_version")
            except (OSError, ValueError):
                continue
            if v:
                return v
    return (cfg["envsuite"].get("suite_version") if cfg is not None else None) or None


def suite_scenarios(suite: str | None) -> list[str]:
    from envsuite.suites import get_profile
    return list(get_profile(suite).env_ids)


def parse_scenarios(text: str | list | None, valid: list[str]) -> list[str]:
    """``a,b`` -> ``[a, b]``, checked against the frozen suite (``all`` = every scenario)."""
    if not text:
        raise RenderError("name the scenarios to film: --scenarios a,b (see --list)")
    names = [s.strip() for s in (text.split(",") if isinstance(text, str) else text) if s and s.strip()]
    if names == ["all"]:
        return list(valid)
    bad = [s for s in names if s not in valid]
    if bad:
        raise RenderError(f"unknown scenario(s) {', '.join(bad)}; this run's suite has: {', '.join(valid)}")
    return list(dict.fromkeys(names))


def video_name(scenario: str, seed: int) -> str:
    return f"{scenario}_s{int(seed)}.mp4"


# ---- shipping the policy to a remote render job ------------------------------------------
def pack_policy(run_dir: Path) -> dict:
    """The scored policy file + its yaml sidecars (deploy.yaml carries the command limits),
    as a base64 tar.gz small enough to travel inside the job (a few hundred kB)."""
    from .evaluate import find_policy
    pol = find_policy(Path(run_dir))
    files = [pol] + sorted(p for p in pol.parent.glob("*.yaml") if p.is_file())
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as t:
        for f in files:
            t.add(str(f), arcname=f.name)
    return {"file": pol.name, "tgz_b64": base64.b64encode(buf.getvalue()).decode()}


def unpack_policy(packed: dict, dest: Path) -> Path:
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    with tarfile.open(fileobj=io.BytesIO(base64.b64decode(packed["tgz_b64"])), mode="r:gz") as t:
        for m in t.getmembers():
            if not m.isfile() or "/" in m.name or m.name.startswith(".."):
                raise RenderError(f"unexpected entry {m.name!r} in the shipped policy")
            with t.extractfile(m) as src, open(dest / m.name, "wb") as out:  # type: ignore[union-attr]
                shutil.copyfileobj(src, out)
    return dest / packed["file"]


# ---- rendering ---------------------------------------------------------------------------
def render_videos(policy: Path, scenarios: list[str], out_dir: Path, *, seed: int = 0, suite: str | None = None,
                  timeout_min: float | None = 60, workers="auto", run_isolated=None, log=print) -> dict:
    """Film ``scenarios`` (one episode each, seed ``seed``: the same rollout as the eval's
    episode with that seed) into ``out_dir/<scenario>_s<seed>.mp4``. Runs in a child process
    (a GL crash cannot take the caller down). The scores of this rollout are thrown away."""
    if run_isolated is None:
        from .safe_eval import run_isolated
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    work = out_dir / "_work"
    shutil.rmtree(work, ignore_errors=True)
    r = run_isolated(Path(policy), work, suite=suite, scenarios=list(scenarios), seed=int(seed), video=True,
                     episodes=1, timeout_min=timeout_min, workers=workers, video_scenarios=list(scenarios), log=log)
    made, missing = [], []
    for s in scenarios:
        v = work / "videos" / f"{s}.mp4"
        if r.get("video") and v.is_file() and v.stat().st_size > 0:
            v.replace(out_dir / video_name(s, seed))
            made.append(video_name(s, seed))
        else:
            missing.append(s)
    shutil.rmtree(work, ignore_errors=True)  # its results.json is a throwaway, never a score
    rec = {"created": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), "seed": int(seed),
           "suite": suite, "scenarios": list(scenarios), "videos": made, "missing": missing,
           "gl": r.get("gl"), "status": "ok" if not missing else ("partial" if made else "failed")}
    if missing:
        rec["error"] = r.get("error") or ("rendering unavailable (scores ran without video)"
                                          if r.get("eval_status") == "no_video" else "no video written")
    _index(out_dir, rec)
    return rec


def _index(out_dir: Path, rec: dict) -> None:
    p = Path(out_dir) / "index.json"
    try:
        idx = json.loads(p.read_text(encoding="utf-8")) if p.is_file() else {"renders": []}
    except ValueError:
        idx = {"renders": []}
    idx["renders"].append(rec)
    p.write_text(json.dumps(idx, indent=2), encoding="utf-8")


# ---- Drive -------------------------------------------------------------------------------
def drive_rel_of(exp: str, run_id: str) -> str:
    """The run's folder in the shared Drive, the layout ``xfarm publish`` copies to."""
    from .artifacts import drive_rel
    return drive_rel(exp, run_id)


def drive_root(cfg: Config) -> Path | None:
    """The Drive folder reachable as files here: ``drive.local_path`` (Drive for desktop),
    else the mounted ``drive.colab_root`` (on Colab). None: no Drive on this machine."""
    d = cfg["drive"]
    lp = d.get("local_path")
    if lp and not is_placeholder(lp):
        return Path(lp).expanduser()
    cr = d.get("colab_root")
    if cr and not is_placeholder(cr) and Path(cr).parent.is_dir():
        return Path(cr)
    return None


def upload(cfg: Config, files: list[Path], rel: str) -> dict:
    root = drive_root(cfg)
    if root is None:
        return {"uploaded": False, "why": "no Drive folder on this machine: set drive.local_path "
                                          "(Google Drive for desktop) in config/xfarm.yaml"}
    dest = root / rel / RENDERS
    dest.mkdir(parents=True, exist_ok=True)
    for f in files:
        shutil.copy2(f, dest / Path(f).name)
    return {"uploaded": True, "drive_path": f"{rel}/{RENDERS}", "files": [Path(f).name for f in files]}


# ---- the command -------------------------------------------------------------------------
def render_run(cfg: Config, run: str, scenarios, seed: int = 0, do_upload: bool = True,
               timeout_min: float | None = 60, workers="auto", run_isolated=None, log=print) -> dict:
    from .publish import find_run
    run_dir = find_run(cfg, run)
    suite = suite_of(run_dir, cfg)
    names = parse_scenarios(scenarios, suite_scenarios(suite))
    from .evaluate import find_policy
    rec = render_videos(find_policy(run_dir), names, run_dir / RENDERS, seed=seed, suite=suite,
                        timeout_min=timeout_min, workers=workers, run_isolated=run_isolated, log=log)
    rec["run"] = str(run_dir)
    if do_upload and rec["videos"]:
        exp = json.loads((run_dir / "job_result.json").read_text(encoding="utf-8")).get("experiment") \
            or run_dir.parent.name
        rec["drive"] = upload(cfg, [run_dir / RENDERS / v for v in rec["videos"]],
                              drive_rel_of(exp, run_dir.name))
    return rec


def make_render_job(cfg: Config, run: str, scenarios, target: str, seed: int = 0) -> dict:
    """A small queued job: run-job renders instead of training (``kind: render``)."""
    from . import gitutil
    from .publish import find_run
    from .queue import new_job_id
    run_dir = find_run(cfg, run)
    suite = suite_of(run_dir, cfg)
    names = parse_scenarios(scenarios, suite_scenarios(suite))
    jr = json.loads((run_dir / "job_result.json").read_text(encoding="utf-8"))
    exp = jr.get("experiment") or run_dir.parent.name
    rc = cfg.get("render") or {}
    budget = float(rc.get("budget_h", 0.5))
    return {"id": new_job_id(f"{exp}-render"), "kind": "render", "experiment": exp, "target": target,
            "profile": "render",
            "commit": gitutil.head_commit(cfg.root),  # the remote needs a commit that has render.py
            "files": {}, "budget_h": budget,
            "time_limit_min": None,
            "render": {"run": f"{exp}/{run_dir.name}", "run_id": run_dir.name, "scenarios": names,
                       "seed": int(seed), "suite": suite, "drive_rel": drive_rel_of(exp, run_dir.name),
                       "timeout_min": float(rc.get("timeout_min", 60)), "policy": pack_policy(run_dir)}}


def execute_render(cfg: Config, job: dict, out_dir: Path) -> dict:
    """``run-job`` for ``kind: render`` (remote): unpack the shipped policy, film, write
    ``job_result.json`` + DONE/FAILED. On Colab the videos also go straight to Drive."""
    import time

    from . import __version__
    from .runjob import _write
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    r = job["render"]
    result = {"job_id": job.get("id"), "kind": "render", "experiment": job.get("experiment"),
              "render_of": r["run"], "xfarm_version": __version__, "status": "failed", "warnings": []}
    try:
        pol = unpack_policy(r["policy"], out_dir / "policy")
        rec = render_videos(pol, r["scenarios"], out_dir / RENDERS, seed=r.get("seed", 0), suite=r.get("suite"),
                            timeout_min=r.get("timeout_min", 60))
        result["render"] = rec
        if rec["videos"]:
            result["status"] = "done"
            if rec["missing"]:
                result["warnings"].append(f"no video for {', '.join(rec['missing'])}: {rec.get('error')}")
            if drive_root(cfg) is not None and r.get("drive_rel"):
                result["drive"] = upload(cfg, [out_dir / RENDERS / v for v in rec["videos"]], r["drive_rel"])
        else:
            result["error"] = rec.get("error") or "no video written"
    except Exception as e:  # noqa: BLE001
        import traceback
        result["error"] = f"{type(e).__name__}: {e}"
        result["traceback"] = traceback.format_exc()[-4000:]
        print(result["traceback"])
    _write(out_dir, result, t0, done=True)
    return result


def finish_render(cfg: Config, store, job: dict, me: str, runner, outcome: str, retry_fetch: bool = False) -> dict:
    """Worker side: fetch the videos into ``runs/_renders/<job>/``, copy them next to the
    source run (``runs/<exp>/<run>/renders/``) when it is here, upload them to Drive."""
    from .runners.base import TransientError, find_result_dir
    from .worker import FetchRetry, _flatten, _ledger_settle
    dest = cfg.runs_dir / "_renders" / job["id"]
    r = job["render"]
    cf = (job.get("remote") or {}).get("collect_from")
    try:
        try:
            res_dir = (find_result_dir(Path(cf), job["id"]) if cf and job["target"] != "colab"
                       else runner.fetch(job, dest))
        except (TransientError, OSError) as e:
            if retry_fetch:
                raise FetchRetry(str(e)) from e
            raise
        _flatten(res_dir, dest)
        result = json.loads((dest / "job_result.json").read_text(encoding="utf-8"))
    except FetchRetry:
        raise
    except Exception as e:  # noqa: BLE001
        result = {"status": "failed", "error": f"fetch: {e}"}
    vids = [dest / RENDERS / v for v in ((result.get("render") or {}).get("videos") or [])
            if (dest / RENDERS / v).is_file()]
    state = "done" if result.get("status") == "done" and vids else "failed"
    note = result.get("error", "") or ""
    if vids:
        src = cfg.runs_dir / r["run"]
        if (src / "job_result.json").is_file():
            (src / RENDERS).mkdir(exist_ok=True)
            for v in vids:
                shutil.copy2(v, src / RENDERS / v.name)
            _index(src / RENDERS, {**result["render"], "job_id": job["id"]})
        drive = result.get("drive") or upload(cfg, vids, r.get("drive_rel") or r["run"])
        note = (f"{len(vids)} video(s) -> " + (drive.get("drive_path") if drive.get("uploaded") else
                                                f"runs/_renders/{job['id']}/{RENDERS} ({drive.get('why')})"))
    used = runner.used_hours(job)
    if job["target"] == "kaggle" and result.get("wall_s"):
        used = float(result["wall_s"]) / 3600 + 0.1
    job = store.update(job["id"], me, state=state, note=note[:200],
                       result={"render": result.get("render"), "error": result.get("error"),
                               "wall_s": result.get("wall_s")},
                       used_h=round(used, 3), ledger_fn=_ledger_settle(job, used))
    print(f"[worker] {job['id']}: render {state}: {note}")
    return job
