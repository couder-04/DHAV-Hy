"""``xfarm run-job job.json --out DIR``: the single entrypoint every compute target runs.

train -> export -> envsuite evaluate -> ``DIR/job_result.json`` (+ ``DIR/DONE`` on success,
``DIR/FAILED`` otherwise).
The job JSON carries the experiment files, so remote runs never depend on an
uncommitted working tree.

The eval (and its videos) runs in a subprocess (``xfarm.safe_eval``: MUJOCO_GL=egl,
then osmesa, then no videos), so a render crash cannot lose a trained policy.
``job_result.json`` is written as soon as training + export finish and again at the
end. ``status`` is about training/export; ``eval_status`` is ok / no_video / failed
(or skipped); ``warnings`` lists what went wrong without failing the job.

With ``isolate=True`` (``xfarm run-job``), training + export run in a child process that
leaves with ``os._exit`` right after writing its result, so a crash while tearing down the
simulator (segfault in a destructor, hang in ``env.close``) cannot take the eval with it:
if ``policy/final.pt`` and ``train_summary.json`` exist the job goes on to eval.

Split mode (``train.mode: split``, the default for new jobs): a train job only trains and
exports (policy, checkpoints, train_summary, health, metrics, deploy.yaml), runs the cheap
deploy checks, writes ``job_result.json`` (``eval_status: deferred``) + DONE, fsyncs ``out/`` and
leaves with ``os._exit(0)``: ``env.close()`` is never called, so a simulator teardown hang
cannot keep the session alive. The worker then queues a ``kind: eval`` job (``xfarm.evaljob``)
that scores the shipped ``final.pt`` in a fresh session. Combined mode (``train.mode: combined``
and jobs queued before split mode existed) trains and evaluates in one session as before,
with ``env.close()`` bounded by ``train.env_close_timeout_s``.

``XFARM_SESSION_DEADLINE`` (epoch seconds, set by the Kaggle/Colab bootstrap) bounds the
whole job: training stops early enough to leave ``eval_reserve_min`` for the eval, the eval
gets what is left (partial scores, marked incomplete, rather than a killed session).
"""

from __future__ import annotations

import json
import os
import shlex
import subprocess
import sys
import time
import traceback
from pathlib import Path

from . import __version__, osutil
from .config import Config
from .evaluate import summary_line
from .experiment import apply_profile, materialize, parse

POLICY_FILES = ("final.pt", "policy.pt", "policy.onnx", "policy.py")
SPLIT_RESERVE_MIN = 10.0  # split train job: session minutes kept for checks + writing outputs
MODES = ("split", "combined")


def train_mode(cfg: Config | None, job: dict | None = None) -> str:
    """``split`` or ``combined``. A job records its mode when queued; a job without one
    (queued by an older xfarm) is ``combined``, which is what it was built for."""
    if job is not None:
        m = job.get("mode") or "combined"
    else:
        m = ((cfg or {}).get("train") or {}).get("mode") or "split"
    m = str(m).strip().lower()
    if m not in MODES:
        raise ValueError(f"train.mode must be one of {', '.join(MODES)} (got {m!r})")
    return m


def close_timeout_s(cfg: Config) -> float:
    from .train import ENV_CLOSE_TIMEOUT_S
    return float((cfg.get("train") or {}).get("env_close_timeout_s", ENV_CLOSE_TIMEOUT_S))


def artifacts(out_dir: Path) -> dict:
    """What training/export left in ``out_dir`` (relative names only)."""
    out_dir = Path(out_dir)
    pol = out_dir / "policy"
    train = out_dir / "train"
    return {"policy": sorted(p.name for p in pol.iterdir() if p.is_file()) if pol.is_dir() else [],
            "train_summary": (out_dir / "train_summary.json").is_file(),
            "train_dir": train.is_dir(),
            "checkpoints": len(list(train.glob("model_*.pt"))) if train.is_dir() else 0,
            "eval_results": (out_dir / "eval" / "results.json").is_file()}


def has_policy(out_dir: Path) -> bool:
    return any((Path(out_dir) / "policy" / n).is_file() for n in POLICY_FILES)


def local_eval_cmd(run_dir: str | Path, suite: str | None) -> str:
    """The command that evaluates a collected run on a laptop (results -> <run>/eval)."""
    cmd = ["uv", "run", "xfarm", "eval", str(run_dir).replace("\\", "/")]
    if suite:
        cmd += ["--suite", str(suite)]
    return shlex.join(cmd)


def _checks(cfg: Config, out_dir: Path) -> dict | None:
    """Deployability checks (one 16-output net, 50 Hz, CPU latency, action std); never fatal."""
    try:
        from .checks import format_checks, run_checks
        chk = run_checks(out_dir, cfg)
        print("[xfarm] checks:\n" + format_checks(chk))
        return {"status": chk["status"], "checks": chk["checks"]}
    except Exception as e:  # noqa: BLE001
        print(f"[xfarm][warn] checks failed to run: {e}")
        return None


def _write(out_dir: Path, result: dict, t0: float, done: bool) -> None:
    result["wall_s"] = round(time.time() - t0, 1)
    tmp = out_dir / "job_result.json.tmp"
    tmp.write_text(json.dumps(result, indent=2), encoding="utf-8")
    tmp.replace(out_dir / "job_result.json")
    if done:  # tells local/colab pollers the job is over: only at the very end
        ok = result["status"] == "done"
        (out_dir / ("FAILED" if ok else "DONE")).unlink(missing_ok=True)
        (out_dir / ("DONE" if ok else "FAILED")).write_text(
            "done\n" if ok else (result.get("error") or "failed")[:500] + "\n", encoding="utf-8")


# ---- session budget (Kaggle: 12 h per session, eval included) --------------------------
def remaining_min() -> float | None:
    """Minutes left before ``XFARM_SESSION_DEADLINE`` (None: no deadline set)."""
    v = os.environ.get("XFARM_SESSION_DEADLINE")
    if not v:
        return None
    try:
        return (float(v) - time.time()) / 60
    except ValueError:
        return None


def eval_reserve_min(cfg: Config, exp: dict) -> float:
    """Session minutes kept back from training for checks + eval + orgcheck + upload."""
    v = (exp.get("eval") or {}).get("reserve_min")
    if v is None:
        v = cfg.get("kaggle", {}).get("eval_reserve_min", 90)
    return float(v)


def train_time_limit(tl: float | None, left: float | None, reserve: float) -> float | None:
    """Training time limit inside the session budget (at least 5 min)."""
    if left is None:
        return tl
    cap = max(5.0, left - reserve)
    return cap if tl is None else min(float(tl), cap)


# ---- training in a child process ----------------------------------------------------------
TRAIN_RESULT = "_train_result.json"


def _train_child(spec_path: str) -> None:
    """``python -m xfarm.runjob _train-child spec.json``: train + export, write the result,
    then ``os._exit`` (no atexit / destructor teardown that could segfault)."""
    spec = json.loads(Path(spec_path).read_text(encoding="utf-8"))
    out_dir = Path(spec["out_dir"])
    res: dict = {"ok": False}
    try:
        cfg = Config(spec["cfg"])
        cfg.root = Path(spec["root"])
        from .train import train
        kw = {"close": spec["close"]} if spec.get("close") else {}
        res = {"ok": True, "train": train(cfg, spec["exp"], Path(spec["exp_path"]), out_dir,
                                          device=spec["device"], time_limit_min=spec["time_limit_min"], **kw)}
    except BaseException as e:  # noqa: BLE001
        res = {"ok": False, "error": f"{type(e).__name__}: {e}", "traceback": traceback.format_exc()[-4000:]}
        print(res["traceback"], flush=True)
    try:
        tmp = out_dir / (TRAIN_RESULT + ".tmp")
        tmp.write_text(json.dumps(res, indent=2, default=str), encoding="utf-8")
        tmp.replace(out_dir / TRAIN_RESULT)
    finally:  # outputs on disk first, then leave without any teardown (no env.close, no atexit)
        osutil.hard_exit(0 if res.get("ok") else 1, sync=out_dir)


def train_isolated(cfg: Config, exp: dict, exp_path: Path, out_dir: Path, device: str,
                   time_limit_min: float | None, warnings: list, close_grace_s: float = 300,
                   popen=subprocess.Popen, close: str | None = None, kill_wait_s: float = 30) -> dict:
    """Run training in a child; return the train summary or raise RuntimeError.

    The child's exit code is not trusted on its own: a policy + train_summary.json on disk
    means training and export finished, whatever happened after (teardown crash or hang)."""
    out_dir = Path(out_dir).resolve()
    rp = out_dir / TRAIN_RESULT
    rp.unlink(missing_ok=True)
    spec = out_dir / "_train_spec.json"
    spec.write_text(json.dumps({"cfg": dict(cfg), "root": str(Path(cfg.root).resolve()), "exp": exp,
                                "exp_path": str(Path(exp_path).resolve()),
                                "out_dir": str(out_dir), "device": device, "time_limit_min": time_limit_min,
                                "close": close},
                               default=str), encoding="utf-8")
    # cwd=out_dir: `python -m` puts the cwd first on sys.path, and a checkout folder named
    # `xfarm/` there (e.g. the workspace root) would shadow the installed package
    p = popen([sys.executable, "-m", "xfarm.runjob", "_train-child", str(spec)], **osutil.group_kwargs(),
              cwd=str(out_dir))
    ts = out_dir / "train_summary.json"
    hung = False
    while p.poll() is None:
        time.sleep(2)
        # export done long ago but the child does not exit: teardown hang, stop waiting
        if (not rp.is_file() and ts.is_file() and has_policy(out_dir)
                and time.time() - ts.stat().st_mtime > close_grace_s):
            hung = True
            _kill_group(p)
            break
    try:
        rc = p.wait(timeout=kill_wait_s) if hung else p.wait()
    except subprocess.TimeoutExpired:  # stuck in the kernel (e.g. a GPU driver call): abandon it
        warnings.append(f"training process did not die {kill_wait_s:g} s after the kill; abandoned")
        rc = -9
    spec.unlink(missing_ok=True)
    res = None
    if rp.is_file():
        try:
            res = json.loads(rp.read_text(encoding="utf-8"))
        except ValueError:
            res = None
        rp.unlink(missing_ok=True)
    if res and res.get("ok"):
        if rc != 0:
            warnings.append(f"training process exit {rc} after writing its result; policy kept")
        return res["train"]
    if ts.is_file() and has_policy(out_dir):  # exported, then died (segfault in teardown, hang)
        what = "hung after export (killed)" if hung else f"died after export (exit {rc})"
        warnings.append(f"training process {what}; policy and train_summary.json kept")
        try:
            return json.loads(ts.read_text(encoding="utf-8"))
        except ValueError:
            return {"recovered": True}
    if res and res.get("error"):
        err = RuntimeError(res["error"])
        err.child_traceback = res.get("traceback")  # type: ignore[attr-defined]
        raise err
    sig = f" (signal {-rc})" if rc < 0 else ""
    raise RuntimeError(f"training process died with exit {rc}{sig} before exporting a policy")


def _kill_group(p) -> None:
    osutil.kill_popen(p)


def eval_timeout_min(ev: dict, left: float | None, margin_min: float = 5) -> float | None:
    """``eval.timeout_min`` (all attempts together; null = no limit), capped by the session."""
    t = ev.get("timeout_min", 120)
    if left is None:
        return t
    cap = max(1.0, left - margin_min)
    return cap if t is None else min(float(t), cap)


def _eval(cfg: Config, exp: dict, out_dir: Path, result: dict, suite: str | None = None) -> None:
    from .safe_eval import run_isolated
    ev = exp["eval"]
    suite = suite or cfg["envsuite"].get("suite_version")
    timeout = eval_timeout_min(ev, remaining_min())
    pol = out_dir / "policy" / "policy.pt"
    if not pol.is_file() and (out_dir / "policy" / "final.pt").is_file():
        pol = out_dir / "policy" / "final.pt"  # byte-identical; shipped eval jobs may carry only final.pt
    r = run_isolated(pol, out_dir / "eval", suite=suite,
                     scenarios=ev.get("scenarios"), seed=int(ev.get("seed", 0)), video=bool(ev.get("video", False)),
                     episodes=None if ev.get("episodes") in (None, "") else int(ev["episodes"]),
                     assets_dir=cfg.get_path("paths", "assets_dir"),
                     timeout_min=timeout, workers=ev.get("workers", "auto"),
                     video_scenarios=ev.get("video_scenarios", "dash"))
    result["eval_status"] = r["eval_status"]
    result["eval"] = {"gl": r["gl"], "video": r["video"], "attempts": r["attempts"]}
    res = r["results"]
    if res is not None:
        result["aggregate"] = res.get("aggregate")
        result["envsuite_version"] = res.get("envsuite_version")
        result["suite_version"] = res.get("suite_version")
        print(f"[xfarm] eval ({r['eval_status']}, MUJOCO_GL={r['gl']}): {summary_line(res)}")
    if r["eval_status"] == "partial":
        inc = (res or {}).get("incomplete") or r.get("incomplete") or {}
        result["eval_incomplete"] = inc
        result["warnings"].append(f"eval incomplete ({inc.get('reason', 'time budget')}): skipped "
                                  f"{len(inc.get('skipped_scenarios', []))} scenarios; not publishable")
    if r["eval_status"] == "no_video":
        result["warnings"].append("eval: video rendering failed (egl and osmesa); scores were computed without videos")
    elif r["eval_status"] == "failed":
        result["warnings"].append(f"eval failed: {r.get('error', '')}; the trained policy is kept")


def _orgcheck(cfg: Config, out_dir: Path, result: dict) -> None:
    """Organiser starter-kit sweep (unscored): org_* into job_result + eval/results.json."""
    from .orgcheck import public, record, run_orgcheck, settings, summary_line, warning_of
    st = settings(cfg)
    if not st["enabled"]:
        return
    left = remaining_min()
    if left is not None and left < float(st.get("timeout_min") or 30) + 5:
        result["warnings"].append(f"orgcheck skipped: {left:.0f} min left in the session (unscored; job unaffected)")
        return
    block = run_orgcheck(cfg, out_dir, out_dir / "orgcheck")
    result["orgcheck"] = public(block)
    record(None, block, results_path=out_dir / "eval" / "results.json")
    print(f"[xfarm] {summary_line(block)}")
    w = warning_of(block)
    if w:
        result["warnings"].append(w)


def install_requirements(exp: dict) -> list[str]:
    """pip-install the experiment's optional ``requirements`` list (config.yaml) before training."""
    req = [r.strip() for r in (exp.get("requirements") or []) if str(r).strip()]
    if req:
        import subprocess
        import sys
        print(f"[xfarm] installing experiment requirements: {' '.join(req)}")
        subprocess.run([sys.executable, "-m", "pip", "install", "--progress-bar", "off",
                        "--disable-pip-version-check", *req], check=True)
    return req


def execute(cfg: Config, job: dict, out_dir: Path, device: str = "auto", skip_eval: bool = False,
            isolate: bool = False) -> dict:
    if job.get("kind") == "render":  # `xfarm render --target kaggle|colab`: film only, no training
        from .render import execute_render
        return execute_render(cfg, job, out_dir)
    if job.get("kind") == "eval":  # split mode: score a shipped final.pt, no training
        from .evaljob import execute_eval
        return execute_eval(cfg, job, out_dir)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    exp_path = materialize(job["files"], out_dir / "experiment")
    exp = apply_profile(parse(job["files"]), job.get("profile", "default"))
    if job.get("num_envs"):  # local run on a smaller GPU: scaled by the spec gate (xfarm/specs.py)
        exp["task"]["num_envs"] = int(job["num_envs"])
    result = {"job_id": job.get("id"), "experiment": exp["name"], "profile": job.get("profile", "default"),
              "xfarm_version": __version__, "commit": job.get("commit"), "status": "failed", "warnings": []}
    if job.get("local_specs"):
        result["local_specs"] = job["local_specs"]
        result["warnings"].extend(job["local_specs"].get("warnings") or [])
    mode = train_mode(cfg, job)
    split = mode == "split"
    result["mode"] = mode
    try:
        install_requirements(exp)
        tl = job.get("time_limit_min") or exp["budget"].get("time_limit_min")
        left = remaining_min()
        reserve = SPLIT_RESERVE_MIN if split else (0 if skip_eval else eval_reserve_min(cfg, exp))
        tl2 = train_time_limit(tl, left, reserve)
        if tl2 != tl:
            print(f"[xfarm] session budget: {left:.0f} min left -> training time limit {tl2:.0f} min "
                  f"(was {tl}), keeping {reserve:.0f} min for " + ("writing outputs" if split else "eval"))
            result["train_time_limit_min"] = round(tl2, 1)
        if isolate:
            result["train"] = train_isolated(
                cfg, exp, exp_path, out_dir, device, tl2, result["warnings"],
                close="skip" if split else "timeout",
                close_grace_s=60 if split else close_timeout_s(cfg) + 60)
        else:
            from .train import train
            kw = {"close": "skip"} if split else {}
            result["train"] = train(cfg, exp, exp_path, out_dir, device=device, time_limit_min=tl2, **kw)
    except Exception as e:  # noqa: BLE001
        result["error"] = f"{type(e).__name__}: {e}"
        result["train_error"] = str(e)[:500]
        result["traceback"] = getattr(e, "child_traceback", None) or traceback.format_exc()[-4000:]
        result["artifacts"] = artifacts(out_dir)
        print(result["traceback"])
        _write(out_dir, result, t0, done=True)
        return result

    # trained + exported: from here on the job is "done"; eval problems are warnings
    tr = result.get("train") if isinstance(result.get("train"), dict) else {}
    if tr.get("stop_reason"):
        result["stop_reason"] = tr["stop_reason"]
        result["warnings"].append(f"training stopped early ({tr['stop_reason']}); exported the "
                                  f"{tr.get('policy_source') or 'last good policy'} at {tr.get('iterations')} iterations")
    result["status"] = "done"
    result["eval_status"] = "skipped" if skip_eval else ("deferred" if split else "pending")
    result["artifacts"] = artifacts(out_dir)
    _write(out_dir, result, t0, done=False)  # survives a hard crash/kill in checks or eval
    result["checks"] = _checks(cfg, out_dir)
    if split:  # the eval is its own job (kind: eval), queued by the worker once outputs are fetched
        if not skip_eval:
            result["eval_next"] = "a kind=eval job queued by the worker after the outputs are fetched"
            print("[xfarm] split mode: training done; the eval runs as a separate job "
                  "(queued by the worker, or `xfarm eval <job-id>`)")
        result["artifacts"] = artifacts(out_dir)
        for w in result["warnings"]:
            print(f"[xfarm][warn] {w}")
        _write(out_dir, result, t0, done=True)
        return result
    if not skip_eval:
        _write(out_dir, result, t0, done=False)
        try:
            _eval(cfg, exp, out_dir, result)
        except Exception as e:  # noqa: BLE001  (the wrapper itself; child failures never raise)
            result["eval_status"] = "failed"
            result["warnings"].append(f"eval failed: {type(e).__name__}: {e}")
            print(traceback.format_exc())
        if result.get("profile") != "smoke":  # smoke stays fast; `xfarm orgcheck <run>` runs it by hand
            _write(out_dir, result, t0, done=False)
            try:
                _orgcheck(cfg, out_dir, result)
            except Exception as e:  # noqa: BLE001 - unscored extra, never fails the job
                result["warnings"].append(f"orgcheck failed: {type(e).__name__}: {e} (unscored; job unaffected)")
    if result["eval_status"] in ("failed", "skipped", "partial"):
        result["local_eval"] = local_eval_cmd(f"runs/{exp['name']}/{job.get('id') or out_dir.name}",
                                              cfg["envsuite"].get("suite_version"))
        if result["eval_status"] == "failed":
            print(f"[xfarm][warn] no eval results; evaluate locally after collecting: {result['local_eval']}")
    result["artifacts"] = artifacts(out_dir)
    for w in result["warnings"]:
        print(f"[xfarm][warn] {w}")
    _write(out_dir, result, t0, done=True)
    return result


if __name__ == "__main__" and len(sys.argv) == 3 and sys.argv[1] == "_train-child":
    _train_child(sys.argv[2])
