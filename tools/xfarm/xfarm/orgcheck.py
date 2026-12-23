"""``xfarm orgcheck <run|policy>``: the organiser's own sweep, as an extra *unscored* check.

Runs the starter kit's headless sweep script (``orgcheck.script``, relative to
``paths.starter_dir``) on a TorchScript policy in a subprocess with a timeout:

* flat pass: their forward / lateral / yaw / pose battery, with the forward ``--vx``
  list extended in 0.5 m/s steps up to ``vx_max`` (``orgcheck.vx_max``, else
  ``deploy.yaml`` ``commands.vx_max``, else the suite default 5.0);
* terrain pass (``orgcheck.terrain: true``): their terrain battery, every terrain.

The starter kit is read-only: the scripts are copied into a temporary folder and the
asset tree is mirrored with per-file symlinks (their scene builder writes generated
``scene_*.xml`` next to the assets, so those land in the temporary copy). Nothing is
copied into this repo.

Outputs land in ``<run>/orgcheck/`` (``flat/`` and ``terrain/``: ``summary.csv``,
``runs.csv``, figures) plus ``orgcheck.json``. The headline ``org_*`` numbers and
``org_status`` (ok / failed / skipped) go into ``job_result.json`` and
``<run>/eval/results.json`` under ``orgcheck``. They are reported only: they never enter
the score, the rank key, the gate or promote. A missing or failing script is a warning,
never a failed job.
"""

from __future__ import annotations

import collections
import csv
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

from . import osutil
from .config import Config, is_placeholder

STATUSES = ("ok", "failed", "skipped")
BASE_VX = (-2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0)  # the script's own forward sweep
TERRAIN_ARGS = ["--terrain", "all", "--axes", "forward", "lateral", "yaw",
                "--vx", "-1.5", "-0.5", "0.0", "0.5", "1.0", "1.5", "2.0",
                "--vy", "-1.0", "-0.5", "0.0", "0.5", "1.0",
                "--wz", "-1.5", "-0.5", "0.0", "0.5", "1.5",
                "--duration", "6", "--transient", "2.0"]
# headline columns, in leaderboard order
FIELDS = ("org_status", "org_vx_max_cmd", "org_vx_max_achieved", "org_vx_err_rms", "org_vy_err_rms",
          "org_yaw_err_rms", "org_track_lin_exp", "org_cot", "org_alive_frac", "org_falls", "org_runs",
          "org_terrain_falls", "org_terrain_runs", "org_terrain_alive_frac", "org_terrain_vx_err_rms")
SKIP_DIRS = {".git", "__pycache__", "analysis", ".ipynb_checkpoints"}


def settings(cfg: Config | None) -> dict:
    o = dict((cfg.get("orgcheck") if cfg is not None else None) or {})
    return {"enabled": bool(o.get("enabled", True)), "terrain": bool(o.get("terrain", False)),
            "timeout_min": o.get("timeout_min", 30), "vx_max": o.get("vx_max"),
            "script": o.get("script") or "scripts/eval_hs_dhav1w.sh",
            "eval_script": o.get("eval_script") or "scripts/eval_policy_dhav1w.py"}


# ----------------------------------------------------------------------------- inputs
def vx_list(vx_max: float, step: float = 0.5) -> list[float]:
    out = list(BASE_VX)
    v = BASE_VX[-1] + step
    while v <= float(vx_max) + 1e-9:
        out.append(round(v, 3))
        v += step
    return out


def resolve_vx_max(policy: Path, override=None) -> tuple[float, str]:
    if override is not None:
        return float(override), "orgcheck.vx_max"
    dy = Path(policy).parent / "deploy.yaml"
    if dy.is_file():
        try:
            import yaml
            v = ((yaml.safe_load(dy.read_text(encoding="utf-8")) or {}).get("commands") or {}).get("vx_max")
            if v:
                return abs(float(v)), "deploy.yaml"
        except Exception:  # noqa: BLE001
            pass
    try:
        from envsuite.suites import DEFAULT_VX_MAX
        return float(DEFAULT_VX_MAX), "suite default"
    except Exception:  # noqa: BLE001
        return 5.0, "suite default"


def torchscript_policy(path: Path) -> Path | None:
    """The TorchScript file the starter's sweep loads (final.pt / policy.pt)."""
    path = Path(path)
    if path.is_file():
        return path if path.suffix == ".pt" else None
    for d in (path, path / "policy", path / "out" / "policy"):
        for n in ("final.pt", "policy.pt"):
            if (d / n).is_file():
                return d / n
    return None


# ----------------------------------------------------------------------------- shadow
def shadow_starter(starter: Path, dest: Path, scripts_rel: str = "scripts") -> Path:
    """Read-only view of the starter kit under ``dest``: ``scripts/`` copied (the scripts
    locate assets from their own path), every other folder mirrored with per-file
    symlinks; generated ``scene_*.xml`` are copied so rewrites never touch the kit."""
    starter, dest = Path(starter), Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    for top in sorted(starter.iterdir()):
        if top.name in SKIP_DIRS or top.name.startswith(".") or not top.is_dir():
            continue
        if top.name == scripts_rel:
            shutil.copytree(top, dest / top.name, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
            continue
        for root, dirs, files in os.walk(top):
            dirs[:] = [d for d in dirs if d not in SKIP_DIRS]
            rel = Path(root).relative_to(starter)
            (dest / rel).mkdir(parents=True, exist_ok=True)
            for f in files:
                src = Path(root) / f
                if f.startswith("scene_") and f.endswith(".xml"):
                    shutil.copy2(src, dest / rel / f)
                else:
                    osutil.link_or_copy(src, dest / rel / f)
    return dest


# ----------------------------------------------------------------------------- subprocess
def _spawn(argv: list[str], env: dict, timeout_s: float | None = None, log=print, cwd=None) -> tuple[int, str]:
    """Like ``safe_eval._spawn`` but kills the whole process group on timeout (bash + python)."""
    from .safe_eval import TIMEOUT_MARK
    tail: collections.deque[str] = collections.deque(maxlen=40)
    p = subprocess.Popen(argv, env=env, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                         errors="replace", encoding="utf-8", **osutil.group_kwargs())
    fired = threading.Event()

    def _kill() -> None:
        fired.set()
        osutil.kill_popen(p)

    timer = threading.Timer(timeout_s, _kill) if timeout_s else None
    if timer:
        timer.start()
    try:
        for line in p.stdout:  # type: ignore[union-attr]
            log(line.rstrip("\n"))
            tail.append(line)
        rc = p.wait()
    finally:
        if timer:
            timer.cancel()
    if fired.is_set():
        tail.append(f"{TIMEOUT_MARK} after {timeout_s:.0f}s\n")
    return rc, "".join(tail)


def _run_with_gl(argv, base_env, timeout_s, spawn, log, cwd=None) -> tuple[int, str, str]:
    """Try each MUJOCO_GL backend (no viewer, no rendering is asked for) until one does not crash."""
    from .safe_eval import TIMEOUT_MARK, crashed, gl_order
    rc, tail, gl = 1, "", None
    for gl in gl_order(base_env):
        env = osutil.gl_env(base_env, gl)
        rc, tail = spawn(argv, env, timeout_s, log=log, cwd=cwd)
        if rc == 0 or not crashed(rc) or TIMEOUT_MARK in tail:
            break
        log(f"[orgcheck] exit {rc} with MUJOCO_GL={gl}; retrying with the next backend")
    return rc, tail, gl


# ----------------------------------------------------------------------------- parsing
def _f(v):
    try:
        x = float(v)
    except (TypeError, ValueError):
        return None
    return x if math.isfinite(x) else None


def _truthy(v) -> bool:
    return str(v).strip().lower() in ("1", "true", "yes")


def _read_csv(p: Path) -> list[dict]:
    if not p.is_file():
        return []
    with p.open(newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def _mean(xs):
    xs = [x for x in xs if x is not None]
    return round(sum(xs) / len(xs), 4) if xs else None


def _summary_row(rows: list[dict]) -> dict:
    """The AGG row of summary.csv (mean over terrains), else the only row."""
    for r in rows:
        if str(r.get("terrain", "")).startswith("AGG"):
            return r
    return rows[0] if rows else {}


def parse_pass(d: Path) -> dict:
    runs, summ = _read_csv(d / "runs.csv"), _summary_row(_read_csv(d / "summary.csv"))
    fwd_ok = [r for r in runs if r.get("axis") == "forward" and not _truthy(r.get("fell"))
              and (_f(r.get("cmd_vx")) or 0) > 0]
    return {"runs": len(runs), "falls": sum(1 for r in runs if _truthy(r.get("fell"))),
            "vx_max_achieved": max((_f(r.get("vx_mean")) for r in fwd_ok if _f(r.get("vx_mean")) is not None),
                                   default=None),
            "vx_err_rms": _f(summ.get("vx_err_rms_mean")) if summ else _mean([_f(r.get("vx_err_rms")) for r in runs]),
            "vy_err_rms": _f(summ.get("vy_err_rms_mean")) if summ.get("vy_err_rms_mean") not in (None, "")
            else _mean([_f(r.get("vy_err_rms")) for r in runs]),
            "yaw_err_rms": _f(summ.get("yaw_err_rms_mean")) if summ else None,
            "track_lin_exp": _f(summ.get("track_lin_exp_mean")) if summ else None,
            "cot": _f(summ.get("cot_mean")) if summ else None,
            "alive_frac": _f(summ.get("alive_frac_mean")) if summ else _mean([_f(r.get("alive_frac")) for r in runs])}


def headline(status: str, flat: dict | None, terrain: dict | None, vx_max: float | None) -> dict:
    out = {"org_status": status, "org_vx_max_cmd": vx_max}
    flat = flat or {}
    for k in ("vx_max_achieved", "vx_err_rms", "vy_err_rms", "yaw_err_rms", "track_lin_exp", "cot",
              "alive_frac", "falls", "runs"):
        v = flat.get(k)
        out[f"org_{k}"] = round(v, 4) if isinstance(v, float) else v
    if terrain:
        for k in ("falls", "runs", "alive_frac", "vx_err_rms"):
            v = terrain.get(k)
            out[f"org_terrain_{k}"] = round(v, 4) if isinstance(v, float) else v
    return out


# ----------------------------------------------------------------------------- main
def run_orgcheck(cfg: Config | None, target: str | Path, out_dir: Path | None = None, *, terrain: bool | None = None,
                 vx_max: float | None = None, timeout_min: float | None = None, spawn=None, log=print) -> dict:
    """Run the organiser sweep; never raises for a missing/failing script. Returns the
    ``orgcheck`` block (``org_*`` fields + ``reason`` / ``error`` / ``dir``)."""
    from .evaluate import run_dir_of
    s = settings(cfg)
    terrain = s["terrain"] if terrain is None else bool(terrain)
    timeout_min = s["timeout_min"] if timeout_min is None else timeout_min
    spawn = spawn or _spawn
    target = Path(target)
    run = run_dir_of(target)
    policy = torchscript_policy(target)
    if out_dir:
        out_dir = Path(out_dir)
    elif run:
        out_dir = run / "orgcheck"
    else:  # a policy folder/file: next to it
        out_dir = (policy.parent if policy else (target if target.is_dir() else target.parent)) / "orgcheck"
    t0 = time.time()

    def done(status, flat=None, ter=None, vmax=None, write=True, **extra):
        block = {**headline(status, flat, ter, vmax), **{k: v for k, v in extra.items() if v is not None},
                 "seconds": round(time.time() - t0, 1), "dir": str(out_dir)}
        if write:
            out_dir.mkdir(parents=True, exist_ok=True)
            (out_dir / "orgcheck.json").write_text(json.dumps(block, indent=2), encoding="utf-8")
        return block

    if policy is None:
        return done("skipped", write=False, reason="no TorchScript final.pt/policy.pt")
    starter = cfg.get_path("paths", "starter_dir") if cfg is not None else None
    if starter is None or is_placeholder(str(starter)) or not Path(starter).is_dir():
        return done("skipped", reason="paths.starter_dir not set (XFARM_STARTER_DIR)")
    script, eval_script = Path(starter) / s["script"], Path(starter) / s["eval_script"]
    if not script.is_file():
        log(f"[xfarm][warn] orgcheck: {s['script']} not found in the starter kit; skipped")
        return done("skipped", reason=f"{s['script']} not found in paths.starter_dir", warn=True)
    vmax, vsrc = resolve_vx_max(policy, vx_max if vx_max is not None else s["vx_max"])
    vxs = vx_list(vmax)
    limit_s = float(timeout_min) * 60 if timeout_min else None
    out_dir.mkdir(parents=True, exist_ok=True)
    for sub in ("flat", "terrain"):
        if (out_dir / sub).exists():
            shutil.rmtree(out_dir / sub)
    tmp = Path(tempfile.mkdtemp(prefix="xfarm-orgcheck-"))
    try:
        shadow = shadow_starter(Path(starter), tmp / "starter", Path(s["script"]).parts[0])
        sh = shadow / s["script"]
        base = {k: v for k, v in os.environ.items() if k not in ("VIEWER", "TERRAIN", "DISPLAY")}
        base.update({"PY": sys.executable, "OUT": str(out_dir.resolve()), "MPLBACKEND": "Agg",
                     "PYTHONDONTWRITEBYTECODE": "1", "PYTHONUNBUFFERED": "1"})
        log(f"[orgcheck] flat sweep: vx up to {vmax:g} m/s ({vsrc}), timeout {timeout_min} min")
        argv = osutil.shell_script_argv(sh, str(policy.resolve()), "--vx", *[f"{v:g}" for v in vxs])
        if argv is None:  # the starter kit's sweep is a bash script
            return done("skipped", reason=f"bash not found on PATH (needed for {s['script']}; on Windows "
                        "install Git for Windows or run orgcheck in WSL / remotely)", warn=True)
        rc, tail, gl = _run_with_gl(argv, base, limit_s, spawn, log)
        flat = parse_pass(out_dir / "flat") if (out_dir / "flat" / "runs.csv").is_file() else None
        if rc != 0 or flat is None:
            err = f"flat sweep exit {rc}: " + " | ".join(tail.strip().splitlines()[-3:])
            return done("failed", flat, None, vmax, error=err[-600:], gl=gl, vx_max_source=vsrc, warn=True)
        ter, err = None, None
        if terrain:
            left = (limit_s - (time.time() - t0)) if limit_s else None
            if left is not None and left <= 0:
                err = "terrain sweep skipped: timeout used up by the flat sweep"
            elif not (shadow / s["eval_script"]).is_file():
                err = f"terrain sweep skipped: {s['eval_script']} not found"
            else:
                log("[orgcheck] terrain sweep (all terrains)")
                argv = [sys.executable, str(shadow / s["eval_script"]), "--policy", str(policy.resolve()),
                        *TERRAIN_ARGS, "--out", str((out_dir / "terrain").resolve())]
                rc, tail, _ = _run_with_gl(argv, base, left, spawn, log, cwd=str(shadow))
                if rc == 0 and (out_dir / "terrain" / "runs.csv").is_file():
                    ter = parse_pass(out_dir / "terrain")
                else:
                    err = f"terrain sweep exit {rc}: " + " | ".join(tail.strip().splitlines()[-3:])
        return done("ok", flat, ter, vmax, gl=gl, vx_max_source=vsrc, terrain=terrain,
                    error=err[-600:] if err else None, warn=bool(err) or None)
    except Exception as e:  # noqa: BLE001 - never fail the caller
        return done("failed", None, None, vmax, error=f"{type(e).__name__}: {e}", warn=True)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def warning_of(block: dict) -> str | None:
    if not block.get("warn"):
        return None
    why = block.get("error") or block.get("reason") or ""
    return f"orgcheck {block.get('org_status')}: {why} (unscored; the job is unaffected)"


def record(run: Path | None, block: dict, results_path: Path | None = None) -> list[Path]:
    """Store the block under ``orgcheck`` in job_result.json and eval/results.json."""
    written = []
    paths = []
    if run is not None:
        paths += [Path(run) / "job_result.json", Path(run) / "eval" / "results.json"]
    if results_path is not None and results_path not in paths:
        paths.append(Path(results_path))
    for p in paths:
        if not p.is_file():
            continue
        try:
            d = json.loads(p.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        d["orgcheck"] = public(block)
        p.write_text(json.dumps(d, indent=2), encoding="utf-8")
        written.append(p)
    return written


def public(block: dict) -> dict:
    """What goes into results/job_result: org_* + short status info, no paths."""
    keep = {k: v for k, v in block.items() if k.startswith("org_")}
    for k in ("reason", "error", "vx_max_source", "terrain", "seconds"):
        if block.get(k) is not None:
            keep[k] = block[k]
    return keep


def summary_line(block: dict) -> str:
    st = block.get("org_status")
    if st != "ok":
        return f"orgcheck {st}: {block.get('error') or block.get('reason') or ''}"
    parts = [f"vx_max {block.get('org_vx_max_achieved')}/{block.get('org_vx_max_cmd')} m/s",
             f"vx_err {block.get('org_vx_err_rms')}", f"falls {block.get('org_falls')}/{block.get('org_runs')}"]
    if block.get("org_terrain_runs") is not None:
        parts.append(f"terrain falls {block.get('org_terrain_falls')}/{block.get('org_terrain_runs')}")
    return "orgcheck ok (unscored): " + ", ".join(parts)
