"""Eval + videos in a child process, so a MuJoCo/GL crash cannot take the job down.

On a headless GPU box (Kaggle, python 3.13) rendering after training in the same
process can segfault (exit -11) before ``job_result.json`` is written. ``run_isolated``
runs ``envsuite.evaluate`` in ``python -m xfarm.safe_eval`` with ``MUJOCO_GL=egl``,
then ``osmesa``; if rendering still fails it re-runs the eval without videos.

``eval_status``: ``ok`` (scores + videos as asked), ``no_video`` (scores only, video
rendering failed), ``partial`` (the time budget ran out: scores for the scenarios that
finished, ``aggregate.complete_suite`` False), ``failed`` (no scores; evaluate locally
with ``xfarm eval``).

``timeout_min`` is the budget for the whole eval (all attempts together), not per
attempt. The child gets an envsuite ``deadline_s`` a little inside that budget so it
stops starting new scenarios and writes partial scores itself; the hard kill (whole
process group, workers included) is only the backstop.
"""

from __future__ import annotations

import collections
import json
import os
import re
import subprocess
import sys
import threading
from pathlib import Path

import time

from . import osutil

GL_BACKENDS = osutil.gl_backends()  # Darwin glfw,cgl; Windows glfw,wgl; Linux egl,osmesa
EVAL_STATUSES = ("ok", "no_video", "partial", "failed")
SOFT_MARGIN = 0.08  # the child stops starting jobs this fraction (>= 60 s) before the hard kill
RENDER_HINT = re.compile(r"\b(egl|osmesa|opengl|pyopengl|gl context|glfw|render(er|ing)?|display|video|ffmpeg|"
                         r"imageio|mp4)\b", re.I)


def gl_order(env: dict | None = None) -> list[str]:
    """This OS's offscreen backends (``GL_BACKENDS``); ``MUJOCO_GL`` from the environment goes
    first when it is one of them (a desktop-only value such as glfw on headless Linux is ignored).

    ``XFARM_GL`` (opt-in) is tried before all of them, e.g. ``glfw`` on CPU cluster nodes that have
    no EGL / OSMesa and render nothing (no video)."""
    env = env if env is not None else os.environ
    forced = (env.get("XFARM_GL") or "").lower()
    if forced:
        return [forced] + [g for g in GL_BACKENDS if g != forced]
    first = (env.get("MUJOCO_GL") or "").lower()
    first = first if first in GL_BACKENDS else GL_BACKENDS[0]
    return [first] + [g for g in GL_BACKENDS if g != first]


TIMEOUT_MARK = "[xfarm] eval subprocess killed: timeout"


def crashed(rc: int) -> bool:
    """Killed by a signal (-11 SIGSEGV, -6 SIGABRT, ...), a shell-style 128+N code, or (Windows)
    an NTSTATUS crash code such as 0xC0000005 access violation / 0xC0000409 abort, or abort()'s 3."""
    return rc < 0 or rc in (134, 136, 139) or rc >= 0xC0000000 or (osutil.is_windows() and rc == 3)


def _spawn(argv: list[str], env: dict, timeout_s: float | None = None, log=print) -> tuple[int, str]:
    """Run ``argv``, stream its output to our log, return (returncode, last lines)."""
    tail: collections.deque[str] = collections.deque(maxlen=40)
    p = subprocess.Popen(argv, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                         errors="replace", encoding="utf-8", **osutil.group_kwargs())
    fired = threading.Event()

    def _kill() -> None:
        fired.set()
        osutil.kill_popen(p)  # the eval's own worker processes too, not only the child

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


def _clean(out_dir: Path) -> None:
    """Before each attempt: no stale results.json, no partial mp4s from a render crash."""
    rp = out_dir / "results.json"
    if rp.exists():
        rp.unlink()
    for f in out_dir.rglob("*.mp4"):
        f.unlink()


def run_isolated(policy: Path, out_dir: Path, *, suite: str | None = None, scenarios=None, seed: int = 0,
                 video: bool = False, episodes: int | None = None, assets_dir: str | Path | None = None,
                 timeout_min: float | None = None, spawn=None, log=print, workers=1,
                 video_scenarios=None) -> dict:
    """Evaluate ``policy`` in child processes. Never raises for an eval/render failure.

    ``timeout_min`` bounds all attempts together (None = no limit). ``workers`` and
    ``video_scenarios`` go to ``envsuite.evaluate`` (see ``xfarm.evaluate.run_eval``).
    Returns ``{"eval_status", "results" (dict | None), "video", "gl", "attempts", "error"}``.
    """
    t0 = time.monotonic()
    budget_s = float(timeout_min) * 60 if timeout_min else None

    def remaining() -> float | None:
        return None if budget_s is None else budget_s - (time.monotonic() - t0)

    spawn = spawn or _spawn
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    spec = {"policy": str(policy), "out_dir": str(out_dir), "suite": suite, "scenarios": scenarios,
            "seed": int(seed), "episodes": None if episodes is None else int(episodes),
            "workers": workers, "video_scenarios": video_scenarios}
    attempts: list[dict] = []
    gls = gl_order()

    def attempt(gl: str, vid: bool) -> dict | None:
        _clean(out_dir)
        left = remaining()
        if left is not None and left < 30:
            log("[xfarm][warn] eval time budget used up; no further attempt")
            return None
        sp = out_dir / f"_eval_spec_{gl}{'_video' if vid else ''}.json"
        soft = None if left is None else max(0.0, left - max(60.0, SOFT_MARGIN * left))
        sp.write_text(json.dumps({**spec, "video": vid, "deadline_s": soft}), encoding="utf-8")
        env = osutil.gl_env({**os.environ, "PYTHONUNBUFFERED": "1"}, gl)
        if assets_dir:
            env.setdefault("DHAV_ASSETS_DIR", str(assets_dir))
        log(f"[xfarm] eval attempt {len(attempts) + 1}: MUJOCO_GL={gl} video={vid} (subprocess)")
        rc, tail = spawn([sys.executable, "-m", "xfarm.safe_eval", str(sp)], env, left)
        sp.unlink(missing_ok=True)
        rp = out_dir / "results.json"
        ok = rc == 0 and rp.is_file()
        rec = {"gl": gl, "video": vid, "returncode": rc, "ok": ok}
        if not ok:
            rec["timed_out"] = TIMEOUT_MARK in tail
            rec["crashed"] = crashed(rc) and not rec["timed_out"]
            rec["log_tail"] = tail[-1500:]
            log(f"[xfarm][warn] eval attempt failed (exit {rc}{', crashed' if crashed(rc) else ''})")
        attempts.append(rec)
        return json.loads(rp.read_text(encoding="utf-8")) if ok else None

    res, status, used_gl, used_video = None, "failed", None, False
    if not attempts and remaining() is not None and remaining() < 30:
        return {"eval_status": "failed", "results": None, "video": False, "gl": None, "attempts": [],
                "error": "no time left for the eval"}
    if video:
        for gl in gls:
            res = attempt(gl, True)
            if res is not None:
                status, used_gl, used_video = "ok", gl, True
                break
            last = attempts[-1]
            if last["timed_out"]:
                break  # slow rendering: another backend is no faster, go straight to no video
            if not (last["crashed"] or RENDER_HINT.search(last["log_tail"])):
                break  # a plain Python error: another GL backend will not help
    if res is None:
        res = attempt(gls[0], False)
        if res is not None:
            status, used_gl = ("no_video" if video else "ok"), gls[0]
    if res is not None and res.get("incomplete"):
        status = "partial"
    out = {"eval_status": status, "results": res, "video": used_video, "gl": used_gl, "attempts": attempts}
    if res is not None and res.get("incomplete"):
        out["incomplete"] = res["incomplete"]
    if res is None and not attempts:
        out["error"] = "eval time budget used up before an attempt could start"
    elif res is None:
        last = attempts[-1]
        out["error"] = f"eval subprocess exit {last['returncode']}: " + (last["log_tail"].strip().splitlines() or [""])[-1][-300:]
    return out


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    spec = json.loads(Path(argv[0]).read_text(encoding="utf-8"))
    from .evaluate import run_eval, summary_line
    res = run_eval(None, spec["policy"], Path(spec["out_dir"]), scenarios=spec.get("scenarios"),
                   seed=spec.get("seed", 0), video=bool(spec.get("video")), episodes=spec.get("episodes"),
                   suite=spec.get("suite"), workers=spec.get("workers") or 1,
                   video_scenarios=spec.get("video_scenarios"), deadline_s=spec.get("deadline_s"))
    print(f"[xfarm] eval: {summary_line(res)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
