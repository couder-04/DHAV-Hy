"""Thin wrapper over the frozen suite: ``envsuite.evaluate`` -> results.json."""

from __future__ import annotations

import json
import time
import os
from pathlib import Path

from .config import Config
from .results import dash_time


def suite_info() -> dict:
    import envsuite
    return {"envsuite_version": envsuite.__version__, "suite_version": envsuite.SUITE_VERSION,
            "suites": list(getattr(envsuite, "SUITES", (envsuite.SUITE_VERSION,))),
            "scenarios": envsuite.list_scenarios()}


def pinned_suite(cfg: Config | None, suite: str | None = None) -> str | None:
    """The suite to evaluate: explicit > config ``envsuite.suite_version`` > envsuite default.

    envsuite >= 1.1 evaluates every older suite too (``SUITES``); 1.0 only knows ``v1``.
    """
    import envsuite
    want = suite or (cfg["envsuite"].get("suite_version") if cfg is not None else None)
    if not want:
        return None
    have = tuple(getattr(envsuite, "SUITES", (envsuite.SUITE_VERSION,)))
    if want not in have:
        raise RuntimeError(f"envsuite {envsuite.__version__} has suites {list(have)}, not the pinned {want}; "
                           "reinstall (uv sync, then xfarm doctor)")
    return want


def run_dir_of(path: Path) -> Path | None:
    """``path`` if it is a run folder (``<run>/policy/...``, e.g. ``runs/<exp>/<id>`` or a job's ``out/``)."""
    path = Path(path)
    if path.is_dir() and not any((path / n).is_file() for n in POLICY_NAMES) and \
            any((path / "policy" / n).is_file() for n in POLICY_NAMES):
        return path
    return None


POLICY_NAMES = ("final.pt", "policy.pt", "policy.onnx", "policy.py")


def find_policy(path: Path) -> Path:
    """Accept a policy file, a dir containing final.pt / policy.pt / policy.onnx / policy.py,
    or a run folder whose ``policy/`` holds one (``runs/<exp>/<id>``, ``.../out``)."""
    path = Path(path)
    if path.is_dir():
        for d in (path, path / "policy", path / "out" / "policy"):
            for n in POLICY_NAMES:
                if (d / n).is_file():
                    return d / n
        raise FileNotFoundError(f"no final.pt/policy.pt/.onnx/.py in {path} (or its policy/ folder)")
    return path


def record_eval(run_dir: Path, res: dict, video: bool) -> bool:
    """After a local ``xfarm eval <run>``: put the scores into ``<run>/job_result.json`` so
    ``xfarm results`` / ``publish`` see them. False if the run has no job_result.json."""
    p = Path(run_dir) / "job_result.json"
    if not p.is_file():
        return False
    jr = json.loads(p.read_text(encoding="utf-8"))
    jr.update({"aggregate": res.get("aggregate"), "suite_version": res.get("suite_version"),
               "envsuite_version": res.get("envsuite_version"),
               "eval_status": "partial" if res.get("incomplete") else ("ok" if video else "no_video"),
               "eval_where": "local"})
    if res.get("incomplete"):
        jr["eval_incomplete"] = res["incomplete"]
    else:
        jr.pop("eval_incomplete", None)
    jr["warnings"] = [w for w in jr.get("warnings", []) if not str(w).startswith(("eval", "collected without eval"))]
    jr.pop("local_eval", None)
    if jr.get("status") != "done" and any((Path(run_dir) / "policy" / n).is_file() for n in POLICY_NAMES):
        jr["status"] = "done"
    p.write_text(json.dumps(jr, indent=2), encoding="utf-8")
    return True


MB_PER_WORKER = 1200  # one spawned envsuite worker (python + mujoco + torch policy) peaks at ~0.7-1 GB


def _available_mb() -> int | None:
    """Free memory in MB (Linux MemAvailable; macOS/other: half the physical RAM), or None."""
    try:
        with open("/proc/meminfo", encoding="utf-8") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) // 1024
    except OSError:
        pass
    try:
        return int(os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE") / 2 / 2**20)
    except (ValueError, OSError, AttributeError):
        return None


def resolve_workers(value=None, jobs: int | None = None) -> int:
    """``eval.workers``: an int, or ``auto``/None/0 -> min(CPUs, free RAM / ~1.2 GB, jobs), at least 1.

    Workers only change wall time: envsuite seeds each (scenario, seed) job the same way
    in a worker as in-process, so scores are identical to a serial run.
    """
    if value not in (None, "", "auto", 0, "0"):
        n = max(1, int(value))
    else:
        n = os.cpu_count() or 1
        mb = _available_mb()
        if mb is not None:
            n = min(n, max(1, (mb - 500) // MB_PER_WORKER))
    if jobs:
        n = min(n, int(jobs))
    return max(1, n)


def resolve_video_scenarios(value, suite: str | None = None) -> list[str] | None:
    """``eval.video_scenarios``: ``dash`` (default: the dash scenarios only), ``all`` (None:
    every scenario) or an explicit list. Videos never change a score; on a CPU they are
    ~80% of the eval wall time."""
    if value in (None, "all", True):
        return None
    if value in ("none", False):
        return []
    if value == "dash":
        try:
            import envsuite
            from envsuite.scenarios import get_env
            from envsuite.suites import get_profile
            ids = list(get_profile(suite or envsuite.SUITE_VERSION).env_ids)
            return [n for n in ids if getattr(get_env(n), "score_kind", None) == "dash" or n.startswith("dash")]
        except Exception:  # noqa: BLE001 - old envsuite: film everything
            return None
    if isinstance(value, str):
        return [v.strip() for v in value.split(",") if v.strip()]
    return [str(v) for v in value]


def _supported(fn, names: list[str]) -> set[str]:
    import inspect
    try:
        params = inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return set()
    return {n for n in names if n in params}


def run_eval(cfg: Config | None, policy: str | Path, out_dir: Path, scenarios=None, seed: int = 0,
             video: bool = False, episodes: int | None = None, suite: str | None = None,
             workers=1, *, video_scenarios=None, deadline_s: float | None = None) -> dict:
    """Evaluate on the pinned suite (``envsuite.suite_version``).

    ``episodes`` None = the suite's seed count (3 for v1.2+). Video is off unless asked.
    ``workers`` (int or ``auto``), ``video_scenarios`` and ``deadline_s`` are passed to
    envsuite when it supports them.
    """
    import envsuite
    if cfg is not None:
        assets = cfg.get_path("paths", "assets_dir")
        if assets:
            os.environ.setdefault("DHAV_ASSETS_DIR", str(assets))
    want = pinned_suite(cfg, suite)
    spec = policy
    if isinstance(policy, (str, Path)) and Path(policy).exists():
        spec = str(find_policy(Path(policy)))
    out_dir = Path(out_dir)
    kw = {"suite": want} if want and hasattr(envsuite, "SUITES") else {}
    if episodes is None:  # the suite's own count; older envsuite wrappers default to 1, so ask the profile
        try:
            from envsuite.suites import get_profile
            episodes = get_profile(want).default_episodes
        except Exception:  # noqa: BLE001 - suites without profiles
            episodes = 1
    have = _supported(envsuite.evaluate, ["workers", "video_scenarios", "deadline_s"])
    if "workers" in have:
        # envsuite without video_scenarios (the v1.2.1 tag) loads the policy with each episode's
        # seed in its worker processes, so its parallel scores could differ from serial: stay serial
        kw["workers"] = resolve_workers(workers) if "video_scenarios" in have else 1
    if isinstance(video_scenarios, str) or video_scenarios is True or video_scenarios is False:
        video_scenarios = resolve_video_scenarios(video_scenarios, want)
    if video and video_scenarios is not None and "video_scenarios" in have:
        kw["video_scenarios"] = list(video_scenarios)
    if deadline_s is not None and "deadline_s" in have:
        kw["deadline_s"] = max(0.0, float(deadline_s))
    names = list(scenarios) if scenarios else _suite_scenarios(want)
    watch = ProgressWatcher(out_dir, names, seed, int(episodes or 1))
    watch.start()
    try:
        res = envsuite.evaluate(spec, scenarios=scenarios, out_dir=str(out_dir), seed=seed,
                                video=video, episodes=episodes, **kw)
    finally:
        watch.stop()
    if not (out_dir / "results.json").is_file():  # be robust to suites that only return
        (out_dir / "results.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    return res


def _suite_scenarios(suite: str | None) -> list[str]:
    try:
        from envsuite.suites import get_profile
        return list(get_profile(suite).env_ids)
    except Exception:  # noqa: BLE001 - progress lines are best effort
        return []


class ProgressWatcher:
    """Per-scenario progress for a running ``envsuite.evaluate`` (which has no callback).

    Polls ``out_dir/details``: envsuite writes ``<name>.json`` for each scenario's first
    episode and ``<name>_s<seed>.json`` for the others (v1.2+), from whichever worker
    process ran it, so one watcher in the parent sees parallel workers too."""

    def __init__(self, out_dir: Path, names: list[str], seed: int, episodes: int, every_s: float = 5.0,
                 log=None):
        self.dir = Path(out_dir) / "details"
        self.names, self.seed, self.episodes, self.every_s = list(names), int(seed), max(1, episodes), every_s
        self.log = log or (lambda m: print(m, flush=True))
        self.t0 = time.time() - 1.0  # files from an earlier eval into the same folder don't count
        self.seen: dict[str, set] = {}
        self.done: list[str] = []
        self._stop = None
        self._thread = None

    def _files(self, name: str) -> list[str]:
        want = [f"{name}.json"] + [f"{name}_s{self.seed + k}.json" for k in range(1, self.episodes)]
        out = []
        for n in want:
            try:
                if (self.dir / n).stat().st_mtime >= self.t0:
                    out.append(n)
            except OSError:
                pass
        return out

    def poll(self) -> None:
        n = len(self.names)
        for name in self.names:
            if name in self.done:
                continue
            got = set(self._files(name))
            new = got - self.seen.get(name, set())
            if not new:
                continue
            self.seen[name] = got
            if len(got) >= self.episodes:
                self.done.append(name)
                self.log(f"[xfarm][eval] {len(self.done)}/{n} scenarios done: {name}")
            else:
                self.log(f"[xfarm][eval] {name}: episode {len(got)}/{self.episodes} "
                         f"({len(self.done)}/{n} scenarios done)")

    def start(self) -> None:
        import threading
        if not self.names:
            return
        self.log(f"[xfarm][eval] {len(self.names)} scenarios x {self.episodes} episodes (seed {self.seed}+)")
        self._stop = threading.Event()

        def loop():
            while not self._stop.wait(self.every_s):
                self.poll()
        self._thread = threading.Thread(target=loop, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        if self._stop is None:
            return
        self._stop.set()
        self._thread.join(5)
        self.poll()


def summary_line(res: dict) -> str:
    a = res.get("aggregate", {})
    line = (f"suite={res.get('suite_version')} score={a.get('score')} falls={a.get('falls')} "
            f"rmse_vx={a.get('mean_rmse_vx')} cot={a.get('mean_cot')} ({len(res.get('scenarios', {}))} scenarios)")
    if res.get("incomplete"):
        line += f" INCOMPLETE (skipped {len(res['incomplete'].get('skipped_scenarios', []))} scenarios)"
    if "dash_100m" in (res.get("scenarios") or {}):
        line += f" dash_100m={dash_time(res)}s"
    return line
