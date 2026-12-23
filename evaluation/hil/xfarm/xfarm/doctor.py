"""``xfarm doctor``: check the local toolchain and config."""

from __future__ import annotations

import importlib
import os
import shutil
import subprocess
import sys

from .config import Config, is_placeholder


def _cmd(*argv: str) -> tuple[bool, str]:
    if not shutil.which(argv[0]):
        return False, "not found"
    p = subprocess.run(list(argv), text=True, capture_output=True, encoding="utf-8")
    return p.returncode == 0, (p.stdout or p.stderr).strip().splitlines()[0] if (p.stdout or p.stderr) else ""


def checks(cfg: Config) -> list[tuple[str, bool | None, str]]:
    out: list[tuple[str, bool | None, str]] = []
    v = sys.version_info
    out.append(("python", (3, 10) <= v[:2] < (3, 14), sys.version.split()[0]))
    out.append(("uv", *_cmd("uv", "--version")))
    out.append(("git", *_cmd("git", "--version")))
    if os.environ.get("GITHUB_TOKEN") or os.environ.get("GH_TOKEN"):
        out.append(("github auth", True, "GITHUB_TOKEN set (this laptop only)"))
    else:
        ok, msg = _cmd("gh", "auth", "status")
        out.append(("github auth", ok, "gh logged in (this laptop only)" if ok else
                    "this laptop's queue/benchmarks sync: `gh auth login && gh auth setup-git` or set GITHUB_TOKEN"))
    out.extend(remote_code_checks(cfg))
    ok, msg = _cmd("kaggle", "--version")
    out.append(("kaggle cli", ok or None, msg if ok else "optional (workers serving kaggle): uv pip install kaggle"))
    pool = cfg.get_path("kaggle", "pool_file")
    out.append(("kaggle pool", (pool and pool.is_file()) or None, str(pool) if pool and pool.is_file() else "secrets/pool.enc missing (admin: xfarm pool init)"))
    assets = cfg.get_path("paths", "assets_dir")
    out.append(("robot assets", bool(assets and assets.is_dir()) or None,
                str(assets) if assets else "set DHAV_ASSETS_DIR or paths.assets_dir"))
    st = cfg.get_path("paths", "starter_dir")
    out.append(("starter kit", bool(st and st.is_dir()) or None, str(st) if st else "set paths.starter_dir (training only)"))
    for key in ("task_id", "task_module"):
        val = cfg["train"].get(key)
        out.append((f"train.{key}", not is_placeholder(val) or None, "set" if not is_placeholder(val) else "<FILL_ME> in config/xfarm.yaml"))
    try:
        import envsuite
        want = cfg["envsuite"]["tag"].lstrip("v")
        out.append(("envsuite", envsuite.__version__ == want,
                    f"{envsuite.__version__} suite {envsuite.SUITE_VERSION} (pinned {cfg['envsuite']['tag']})"))
        sv = cfg["envsuite"].get("suite_version")
        have = tuple(getattr(envsuite, "SUITES", (envsuite.SUITE_VERSION,)))
        out.append(("eval suite", (not sv or sv in have),
                    f"{sv or envsuite.SUITE_VERSION} (envsuite knows {', '.join(have)})"))
    except Exception as e:  # noqa: BLE001
        out.append(("envsuite", False, f"import failed: {e}"))
    try:
        import pygame  # noqa: F401
        out.append(("pygame", True, "gamepad teleop available"))
    except Exception:  # noqa: BLE001
        out.append(("pygame", None, "optional (gamepad for xfarm teleop): uv sync --extra teleop"))
    for mod in ("mjlab", "torch"):
        try:
            m = importlib.import_module(mod)
            out.append((mod, True, getattr(m, "__version__", "ok")))
        except Exception:  # noqa: BLE001
            out.append((mod, None, "not installed (needed for training: uv sync --extra train)"))
    try:
        from envsuite.render import probe_rendering
        ok, msg = probe_rendering()
        out.append(("mujoco render", ok or None, msg or "ok"))
    except Exception as e:  # noqa: BLE001
        out.append(("mujoco render", None, f"skipped: {e}"))
    if pool and pool.is_file() and not is_placeholder((cfg.get("kaggle") or {}).get("starter_dataset")):
        if os.environ.get("XFARM_POOL_PASSWORD") and shutil.which("kaggle"):
            try:
                out.extend(starter_access_checks(cfg))
            except Exception as e:  # noqa: BLE001
                out.append(("starter dataset", None, f"pool check skipped: {e}"))
        else:
            out.append(("starter dataset", None, ("not checked per account (needs XFARM_POOL_PASSWORD and the "
                        "kaggle CLI); run `xfarm pool check`")))
    try:
        from .specs import doctor_rows
        out.extend(doctor_rows())
    except Exception as e:  # noqa: BLE001
        out.append(("local specs", None, f"skipped: {e}"))
    bench = cfg.get_path("paths", "benchmarks_clone")
    out.append(("benchmarks clone", bool(bench and bench.is_dir()) or None, str(bench)))
    return out


def remote_code_checks(cfg: Config) -> list[tuple[str, bool | None, str]]:
    """How remote jobs get envsuite + xfarm. archive (default) needs no GitHub token on Kaggle/Colab."""
    from . import codepack, gitutil
    try:
        src = codepack.code_source(cfg)
    except codepack.PackError as e:
        return [("remote code", False, str(e))]
    out: list[tuple[str, bool | None, str]] = []
    if "code_source" in (cfg.get("kaggle") or {}):
        out.append(("kaggle.code_source", None, "ignored (deprecated): use remote.code_source: archive|git"))
    if src == "git":
        out.append(("remote code", None, ("remote.code_source=git: remote pip clones GitHub; private repos need a "
                    "GITHUB_TOKEN secret attached to each kernel/notebook (API-pushed Kaggle kernels can't). "
                    "Prefer archive")))
        return out
    commit = gitutil.head_commit(cfg.root)
    if not commit:
        return out + [("remote code", None, "archive: not a git checkout here, cannot build a code pack")]
    pin = codepack.pinned_envsuite(cfg, commit)
    try:
        repo, sha = codepack.resolve_envsuite(cfg, pin, clone=False)
        out.append(("remote code", True, (f"archive (no GitHub token needed remotely): envsuite {pin['tag']} "
                    f"@ {sha[:10]} from {repo}")))
    except codepack.PackError as e:
        out.append(("remote code", False, f"archive: {e}"))
    if pin["tag"] != cfg["envsuite"]["tag"]:
        out.append(("envsuite pin", None, (f"config envsuite.tag {cfg['envsuite']['tag']} != {pin['tag']} pinned by "
                    "pyproject at HEAD; remote jobs use the pyproject pin")))
    return out


def starter_access_checks(cfg: Config, pool=None, runner=None) -> list[tuple[str, bool | None, str]]:
    """One row per enabled pool account: can it see ``kaggle.starter_dataset``? Uses each account's
    own credentials (Kaggle API ``datasets status``). A private dataset must be shared with every
    pool account, or that account's jobs die at bootstrap."""
    ds = (cfg.get("kaggle") or {}).get("starter_dataset")
    if is_placeholder(ds):
        return [("starter dataset", None, "kaggle.starter_dataset not set")]
    if pool is None:
        from .pool import Pool
        pool = Pool(cfg.get_path("kaggle", "pool_file"))
    if runner is None:
        from .runners.kaggle import KaggleRunner
        runner = KaggleRunner(cfg, pool=pool)
    out: list[tuple[str, bool | None, str]] = []
    for a in pool.accounts():
        ok, msg = runner.starter_access(a)
        out.append((f"starter @ {a['name']}", ok, msg))
    return out or [("starter dataset", None, "no enabled pool accounts")]


def doctor(cfg: Config) -> int:
    bad = 0
    for name, ok, msg in checks(cfg):
        mark = "ok  " if ok else ("warn" if ok is None else "FAIL")
        bad += ok is False
        print(f"[{mark}] {name:<16} {msg}")
    return 1 if bad else 0
