#!/usr/bin/env python3
"""One-time setup: clone the 5 repos next to this one, install xterra, then check everything.

Uses only the standard library, so it runs on a clean macOS, Windows or Linux machine.
"""
import re
import shutil
import subprocess
import sys
import venv
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PYTHONS = ("3.13", "3.12")      # what xfarm and environments support


def read_lock(path: Path) -> dict:
    """The small part of YAML repos.lock uses. PyYAML is not installed yet at this point."""
    lock, name = {}, None
    for line in path.read_text(encoding="utf-8").splitlines():
        top = re.match(r"^(\w[\w-]*):\s*$", line)
        field = re.match(r"^\s+(url|commit):\s*(\S+)\s*$", line)
        if top:
            name = top.group(1)
            lock[name] = {}
        elif field and name:
            lock[name][field.group(1)] = field.group(2)
    return lock


def clone_missing(lock: dict, parent: Path) -> list[str]:
    """Clone each missing repo at its tested commit. Repos already there are left alone. Returns any failures."""
    failed = []
    for name, entry in lock.items():
        path = parent / name
        if path.exists():
            print(f"{name}: already here, leaving it as it is")
            continue
        print(f"{name}: cloning...", flush=True)
        if subprocess.call(["git", "clone", "-q", entry["url"], str(path)]) != 0:
            failed.append(name)
            continue
        # Stay on the branch, so the person can pull, commit and push job cards.
        if entry.get("commit") and subprocess.call(["git", "-C", str(path), "reset", "-q", "--hard", entry["commit"]]) != 0:
            failed.append(name)
    return failed


def venv_bin(env: Path, name: str) -> Path:
    return env / ("Scripts" if sys.platform == "win32" else "bin") / name


def version_ok(info=None) -> bool:
    return (info or sys.version_info)[:2] in ((3, 12), (3, 13))


def other_python(which=shutil.which) -> list[str] | None:
    """A supported Python on this machine, as a command."""
    for version in PYTHONS:
        if which(f"python{version}"):
            return [which(f"python{version}")]
    if which("py"):     # the Windows launcher
        for version in PYTHONS:
            if subprocess.call(["py", f"-{version}", "--version"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL) == 0:
                return ["py", f"-{version}"]
    return None


def env_version(env: Path) -> str | None:
    """The Python version an existing .venv was made with."""
    cfg = env / "pyvenv.cfg"
    if not cfg.is_file():
        return None
    found = re.search(r"^version(?:_info)?\s*=\s*(\d+\.\d+)", cfg.read_text(encoding="utf-8"), re.M)
    return found.group(1) if found else None


def install_all(python: str, parent: Path, call=subprocess.call) -> list[str]:
    """Install everything xterra runs on this machine. Returns what could not be installed."""
    failed = []
    for name, target in (("xfarm-cli", ROOT), ("environments", parent / "environments"),
                         ("xfarm", parent / "xfarm"), ("GPU_Runner", parent / "GPU_Runner")):
        print(f"Installing {name}...", flush=True)
        if not target.is_dir() or call([python, "-m", "pip", "install", "-q", "--disable-pip-version-check", "-e", str(target)]) != 0:
            failed.append(name)
    return failed


def main() -> int:
    if not version_ok():
        other = other_python()
        if not other:
            print(f"Python 3.12 or 3.13 is needed, and this is {sys.version_info[0]}.{sys.version_info[1]}. "
                  "Install one from python.org, then run this again.")
            return 1
        print(f"Using {' '.join(other)}, because this is Python {sys.version_info[0]}.{sys.version_info[1]} and 3.12 or 3.13 is needed.")
        return subprocess.call([*other, str(Path(__file__).resolve())])
    failed = clone_missing(read_lock(ROOT / "repos.lock"), ROOT.parent)
    if failed:
        print(f"Could not clone: {', '.join(failed)}. Check your GitHub access: gh auth login && gh auth setup-git")
    env = ROOT / ".venv"
    current = f"{sys.version_info[0]}.{sys.version_info[1]}"
    if env.exists() and env_version(env) != current:
        print(f"Remaking .venv, which was made with Python {env_version(env)}.", flush=True)
        venv.create(env, with_pip=True, clear=True)
    elif not env.exists():
        print("Creating .venv...", flush=True)
        venv.create(env, with_pip=True)
    not_installed = install_all(str(venv_bin(env, "python")), ROOT.parent)
    if "xfarm-cli" in not_installed:
        print("Could not install xfarm-cli.")
        return 1
    code = subprocess.call([str(venv_bin(env, "xterra")), "doctor"])
    if not_installed:
        print(f"\nSetup isn't finished. Could not install: {', '.join(not_installed)}. Fix that and run this again.")
        return 1
    print(f"\nRun it with: {venv_bin(env, 'xterra')}")
    return 1 if failed else code


if __name__ == "__main__":
    sys.exit(main())
