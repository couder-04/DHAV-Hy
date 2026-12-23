"""Minimal git plumbing via subprocess. Auth: ``GITHUB_TOKEN`` (env, never argv) or your
credential helper (``gh auth setup-git``)."""

from __future__ import annotations

import base64
import os
import shutil
import subprocess
from pathlib import Path


class GitError(RuntimeError):
    pass


def git_env(extra: dict | None = None) -> dict:
    env = dict(os.environ)
    env.setdefault("GIT_TERMINAL_PROMPT", "0")
    tok = env.get("GITHUB_TOKEN") or env.get("GH_TOKEN")
    if tok:
        basic = base64.b64encode(f"x-access-token:{tok}".encode()).decode()
        n = int(env.get("GIT_CONFIG_COUNT", "0"))
        env["GIT_CONFIG_COUNT"] = str(n + 1)
        env[f"GIT_CONFIG_KEY_{n}"] = "http.https://github.com/.extraheader"
        env[f"GIT_CONFIG_VALUE_{n}"] = f"AUTHORIZATION: basic {basic}"
    env.update(extra or {})
    return env


def git(*args: str, cwd: Path | None = None, check: bool = True, capture: bool = True) -> str:
    if not shutil.which("git"):
        raise GitError("git not found on PATH")
    p = subprocess.run(["git", *args], cwd=cwd, env=git_env(), text=True,
                       capture_output=capture, encoding="utf-8")
    if check and p.returncode != 0:
        raise GitError(f"git {' '.join(args)} failed ({p.returncode}): {(p.stderr or '').strip()}")
    return (p.stdout or "").strip()


def ok(*args: str, cwd: Path | None = None) -> bool:
    try:
        git(*args, cwd=cwd)
        return True
    except GitError:
        return False


def head_commit(repo: Path) -> str | None:
    try:
        return git("rev-parse", "HEAD", cwd=repo)
    except GitError:
        return None


def is_dirty(repo: Path) -> bool:
    try:
        return bool(git("status", "--porcelain", cwd=repo))
    except GitError:
        return False


def origin_url(repo: Path) -> str | None:
    try:
        return git("remote", "get-url", "origin", cwd=repo) or None
    except GitError:
        return None


def commit_all(repo: Path, message: str, paths: list[str] | None = None) -> bool:
    git("add", "-A", *(paths or ["."]), cwd=repo)
    if not git("status", "--porcelain", cwd=repo):
        return False
    git("-c", "user.name=xfarm", "-c", "user.email=xfarm@localhost", "commit", "-q", "-m", message,
        cwd=repo) if not ok("config", "user.email", cwd=repo) else git("commit", "-q", "-m", message, cwd=repo)
    return True
