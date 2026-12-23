"""Check that this machine can use the pipeline, and say how to fix what it can't."""
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

from .repos import check_repos, load_lock

GITHUB_TEST = "https://github.com/energy-dust/xfarm-cli.git"


@dataclass
class Check:
    name: str
    ok: bool
    fix: str
    warning: str = ""


def github_reachable() -> bool:
    """Can this machine read the team's private repos?"""
    try:
        p = subprocess.run(["git", "ls-remote", "--exit-code", GITHUB_TEST, "HEAD"], capture_output=True, timeout=30,
                           env=_no_prompt())
    except (OSError, subprocess.TimeoutExpired):
        return False
    return p.returncode in (0, 2)     # 2: reachable, but the repo has no commits yet


def _no_prompt():
    import os
    return dict(os.environ, GIT_TERMINAL_PROMPT="0")


NOREPLY = "@users.noreply.github.com"


def git_email(repo: Path) -> str:
    p = subprocess.run(["git", "-C", str(repo), "config", "user.email"], capture_output=True, text=True)
    return p.stdout.strip()


def identity_checks(root: Path, names) -> list[Check]:
    """GitHub rejects a push whose commits carry a private email, and GPU_Runner's scrub blocks it too. Warn, don't fail."""
    out = []
    for name, path in [("xfarm-cli", root), *[(n, root.parent / n) for n in names]]:
        if not (path / ".git").exists():
            continue
        email = git_email(path)
        if email.endswith(NOREPLY):
            out.append(Check(f"git identity {name}", True, ""))
        else:
            what = f"commits use {email}" if email else "no email is set"
            out.append(Check(f"git identity {name}", True,
                             f'git -C {path} config user.email "<id>+<username>{NOREPLY}" '
                             f'&& git -C {path} config user.name "<your-github-username>"  (see "Git identity" in the README)',
                             warning=f"{what}, so a push to GitHub may be rejected"))
    return out


def run_doctor(root) -> list[Check]:
    root = Path(root).resolve()
    checks = [Check("git", bool(shutil.which("git")), "install git: https://git-scm.com/downloads")]
    if checks[0].ok:
        checks.append(Check("GitHub access", github_reachable(), "run: gh auth login && gh auth setup-git"))
    lock = load_lock(root / "repos.lock")
    issues = {i.repo: i for i in check_repos(root.parent, lock)}
    for name in lock:
        issue = issues.get(name)
        if issue is None:
            checks.append(Check(f"repo {name}", True, ""))
        elif issue.blocking:
            checks.append(Check(f"repo {name}", False, f"{issue.problem}: {issue.fix}"))
        else:
            checks.append(Check(f"repo {name}", True, issue.fix, warning=issue.problem))
    if checks[0].ok:
        checks += identity_checks(root, lock)
    return checks
