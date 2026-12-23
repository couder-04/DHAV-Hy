"""Find the 5 repos, which sit next to xfarm-cli, and compare them with the versions in repos.lock."""
import subprocess
from dataclasses import dataclass
from pathlib import Path

import yaml

REPOS = ("dark", "benchmarks", "environments", "GPU_Runner", "xfarm")


@dataclass
class RepoIssue:
    repo: str
    problem: str
    fix: str
    blocking: bool = True


def load_lock(path) -> dict:
    return yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}


def find_repos(root) -> dict[str, Path]:
    """{repo: folder} for each repo present in `root`."""
    return {name: Path(root) / name for name in REPOS if (Path(root) / name).is_dir()}


def _head(path: Path) -> str | None:
    p = subprocess.run(["git", "-C", str(path), "rev-parse", "--show-toplevel", "HEAD"], capture_output=True, text=True)
    if p.returncode != 0:
        return None
    top, head = p.stdout.split()
    return head if Path(top).resolve() == path.resolve() else None


def check_repos(root, lock: dict) -> list[RepoIssue]:
    """A missing repo blocks. A different commit only warns, so people can develop in the repos."""
    issues = []
    for name, entry in lock.items():
        path = Path(root) / name
        if not path.is_dir():
            issues.append(RepoIssue(name, "missing", f"git clone {entry['url']} {path}"))
            continue
        head = _head(path)
        if head is None:
            issues.append(RepoIssue(name, "not a git repo", f"move {path} away, then: git clone {entry['url']} {path}"))
        elif name != "GPU_Runner" and entry.get("commit") and head != entry["commit"]:    # the bridge commits there all day
            issues.append(RepoIssue(name, f"on commit {head[:10]}, tested with {entry['commit'][:10]}",
                                    f"git -C {path} checkout {entry['commit']}", blocking=False))
    return issues
