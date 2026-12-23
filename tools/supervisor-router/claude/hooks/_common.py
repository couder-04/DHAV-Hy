"""Shared helpers for the hook scripts. Standard library only."""
import hashlib
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
MAX_HASHED_FILE = 5 * 1024 * 1024


def read_input():
    """Hook input arrives as one JSON object on stdin."""
    try:
        return json.load(sys.stdin)
    except Exception:
        return {}


def project_root(data):
    root = os.path.realpath(os.environ.get("CLAUDE_PROJECT_DIR") or data.get("cwd") or os.getcwd())
    # A session that entered one of its worktrees still belongs to the main
    # project: keep state and verification anchored there.
    marker = os.sep + os.path.join(".claude", "worktrees") + os.sep
    if marker in root + os.sep:
        root = (root + os.sep).split(marker, 1)[0]
    return root


def state_dir(root):
    path = os.path.join(root, ".claude", "state")
    os.makedirs(path, exist_ok=True)
    return path


def load_scopes():
    with open(os.path.join(HERE, "agent-scopes.json")) as handle:
        return json.load(handle)


def load_state(root, session_id):
    path = os.path.join(state_dir(root), "session-%s.json" % (session_id or "unknown"))
    try:
        with open(path) as handle:
            return json.load(handle)
    except Exception:
        return None


def save_state(root, session_id, state):
    path = os.path.join(state_dir(root), "session-%s.json" % (session_id or "unknown"))
    with open(path, "w") as handle:
        json.dump(state, handle)


def supervisor_delegated(data):
    """True once the supervisor (not a subagent) has handed real work to an agent
    in this session. Set by guard_agent.py."""
    if data.get("agent_type"):
        return False
    state = load_state(project_root(data), data.get("session_id")) or {}
    return bool(state.get("delegated"))


def _git(root, *args):
    proc = subprocess.run(
        ["git", "-C", root, *args], capture_output=True, timeout=60
    )
    return proc.returncode, proc.stdout


def worktree_of(path, root):
    """The .claude/worktrees/<name> directory that contains `path`, or None."""
    base = os.path.join(os.path.realpath(root), ".claude", "worktrees") + os.sep
    path = os.path.realpath(path)
    if not path.startswith(base):
        return None
    name = path[len(base):].split(os.sep, 1)[0]
    return os.path.join(base, name) if name else None


def head(root):
    code, out = _git(root, "rev-parse", "HEAD")
    return out.decode().strip() if code == 0 else None


def worktrees(root):
    """Git worktrees under <root>/.claude/worktrees/, where Claude Code and
    its agents put parallel work. fingerprint(root) cannot see them, because
    it skips .claude/."""
    code, out = _git(root, "worktree", "list", "--porcelain")
    if code != 0:
        return []
    base = os.path.join(os.path.realpath(root), ".claude", "worktrees") + os.sep
    found = []
    for line in out.decode("utf-8", "replace").splitlines():
        if line.startswith("worktree "):
            path = os.path.realpath(line[len("worktree "):])
            if path.startswith(base) and os.path.isdir(path):
                found.append(path)
    return sorted(found)


def pristine(tree, start_head):
    """True when a worktree holds no work: no changes and still at start_head."""
    if start_head is None or head(tree) != start_head:
        return False
    code, out = _git(tree, "status", "--porcelain", "--", ".", ":(exclude).claude")
    return code == 0 and not out.strip()


def fingerprint(root):
    """Hash of the working tree's content: HEAD, tracked changes, untracked files.

    Returns None outside a git repository. Everything under .claude/ is left
    out, because the hooks write their own state there.
    """
    code, _ = _git(root, "rev-parse", "--is-inside-work-tree")
    if code != 0:
        return None
    digest = hashlib.sha256()
    code, head = _git(root, "rev-parse", "HEAD")
    has_head = code == 0
    digest.update(head if has_head else b"no-head")
    listing = ["ls-files", "-z", "--others", "--exclude-standard"]
    if has_head:
        _, diff = _git(root, "diff", "HEAD", "--binary", "--", ".", ":(exclude).claude")
        digest.update(diff)
    else:
        listing.append("--cached")
    _, names = _git(root, *listing)
    for name in sorted(set(names.split(b"\0"))):
        if not name or name.startswith(b".claude/"):
            continue
        digest.update(name)
        path = os.path.join(root.encode(), name)
        try:
            size = os.path.getsize(path)
            if size > MAX_HASHED_FILE:
                digest.update(b"%d:%d" % (size, int(os.path.getmtime(path))))
            else:
                with open(path, "rb") as handle:
                    digest.update(hashlib.sha256(handle.read()).digest())
        except OSError:
            digest.update(b"unreadable")
    return digest.hexdigest()
