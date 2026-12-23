#!/usr/bin/env python3
"""PreToolUse hook for Write, Edit and NotebookEdit.

Blocks (exit 2, reason on stderr) when the target is:
  - outside the project, the agent's working directory and temp space
  - a secret, a lockfile, git internals or one of the guardrail files
  - outside the calling subagent's write scope (agent-scopes.json)

This is a tripwire for honest mistakes by weak models. The sandbox is the
actual boundary.
"""
import os
import re
import sys
import tempfile

from _common import load_scopes, project_root, read_input, supervisor_delegated, worktree_of

LOCKFILES = {
    "package-lock.json", "npm-shrinkwrap.json", "yarn.lock", "pnpm-lock.yaml",
    "bun.lock", "bun.lockb", "poetry.lock", "uv.lock", "Pipfile.lock",
    "Cargo.lock", "Gemfile.lock", "go.sum", "composer.lock",
}
ENV_TEMPLATES = {".env.example", ".env.sample", ".env.template", ".env.dist"}
GUARDRAILS = (
    ".claude/hooks/",
    ".claude/state/",
    ".claude/settings.json",
    ".claude/settings.local.json",
    ".claude/verify.sh",
)
WORKTREE_PREFIX = re.compile(r"^\.claude/worktrees/[^/]+/")


def deny(reason):
    print("guard-write: " + reason, file=sys.stderr)
    sys.exit(2)


def inside(path, parent):
    return path == parent or path.startswith(parent.rstrip(os.sep) + os.sep)


def main():
    data = read_input()
    tool_input = data.get("tool_input") or {}
    raw = tool_input.get("file_path") or tool_input.get("notebook_path")
    if not raw:
        return

    cwd = os.path.realpath(data.get("cwd") or os.getcwd())
    root = project_root(data)
    path = os.path.realpath(os.path.join(cwd, os.path.expanduser(raw)))
    home = os.path.realpath(os.path.expanduser("~"))

    temp_roots = {
        os.path.realpath(p)
        for p in ("/tmp", tempfile.gettempdir(), data.get("scratchpad_dir") or "/tmp")
    }
    claude_owned = [
        os.path.join(home, ".claude", "projects"),
        os.path.join(home, ".claude", "plans"),
    ]
    # Project rules come first, so a project that happens to live under a
    # temp directory is still protected.
    base = next((b for b in (root, cwd) if inside(path, b)), None)
    if base is None:
        if any(inside(path, p) for p in temp_roots) or any(inside(path, p) for p in claude_owned):
            return
        deny("%s is outside the project (%s)." % (path, root))

    # An agent started with isolation: worktree must stay in its worktree.
    # Writing to the main tree by absolute path defeats the isolation and
    # Claude Code then discards the empty worktree.
    tree = worktree_of(cwd, root) if data.get("agent_type") else None
    if tree and not inside(path, tree):
        deny("you are working in the worktree %s. Write inside it (use paths relative "
             "to your working directory), not to %s." % (tree, path))

    rel = os.path.relpath(path, base).replace(os.sep, "/")
    rel = WORKTREE_PREFIX.sub("", rel)
    name = os.path.basename(path)

    if (name == ".env" or name.startswith(".env.")) and name not in ENV_TEMPLATES:
        deny("%s holds secrets. A human edits it." % rel)
    if name in LOCKFILES:
        deny("%s is a lockfile. Change it with the package manager, not by hand." % rel)
    if rel == ".git" or rel.startswith(".git/"):
        deny("git internals are off limits.")
    for guarded in GUARDRAILS:
        if rel == guarded or (guarded.endswith("/") and rel.startswith(guarded)):
            deny("%s is a guardrail file. A human edits it outside Claude Code." % rel)

    agent = data.get("agent_type")
    if not agent:
        if supervisor_delegated(data):
            deny("this task is delegated, so the supervisor does not edit %s itself. "
                 "Brief the implementer (or tester) with this change instead." % rel)
        return
    scopes = load_scopes()
    if agent in scopes.get("read_only", []):
        deny("the %s agent is read-only. Report the change you want under NEXT." % agent)
    patterns = scopes.get("write_patterns", {}).get(agent)
    if patterns and not any(re.search(p, rel) for p in patterns):
        deny("the %s agent may not write %s. It is outside this role's scope." % (agent, rel))


if __name__ == "__main__":
    try:
        main()
    except SystemExit:
        raise
    except Exception as exc:  # fail closed, and say why
        deny("hook error (%s: %s). Fix the hook or remove it by hand." % (type(exc).__name__, exc))
