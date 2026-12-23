#!/usr/bin/env python3
"""SubagentStop hook: a write agent that worked in a worktree commits there.

Agents started with isolation: worktree hand their work back as a branch.
An uncommitted change leaves nothing for the supervisor to merge, so it
ends up copying files by hand or losing them when the worktree is cleaned
up. This hook blocks the agent from finishing once, with instructions, if
its worktree holds uncommitted work. Read-only agents and agents in the
main tree are never asked.

  exit 0  -> the agent may finish
  exit 2  -> keep going; stderr says what to do
"""
import json
import os
import subprocess
import sys

from _common import load_scopes, project_root, read_input, worktree_of


def agent_cwd(data, root):
    """The agent's working directory: from the hook input if it points into
    a worktree, otherwise from the agent's own transcript."""
    cwd = data.get("cwd")
    if cwd and worktree_of(cwd, root):
        return cwd
    path = data.get("agent_transcript_path")
    if not path:
        return cwd
    try:
        with open(path) as handle:
            for line in handle:
                try:
                    row = json.loads(line)
                except ValueError:
                    continue
                if isinstance(row, dict) and row.get("cwd"):
                    return row["cwd"]
    except OSError:
        pass
    return cwd


def main():
    data = read_input()
    agent = data.get("agent_type")
    if not agent or data.get("stop_hook_active"):
        return
    if agent in load_scopes().get("read_only", []):
        return
    root = project_root(data)
    cwd = agent_cwd(data, root)
    tree = worktree_of(cwd, root) if cwd else None
    if not tree or not os.path.isdir(tree):
        return
    proc = subprocess.run(
        ["git", "-C", tree, "status", "--porcelain", "--", ".", ":(exclude).claude"],
        capture_output=True, text=True, timeout=60,
    )
    if proc.returncode != 0 or not proc.stdout.strip():
        return
    print(
        "worktree-commit: your worktree %s has uncommitted changes:\n%s\n"
        "Commit them on this worktree branch before you report, so the supervisor "
        "can merge it: git add -A && git commit -m \"<what you changed>\". "
        "Do not copy files into the main tree." % (tree, proc.stdout.strip()[:1500]),
        file=sys.stderr,
    )
    sys.exit(2)


if __name__ == "__main__":
    try:
        main()
    except SystemExit:
        raise
    except Exception as exc:  # never trap an agent because the hook broke
        print("worktree-commit: hook error (%s), not checked." % exc, file=sys.stderr)
        sys.exit(0)
