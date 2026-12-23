#!/usr/bin/env python3
"""PreToolUse hook for Agent and EnterWorktree.

Enforces the parts of the routing policy that weak supervisor models skip:
  - every Agent call names an agent installed in .claude/agents/, so work
    never lands on a built-in agent (general-purpose, Explore, ...) that has
    no tier and no write scope
  - the supervisor does not enter worktrees; those are for parallel agents
  - write agents run in the foreground (run_in_background: false), because a
    headless session can exit while a background agent is still working
  - once the supervisor delegates anything beyond sizing (triage), the
    session is marked "delegated" and guard_write / guard_bash stop the
    supervisor from editing project files itself

Exit 2 blocks, with the reason on stderr.
"""
import os
import sys

from _common import fingerprint, head, load_scopes, load_state, project_root, read_input, save_state

SIZING_ONLY = {"triage"}


def deny(reason):
    print("guard-agent: " + reason, file=sys.stderr)
    sys.exit(2)


def roster(root):
    folder = os.path.join(root, ".claude", "agents")
    try:
        return sorted(name[:-3] for name in os.listdir(folder) if name.endswith(".md"))
    except OSError:
        return []


def main():
    data = read_input()
    tool = data.get("tool_name")
    root = project_root(data)
    is_supervisor = not data.get("agent_type")

    if tool == "EnterWorktree":
        if is_supervisor:
            deny("the supervisor stays in the main tree. Start a write agent with "
                 "isolation: worktree instead, then merge its work here.")
        return

    if tool != "Agent":
        return
    tool_input = data.get("tool_input") or {}
    kind = tool_input.get("subagent_type")
    names = roster(root)
    if kind not in names:
        deny("subagent_type %r is not an installed agent. Use one of: %s."
             % (kind, ", ".join(names) or "(none installed)"))

    # Write agents run in the foreground. A headless session can end while a
    # background agent is still working, which strands its changes. Several
    # foreground Agent calls in one message still run in parallel.
    if kind not in load_scopes().get("read_only", []) and tool_input.get("run_in_background") is not False:
        deny("%s writes files, so start it with run_in_background: false. To run "
             "several in parallel, put all the Agent calls in one message." % kind)

    if is_supervisor and kind not in SIZING_ONLY:
        session = data.get("session_id")
        state = load_state(root, session)
        if state is None:
            state = {"baseline": fingerprint(root), "verified": None, "blocks": 0,
                     "head": head(root), "trees": {}}
        if not state.get("delegated"):
            state["delegated"] = True
            save_state(root, session, state)


if __name__ == "__main__":
    try:
        main()
    except SystemExit:
        raise
    except Exception as exc:  # fail closed, and say why
        deny("hook error (%s: %s). Fix the hook or remove it by hand." % (type(exc).__name__, exc))
