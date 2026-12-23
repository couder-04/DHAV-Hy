#!/usr/bin/env python3
"""SubagentStart / SubagentStop hook: one JSON line per finished subagent.

Writes .claude/state/agents.jsonl with the agent name, its tier (read from
the agent file's `model:` line) and how long it ran. The gateway log tells
you which real model served it. Never blocks.
"""
import json
import os
import re
import sys
import time

from _common import project_root, read_input, state_dir


def tier_of(root, agent):
    path = os.path.join(root, ".claude", "agents", "%s.md" % agent)
    try:
        with open(path) as handle:
            match = re.search(r"^model:\s*(\S+)", handle.read(), re.M)
            return match.group(1) if match else "inherit"
    except OSError:
        return "unknown"


def main():
    data = read_input()
    root = project_root(data)
    agent_id = data.get("agent_id") or "unknown"
    agent = data.get("agent_type") or "unknown"
    marker = os.path.join(state_dir(root), "agent-%s.start" % re.sub(r"[^\w.-]", "_", agent_id))

    if data.get("hook_event_name") == "SubagentStart":
        with open(marker, "w") as handle:
            handle.write(str(time.time()))
        return

    started = None
    try:
        with open(marker) as handle:
            started = float(handle.read())
        os.remove(marker)
    except (OSError, ValueError):
        pass
    entry = {
        "ts": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "agent": agent,
        "tier": tier_of(root, agent),
        "seconds": round(time.time() - started, 1) if started else None,
        "session": data.get("session_id"),
    }
    with open(os.path.join(state_dir(root), "agents.jsonl"), "a") as handle:
        handle.write(json.dumps(entry) + "\n")


if __name__ == "__main__":
    try:
        main()
    except Exception:
        pass
    sys.exit(0)
