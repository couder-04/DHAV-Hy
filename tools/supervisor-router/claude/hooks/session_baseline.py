#!/usr/bin/env python3
"""SessionStart hook: remember what the working tree looked like at the start.

require_verify.py compares against this, so a session that changes nothing
(a question, a read-only task) is never asked to verify anything.
SessionStart also fires on resume and after compaction; the first baseline
for a session is kept.
"""
import sys

from _common import fingerprint, head, load_state, project_root, read_input, save_state


def main():
    data = read_input()
    root = project_root(data)
    session = data.get("session_id")
    if load_state(root, session) is not None:
        return
    mark = fingerprint(root)
    if mark is None:
        return
    save_state(root, session, {"baseline": mark, "verified": None, "blocks": 0, "head": head(root), "trees": {}})


if __name__ == "__main__":
    try:
        main()
    except Exception:
        pass
    sys.exit(0)
