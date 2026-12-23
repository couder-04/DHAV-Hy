#!/usr/bin/env python3
"""Stop hook: do not let the session end on unverified changes.

If the working tree differs from both the session baseline and the last
state that passed verification, this hook runs .claude/verify.sh itself.
A model saying "tests pass" is not evidence; the script's exit code is.

Worktrees under .claude/worktrees/ are checked too: work done there is
invisible to the main tree's fingerprint, so each worktree that holds work
is verified on its own, with VERIFY_ROOT pointing at it.

  exit 0  -> stopping is allowed
  exit 2  -> stopping is blocked; stderr tells Claude what failed

After MAX_BLOCKS failed attempts in a row it lets the session stop and
tells the user the work is unverified, so a broken check cannot loop
forever.
"""
import json
import os
import subprocess
import sys

from _common import fingerprint, head, load_state, pristine, project_root, read_input, save_state, worktrees

MAX_BLOCKS = 3
TAIL_LINES = 40


def allow(message=None):
    if message:
        print(json.dumps({"systemMessage": "require-verify: " + message}))
    sys.exit(0)


def run_verify(root, tree, timeout):
    """Run the project's verify.sh against `tree`. Returns (exit code, output)."""
    script = os.path.join(root, ".claude", "verify.sh")
    env = dict(os.environ)
    if tree != root:
        # A project in a subfolder of a bigger repository: its worktrees check
        # out the whole repository, so verify the same subfolder inside them.
        proc = subprocess.run(["git", "-C", root, "rev-parse", "--show-prefix"],
                              capture_output=True, text=True, timeout=60)
        prefix = proc.stdout.strip() if proc.returncode == 0 else ""
        if prefix and os.path.isdir(os.path.join(tree, prefix)):
            tree = os.path.join(tree, prefix).rstrip(os.sep)
        with open(script) as handle:
            supports_root = "VERIFY_ROOT" in handle.read()
        if supports_root:
            env["VERIFY_ROOT"] = tree
        else:
            # Older verify.sh always cds to its own project; use the
            # worktree's checked-out copy, which cds to the worktree.
            script = os.path.join(tree, ".claude", "verify.sh")
            if not os.path.isfile(script):
                return 1, ("cannot verify worktree %s: .claude/verify.sh does not honour "
                           "VERIFY_ROOT. Re-run install.sh --force, or add VERIFY_ROOT to it." % tree)
    try:
        proc = subprocess.run(
            ["bash", script], cwd=tree, env=env, capture_output=True, text=True, timeout=timeout
        )
        return proc.returncode, (proc.stdout or "") + (proc.stderr or "")
    except subprocess.TimeoutExpired:
        return 124, "verify.sh did not finish within %d seconds." % timeout


def main():
    data = read_input()
    root = project_root(data)
    session = data.get("session_id")

    current = fingerprint(root)
    if current is None:
        allow()

    state = load_state(root, session)
    if state is None:  # hook installed mid-session: start counting from here
        save_state(root, session, {"baseline": current, "verified": None, "blocks": 0,
                                   "head": head(root), "trees": {}})
        allow()

    if not data.get("stop_hook_active"):
        state["blocks"] = 0
    trees = state.setdefault("trees", {})
    start_head = state.get("head") or head(root)

    # (tree, fingerprint) pairs that hold unverified work
    pending = []
    if current not in (state.get("baseline"), state.get("verified")):
        pending.append((root, current))
    for tree in worktrees(root):
        if pristine(tree, start_head):
            continue
        mark = fingerprint(tree)
        if mark is not None and trees.get(tree) != mark:
            pending.append((tree, mark))

    if not pending:
        state["blocks"] = 0
        save_state(root, session, state)
        allow()

    if not os.path.isfile(os.path.join(root, ".claude", "verify.sh")):
        save_state(root, session, state)
        allow("files changed but there is no .claude/verify.sh, so nothing was verified.")

    timeout = int(os.environ.get("VERIFY_TIMEOUT", "540"))
    failures = []
    for tree, _ in pending:
        code, output = run_verify(root, tree, timeout)
        if code == 0:
            if tree == root:
                state["verified"] = fingerprint(root)
            else:
                trees[tree] = fingerprint(tree)
        else:
            failures.append((tree, code, output))

    if not failures:
        state["blocks"] = 0
        save_state(root, session, state)
        allow()

    state["blocks"] = int(state.get("blocks", 0)) + 1
    save_state(root, session, state)
    where = ", ".join(tree for tree, _, _ in failures)
    if state["blocks"] > MAX_BLOCKS:
        allow(
            "verify.sh still fails after %d attempts in %s. Stopping with UNVERIFIED changes."
            % (MAX_BLOCKS, where)
        )

    report = []
    for tree, code, output in failures:
        tail = "\n".join(output.strip().splitlines()[-TAIL_LINES:])
        report.append("== %s (exit %d)\n%s" % (tree, code, tail))
    print(
        "require-verify: .claude/verify.sh failed (attempt %d of %d).\n"
        "Fix the failures below. If a failure existed before your change, say so "
        "plainly instead of working around it. Do not edit verify.sh.\n\n%s"
        % (state["blocks"], MAX_BLOCKS, "\n\n".join(report)),
        file=sys.stderr,
    )
    sys.exit(2)


if __name__ == "__main__":
    try:
        main()
    except SystemExit:
        raise
    except Exception as exc:  # a broken hook must not trap the session
        print(json.dumps({"systemMessage": "require-verify: hook error (%s), nothing verified." % exc}))
        sys.exit(0)
