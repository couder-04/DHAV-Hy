#!/usr/bin/env bash
# Send a git diff to an external review CLI on stdin and print its answer.
#
#   SIDECAR_REVIEW_CMD   the command to run; it must read the prompt on stdin
#   SIDECAR_MAX_BYTES    refuse diffs larger than this (default 200000)
#
# The diff is sent to whatever service that CLI talks to. This script
# refuses to run in the notrain profile.
set -euo pipefail

if [ "${ROUTER_PROFILE:-}" = "notrain" ] || [ "${ROUTER_PROFILE:-}" = "private" ]; then
  echo "sidecar-review: refused. This project uses the notrain profile; its code may only go to the no-train pools." >&2
  exit 3
fi
if [ -z "${SIDECAR_REVIEW_CMD:-}" ]; then
  echo "sidecar-review: SIDECAR_REVIEW_CMD is not set. Set it to a command that reads a prompt on stdin." >&2
  exit 2
fi
if ! git rev-parse --is-inside-work-tree >/dev/null 2>&1; then
  echo "sidecar-review: not inside a git repository." >&2
  exit 2
fi

max_bytes="${SIDECAR_MAX_BYTES:-200000}"
work="$(mktemp -d "${TMPDIR:-/tmp}/sidecar-review.XXXXXX")"
trap 'rm -rf "$work"' EXIT

git diff --no-color "$@" >"$work/diff.patch"
size=$(wc -c <"$work/diff.patch" | tr -d ' ')
if [ "$size" -eq 0 ]; then
  echo "sidecar-review: the diff is empty." >&2
  exit 1
fi
if [ "$size" -gt "$max_bytes" ]; then
  echo "sidecar-review: the diff is $size bytes, over the $max_bytes limit. Review a narrower range." >&2
  exit 1
fi

{
  cat <<'PROMPT'
Review the following diff for correctness bugs and regressions.
For each problem give: file and line, what is wrong, and a concrete input or
sequence that fails. List at most five style notes separately. If you cannot
confirm something from the diff alone, say so. Do not rewrite the code.

--- DIFF START ---
PROMPT
  cat "$work/diff.patch"
  echo "--- DIFF END ---"
} >"$work/prompt.txt"

# Word splitting of the command is intended: it is the user's own setting.
# shellcheck disable=SC2086
$SIDECAR_REVIEW_CMD <"$work/prompt.txt"
