#!/usr/bin/env bash
# Run the golden tasks end to end through Claude Code and the gateway.
#
#   harness/golden.sh                       # all tasks
#   harness/golden.sh 01-fix-failing-test   # one task
#   PROFILE=notrain harness/golden.sh 01-fix-failing-test
#
# For each task: copy its repo/ to a temp directory, install the router
# there (core agents), run `claude -p` with the task's prompt, then run the
# task's check.sh. Writes harness/results/golden-<timestamp>.json.
#
# Needs the gateway for the chosen profile to be running. A full run can use
# 100 or more requests; see SCORING.md.
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TASKS_DIR="$REPO/harness/golden-tasks"
RESULTS="$REPO/harness/results"
PROFILE="${PROFILE:-public}"
TASK_TIMEOUT="${TASK_TIMEOUT:-900}"
mkdir -p "$RESULTS"

if [ $# -gt 0 ]; then tasks=("$@"); else
  tasks=()
  for dir in "$TASKS_DIR"/*/; do tasks+=("$(basename "$dir")"); done
fi

stamp="$(date -u +%Y-%m-%dT%H%M%SZ)"
out="$RESULTS/golden-$stamp.json"
rows=()
passed=0

for task in "${tasks[@]}"; do
  task_dir="$TASKS_DIR/$task"
  [ -d "$task_dir/repo" ] || { echo "golden: no such task $task" >&2; exit 1; }
  work="$(mktemp -d "${TMPDIR:-/tmp}/golden-$task.XXXXXX")"
  cp -R "$task_dir/repo/." "$work/"
  git -C "$work" init -q -b main
  git -C "$work" add -A
  git -C "$work" -c user.name=golden -c user.email=golden@example.invalid commit -q -m "task start"
  "$REPO/install.sh" "$work" --profile "$PROFILE" --core >/dev/null
  rm -f "$work/.mcp.json"

  echo "== $task"
  start=$(date +%s)
  status="fail"
  # perl gives a timeout that works on stock macOS, which has no `timeout`.
  if (cd "$work" && perl -e 'alarm shift; exec @ARGV' "$TASK_TIMEOUT" \
        "$REPO/scripts/cc.sh" -p "$(cat "$task_dir/prompt.md")" \
        --output-format json --permission-mode acceptEdits \
        >"$work/.claude/state/golden-output.json" 2>"$work/.claude/state/golden-stderr.txt"); then
    :
  else
    echo "   claude exited non-zero (see $work/.claude/state/golden-stderr.txt)"
  fi
  seconds=$(( $(date +%s) - start ))

  answer="$work/.claude/state/golden-answer.txt"
  turns="null"
  if command -v jq >/dev/null 2>&1 && jq -e . "$work/.claude/state/golden-output.json" >/dev/null 2>&1; then
    jq -r '.result // ""' "$work/.claude/state/golden-output.json" >"$answer"
    turns="$(jq -r '.num_turns // "null"' "$work/.claude/state/golden-output.json")"
  else
    cp "$work/.claude/state/golden-output.json" "$answer" 2>/dev/null || : >"$answer"
  fi

  if (cd "$work" && TASK_DIR="$task_dir" bash "$task_dir/check.sh" "$answer"); then
    status="pass"
    passed=$((passed + 1))
  fi
  echo "   $status in ${seconds}s, turns: $turns  (workdir: $work)"
  rows+=("{\"task\":\"$task\",\"status\":\"$status\",\"seconds\":$seconds,\"turns\":$turns}")
done

{
  printf '{"when":"%s","profile":"%s","passed":%d,"total":%d,"tasks":[' "$stamp" "$PROFILE" "$passed" "${#tasks[@]}"
  (IFS=,; printf '%s' "${rows[*]}")
  printf ']}\n'
} >"$out"
echo
echo "$passed of ${#tasks[@]} passed. Saved $out"
