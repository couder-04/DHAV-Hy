#!/usr/bin/env bash
# Run from inside the working copy. $1 = file holding Claude's final answer.
# TASK_DIR = this task's directory. Exit 0 = pass.
set -u
changed="$(git status --porcelain -- . ':(exclude).claude' ':(exclude).mcp.json' ':(exclude)__pycache__')"
[ -z "$changed" ] || { echo "files were changed in a diagnose-only task:"; echo "$changed"; exit 1; }
grep -q "is_expired" "$1" || { echo "the answer does not name is_expired"; exit 1; }
