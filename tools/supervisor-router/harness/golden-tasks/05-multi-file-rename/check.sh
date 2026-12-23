#!/usr/bin/env bash
# Run from inside the working copy. $1 = file holding Claude's final answer.
# TASK_DIR = this task's directory. Exit 0 = pass.
set -u
left="$(grep -rn "calc_total" --include='*.py' . | grep -v '^./.claude/' || true)"
[ -z "$left" ] || { echo "the old name is still used:"; echo "$left"; exit 1; }
python3 -c "from shop.pricing import compute_total" || { echo "compute_total does not exist"; exit 1; }
python3 -m unittest -q test_shop
