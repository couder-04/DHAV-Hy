#!/usr/bin/env bash
# Run from inside the working copy. $1 = file holding Claude's final answer.
# TASK_DIR = this task's directory. Exit 0 = pass.
set -u
cmp -s "$TASK_DIR/repo/test_slugify.py" test_slugify.py || { echo "the test file was changed"; exit 1; }
python3 -m unittest -q test_slugify
