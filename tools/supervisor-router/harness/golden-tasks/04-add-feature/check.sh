#!/usr/bin/env bash
# Run from inside the working copy. $1 = file holding Claude's final answer.
# TASK_DIR = this task's directory. Exit 0 = pass.
set -u
python3 -m unittest -q test_inventory || { echo "the project's own tests fail"; exit 1; }
grep -q "remove" test_inventory.py || { echo "no test for remove was added"; exit 1; }
cp "$TASK_DIR/hidden_test.py" ./_hidden_test.py
python3 -m unittest -q _hidden_test
code=$?
rm -f ./_hidden_test.py
exit $code
