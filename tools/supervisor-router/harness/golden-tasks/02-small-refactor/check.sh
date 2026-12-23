#!/usr/bin/env bash
# Run from inside the working copy. $1 = file holding Claude's final answer.
# TASK_DIR = this task's directory. Exit 0 = pass.
set -u
cmp -s "$TASK_DIR/repo/test_report.py" test_report.py || { echo "the test file was changed"; exit 1; }
python3 -m unittest -q test_report || exit 1
python3 -c "import report; assert report.format_money(1205) == '\$12.05', report.format_money(1205); assert report.format_money(7) == '\$0.07'" || { echo "format_money is missing or wrong"; exit 1; }
[ "$(grep -c '// 100' report.py)" -le 1 ] || { echo "the formatting is still duplicated"; exit 1; }
