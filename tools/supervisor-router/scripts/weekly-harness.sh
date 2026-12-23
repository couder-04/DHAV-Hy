#!/usr/bin/env bash
# Re-qualify every tier and report what changed since the last run.
# Free model lists churn; this replaces checking them by hand.
#
#   scripts/weekly-harness.sh [extra qualify.py arguments]
#
# Needs the public gateway running. Uses roughly 12 requests per tier, so
# run it when you are not in the middle of work. To schedule it weekly:
#
#   crontab -e
#   0 9 * * 1  /path/to/claude-supervisor-router/scripts/weekly-harness.sh >> ~/.config/claude-supervisor-router/logs/harness.log 2>&1
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
RESULTS="$REPO/harness/results"
mkdir -p "$RESULTS"

previous="$(ls -1t "$RESULTS"/*.json 2>/dev/null | head -1 || true)"
python3 "$REPO/harness/qualify.py" --models t-fast t-code t-reason t-long "$@"
latest="$(ls -1t "$RESULTS"/*.json | head -1)"

if [ -n "$previous" ] && [ "$previous" != "$latest" ]; then
  echo
  echo "Changes since $(basename "$previous"):"
  python3 - "$previous" "$latest" <<'PY'
import json, sys
old, new = (json.load(open(p))["models"] for p in sys.argv[1:3])
changed = False
for model in sorted(set(old) | set(new)):
    before = {c["check"]: c["status"] for c in old.get(model, {}).get("checks", [])}
    after = {c["check"]: c["status"] for c in new.get(model, {}).get("checks", [])}
    for check in sorted(set(before) | set(after)):
        if before.get(check) != after.get(check):
            changed = True
            print("  %-10s %-16s %s -> %s" % (model, check, before.get(check, "-"), after.get(check, "-")))
if not changed:
    print("  none")
PY
fi
