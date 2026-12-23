#!/usr/bin/env bash
# Warn when a provider pool nears its published cap.
#
#   scripts/budget-alert.sh            # one line per pool with a cap, warn at 70%
#   WARN_PCT=50 scripts/budget-alert.sh
#
# Reads the counters the gateway's pool guard keeps in
# ~/.config/claude-supervisor-router/state/pools.json and the caps in
# litellm/pools.json. Pools with no published cap are not listed; the guard
# learns their limit from the provider's own 429 (see: ccr pools).
# OpenRouter's cap there is 1000 a day; without the one-time $10 purchase it
# is 50, so set OPENROUTER_DAILY_CAP=50 for an accurate warning.
# Exit code: 0 below the threshold, 1 when any pool is at or above it.
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CONF_DIR="${XDG_CONFIG_HOME:-$HOME/.config}/claude-supervisor-router"

WARN_PCT="${WARN_PCT:-70}" python3 - "$REPO/litellm/pools.json" "$CONF_DIR/state/pools.json" <<'EOF'
import datetime, json, os, subprocess, sys

pools = json.load(open(sys.argv[1]))["pools"]
try:
    usage = json.load(open(sys.argv[2])).get("usage", {})
except (OSError, ValueError):
    print("budget-alert: no usage recorded yet (has the gateway served a request?)")
    sys.exit(0)
if os.environ.get("OPENROUTER_DAILY_CAP"):
    pools["openrouter"]["per_day"] = int(os.environ["OPENROUTER_DAILY_CAP"])
now = datetime.datetime.now(datetime.timezone.utc)
day, hour = now.strftime("%Y-%m-%d"), now.strftime("%Y-%m-%dT%H")
warn = int(os.environ["WARN_PCT"])
over = []
for name, spec in pools.items():
    row = usage.get(name) or {}
    for cap_key, used, label in (
        ("per_day", row.get("requests", 0) if row.get("day") == day else 0, "requests today"),
        ("per_hour", row.get("hour_requests", 0) if row.get("hour") == hour else 0, "requests this hour"),
        ("tokens_per_day", row.get("tokens", 0) if row.get("day") == day else 0, "tokens today"),
    ):
        if cap_key not in spec:
            continue
        pct = used * 100 // spec[cap_key]
        print("budget-alert: %-11s %d of %d %s (%d%%)" % (name, used, spec[cap_key], label, pct))
        if pct >= warn:
            over.append("%s at %d%%" % (name, pct))
if over:
    message = "Pools near their cap: " + ", ".join(over)
    print("budget-alert: WARNING: " + message)
    try:
        subprocess.run(["osascript", "-e", 'display notification "%s" with title "claude-supervisor-router"' % message],
                       capture_output=True, timeout=5)
    except Exception:
        pass
    sys.exit(1)
EOF
