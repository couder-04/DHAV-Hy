#!/usr/bin/env bash
# Check that the notrain profile can only reach no-train provider pools.
#
#   scripts/verify-profile.sh [project-dir]
#
# Static checks (always): every model in litellm/config.notrain.yaml belongs
# to a pool marked no_train in litellm/pools.json; the notrain gateway is
# handed only those pools' keys; the notrain settings point at its port, deny
# the web tools and approve no MCP servers.
# With a project directory: also checks that project's installed settings.
# Runtime check (if the notrain gateway is running): it was started from the
# notrain config and holds no other provider's key.
#
# What this does NOT prove: that a provider keeps its no-training promise.
# That rests on their published terms. See docs/SECURITY.md.
# Exit code 0 = every check passed.
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PROJECT="${1:-}"

python3 - "$REPO" "$PROJECT" <<'PY'
import json, os, re, sys

repo, project = sys.argv[1], sys.argv[2]
sys.path.insert(0, os.path.join(repo, "scripts"))
import pools as pools_tool

failures = []

def check(ok, message):
    print(("  ok    " if ok else "  FAIL  ") + message)
    if not ok:
        failures.append(message)

LOOPBACK = re.compile(r"^https?://(127\.0\.0\.1|localhost|\[::1\])(:\d+)?(/|$)")
pools = pools_tool.load_pools()
no_train = {name for name, spec in pools.items() if spec.get("no_train") is True}

print("litellm/config.notrain.yaml")
rows = pools_tool.deployments("notrain")
check(bool(rows), "defines at least one model")
bad = sorted({"%s (%s)" % (model, pool) for _, model, pool, _ in rows if pool not in no_train})
check(not bad, "every model belongs to a no-train pool %s" % (bad or sorted({r[2] for r in rows})))
text = open(os.path.join(repo, "litellm/config.notrain.yaml")).read()
body = "\n".join(l for l in text.splitlines() if not l.lstrip().startswith("#"))
check("api_base" not in body, "no custom endpoints (api_base)")
check("fallbacks: []" in body, "no cross-tier fallbacks")

allowed = set()
for name in no_train:
    spec = pools[name]
    allowed.update(([spec["key"]] if spec.get("key") else []) + spec.get("also", []))
names = set(pools_tool.key_names("notrain", pools))
check(names <= allowed, "the gateway is given only no-train keys: %s" % sorted(names))

def check_settings(path, label):
    print(label)
    data = json.load(open(path))
    env = data.get("env", {})
    deny = data.get("permissions", {}).get("deny", [])
    check(env.get("ROUTER_PROFILE") == "notrain", "ROUTER_PROFILE is notrain")
    check(bool(LOOPBACK.match(env.get("ANTHROPIC_BASE_URL", ""))), "ANTHROPIC_BASE_URL is loopback")
    check(":4001" in env.get("ANTHROPIC_BASE_URL", ""), "points at the notrain gateway port (4001)")
    check("WebFetch" in deny and "WebSearch" in deny, "WebFetch and WebSearch are denied")
    check(not data.get("enableAllProjectMcpServers") and not data.get("enabledMcpjsonServers"),
          "no project MCP servers are approved")
    check(bool(env.get("CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC")), "nonessential traffic is disabled")

check_settings(os.path.join(repo, "claude/settings.notrain.json"), "claude/settings.notrain.json")
if project:
    installed = os.path.join(project, ".claude", "settings.local.json")
    if os.path.exists(installed):
        check_settings(installed, installed)
        check(not os.path.exists(os.path.join(project, ".mcp.json")), "project has no .mcp.json")
    else:
        check(False, "%s not found" % installed)

sys.exit(1 if failures else 0)
PY

# --- runtime: what is the notrain gateway actually running with? ---
if ! command -v lsof >/dev/null 2>&1; then
  echo "runtime: lsof is not installed, so the live check was NOT run."
  echo "         Install it (Debian/Ubuntu: sudo apt install lsof) and run this again."
  exit 1
fi
pid="$(lsof -nP -iTCP:4001 -sTCP:LISTEN -t 2>/dev/null | head -1 || true)"
if [ -z "$pid" ]; then
  echo "runtime: notrain gateway is not running on :4001, skipped."
  exit 0
fi
echo "runtime: the notrain gateway (pid $pid)"
command_line="$(ps -o command= -p "$pid" 2>/dev/null || true)"
case "$command_line" in
  *config.notrain.yaml*) echo "  ok    started from config.notrain.yaml" ;;
  *) echo "  FAIL  not started from config.notrain.yaml: $command_line"; exit 1 ;;
esac
if [ -r "/proc/$pid/environ" ]; then
  environment="$(tr '\0' '\n' <"/proc/$pid/environ")"
else
  environment="$(ps eww -o command= -p "$pid" 2>/dev/null | tr ' ' '\n' || true)"
fi
allowed=" $(python3 "$REPO/scripts/pools.py" --key-names notrain) "
leaked=""
for name in $(python3 "$REPO/scripts/pools.py" --key-names public); do
  case "$allowed" in *" $name "*) continue ;; esac
  if printf '%s\n' "$environment" | grep -q "^${name}="; then leaked="$leaked $name"; fi
done
if [ -n "$leaked" ]; then
  echo "  FAIL  holds keys of pools that are not no-train:$leaked"
  exit 1
fi
echo "  ok    holds no key of a pool outside the no-train set"
