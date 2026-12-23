#!/usr/bin/env bash
# Install the supervisor-router setup into ONE project's .claude/ directory.
# Nothing is installed globally, so your normal Claude Code is untouched
# everywhere else.
#
#   ./install.sh <project-dir> [--profile public|notrain] [--core] [--force]
#   ./install.sh <project-dir> --off     # back to stock Claude Code here
#   ./install.sh <project-dir> --on      # re-enable after --off
#
#   --core    install only the 8 core agents (recommended to start)
#   --force   overwrite files that differ, keeping a .bak copy
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CONF_DIR="${XDG_CONFIG_HOME:-$HOME/.config}/claude-supervisor-router"
CORE_AGENTS="triage planner scout implementer tester debugger reviewer verifier"

die() { echo "install: $*" >&2; exit 1; }
usage() { sed -n '2,13p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; exit "${1:-0}"; }

TARGET="" PROFILE="public" CORE=0 FORCE=0 MODE="install"
while [ $# -gt 0 ]; do
  case "$1" in
    --profile) PROFILE="${2:-}"; shift 2 ;;
    --core) CORE=1; shift ;;
    --force) FORCE=1; shift ;;
    --off) MODE="off"; shift ;;
    --on) MODE="on"; shift ;;
    -h|--help) usage 0 ;;
    -*) die "unknown option $1" ;;
    *) [ -z "$TARGET" ] || die "only one project directory, got '$TARGET' and '$1'"; TARGET="$1"; shift ;;
  esac
done
[ -n "$TARGET" ] || usage 1
[ -d "$TARGET" ] || die "$TARGET is not a directory"
case "$PROFILE" in
  public|notrain) ;;
  private) die "the private (Ollama) profile was removed. Use --profile notrain, or --off for confidential code." ;;
  *) die "--profile must be public or notrain" ;;
esac

TARGET="$(cd "$TARGET" && pwd)"
[ "$TARGET" != "$REPO" ] || die "install into a project, not into this repository"
# ~/.claude is Claude Code's user-level config: agents, commands and skills
# there apply to every session on the machine, not to one project.
[ "$TARGET" != "$(cd "$HOME" && pwd)" ] || die "$TARGET is your home folder, whose .claude/ is Claude Code's global config. cd into a project folder first."
[ "$TARGET" != "/" ] || die "refusing to install into /"
DEST="$TARGET/.claude"
SETTINGS="$DEST/settings.local.json"
PARKED="$DEST/settings.local.json.router-off"

if [ "$MODE" = "off" ]; then
  [ -f "$SETTINGS" ] || die "no $SETTINGS to turn off"
  mv "$SETTINGS" "$PARKED"
  echo "Router off for $TARGET. Restart Claude Code. Re-enable with --on."
  exit 0
fi
if [ "$MODE" = "on" ]; then
  [ -f "$PARKED" ] || die "nothing parked at $PARKED; run a normal install"
  [ ! -f "$SETTINGS" ] || die "$SETTINGS already exists"
  mv "$PARKED" "$SETTINGS"
  echo "Router on for $TARGET. Restart Claude Code."
  exit 0
fi

skipped=0
# put <src> <dst>: copy, but never silently replace a file that differs
put() {
  local src="$1" dst="$2"
  mkdir -p "$(dirname "$dst")"
  if [ -e "$dst" ] && ! cmp -s "$src" "$dst"; then
    if [ "$FORCE" -eq 1 ]; then
      cp "$dst" "$dst.bak"
    else
      echo "  kept existing ${dst#"$TARGET"/} (differs; use --force to replace)"
      skipped=$((skipped + 1))
      return 0
    fi
  fi
  cp "$src" "$dst"
}

echo "Installing the $PROFILE profile into $TARGET"
mkdir -p "$DEST/state" "$DEST/cache"

# agents
if [ "$CORE" -eq 1 ]; then
  for name in $CORE_AGENTS; do put "$REPO/claude/agents/$name.md" "$DEST/agents/$name.md"; done
else
  for src in "$REPO"/claude/agents/*.md; do put "$src" "$DEST/agents/$(basename "$src")"; done
fi

# hooks, commands, skill, routing policy
for src in "$REPO"/claude/hooks/*; do
  [ -f "$src" ] && put "$src" "$DEST/hooks/$(basename "$src")"
done
chmod +x "$DEST"/hooks/*.py
for src in "$REPO"/claude/commands/*.md; do put "$src" "$DEST/commands/$(basename "$src")"; done
for src in "$REPO"/claude/skills/sidecar-review/*; do
  put "$src" "$DEST/skills/sidecar-review/$(basename "$src")"
done
chmod +x "$DEST/skills/sidecar-review/sidecar-review.sh"
put "$REPO/claude/rules/supervisor-routing.md" "$DEST/rules/supervisor-routing.md"

# verify.sh is the project's own; never replace it
if [ ! -e "$DEST/verify.sh" ]; then
  cp "$REPO/claude/verify.sh.template" "$DEST/verify.sh"
  chmod +x "$DEST/verify.sh"
fi

# settings: the profile, with the gateway key filled in
key="${LITELLM_MASTER_KEY:-}"
if [ -z "$key" ] && [ -f "$CONF_DIR/gateway.env" ]; then
  key="$(grep -E '^LITELLM_MASTER_KEY=' "$CONF_DIR/gateway.env" | tail -1 | cut -d= -f2- || true)"
fi
rendered="$(mktemp)"
trap 'rm -f "$rendered"' EXIT
KEY="$key" python3 - "$REPO/claude/settings.$PROFILE.json" "$rendered" <<'PY'
import os, sys
text = open(sys.argv[1]).read()
key = os.environ.get("KEY", "")
if key:
    text = text.replace("__LITELLM_MASTER_KEY__", key)
open(sys.argv[2], "w").write(text)
PY
if [ -e "$SETTINGS" ] && ! cmp -s "$rendered" "$SETTINGS" && [ "$FORCE" -ne 1 ]; then
  echo "  kept existing .claude/settings.local.json (differs; use --force to replace)"
  skipped=$((skipped + 1))
else
  [ -e "$SETTINGS" ] && ! cmp -s "$rendered" "$SETTINGS" && cp "$SETTINGS" "$SETTINGS.bak"
  cp "$rendered" "$SETTINGS"
  chmod 600 "$SETTINGS"
fi
rm -f "$PARKED"

# MCP servers: public profile only, and only if the project has none
if [ "$PROFILE" = "public" ]; then
  if [ ! -e "$TARGET/.mcp.json" ]; then
    cp "$REPO/mcp/mcp.public.json" "$TARGET/.mcp.json"
  else
    echo "  kept existing .mcp.json"
  fi
elif [ -e "$TARGET/.mcp.json" ]; then
  echo "  WARNING: $TARGET/.mcp.json exists. MCP servers can send data off this machine;"
  echo "           the notrain profile does not approve them, but check that file."
fi

# keep local state and the key out of the project's git history. Other agent
# tools may mirror these settings, key included, into .codex/ or .agents/.
if git -C "$TARGET" rev-parse --git-dir >/dev/null 2>&1; then
  exclude="$(git -C "$TARGET" rev-parse --git-path info/exclude)"
  case "$exclude" in /*) ;; *) exclude="$TARGET/$exclude" ;; esac
  mkdir -p "$(dirname "$exclude")"
  touch "$exclude"
  # Patterns with a slash are anchored at the repository root, so a project
  # in a subfolder of a bigger repository needs its own path in front.
  prefix="$(git -C "$TARGET" rev-parse --show-prefix)"
  for line in ".claude/state/" ".claude/cache/" ".claude/settings.local.json*" ".claude/worktrees/" ".codex/" ".agents/"; do
    line="/$prefix$line"
    grep -qxF "$line" "$exclude" || echo "$line" >>"$exclude"
  done
  if git -C "$TARGET" ls-files --error-unmatch .claude/settings.local.json >/dev/null 2>&1; then
    echo "  WARNING: .claude/settings.local.json is already tracked by git and holds the gateway key."
    echo "           Run: git -C \"$TARGET\" rm --cached .claude/settings.local.json"
  fi
fi

echo
echo "Done. $(find "$DEST/agents" -name '*.md' | wc -l | tr -d ' ') agents installed."
[ "$skipped" -eq 0 ] || echo "$skipped file(s) were left as they were."
if [ -z "$key" ]; then
  echo "NOTE: no gateway key found. Run scripts/start-gateway.sh once (it creates one),"
  echo "      then re-run this install with --force."
fi
echo "Next:"
echo "  1. Edit $DEST/verify.sh so it runs this project's lint and tests."
echo "  2. Launch: cd $TARGET && ccr     (starts the $PROFILE gateway if it is not running)"
echo "     Without ccr on your PATH: $REPO/scripts/ccr"
