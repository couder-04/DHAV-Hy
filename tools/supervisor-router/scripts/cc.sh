#!/usr/bin/env bash
# Launch Claude Code for a project that has the router installed.
#
#   cd <project> && /path/to/scripts/cc.sh [claude arguments]
#
# Does two things a plain `claude` would not:
#   - removes provider keys from Claude Code's environment, so no Bash call,
#     hook or sidecar started from the session can read them
#   - sets the auto-compact percentage in the launching shell
#
# For stock Claude Code in the same project: install.sh <project> --off
set -euo pipefail

if [ ! -f .claude/settings.local.json ]; then
  echo "cc: no .claude/settings.local.json here. Run install.sh for this project first." >&2
  exit 1
fi
if grep -q '__LITELLM_MASTER_KEY__' .claude/settings.local.json; then
  echo "cc: the gateway key is still a placeholder. Run scripts/start-gateway.sh once," >&2
  echo "    then install.sh <project> --force." >&2
  exit 1
fi

# Every provider key name from litellm/pools.json, plus a few common ones.
REPO="$(cd "$(dirname "$(readlink "${BASH_SOURCE[0]}" 2>/dev/null || echo "${BASH_SOURCE[0]}")")/.." && pwd)"
unset_args=()
for name in $(python3 "$REPO/scripts/pools.py" --key-names public) GROQ_API_KEY OPENAI_API_KEY LITELLM_MASTER_KEY DATABASE_URL; do
  unset_args+=(-u "$name")
done

exec env "${unset_args[@]}" \
  CLAUDE_AUTOCOMPACT_PCT_OVERRIDE="${CLAUDE_AUTOCOMPACT_PCT_OVERRIDE:-70}" \
  claude "$@"
