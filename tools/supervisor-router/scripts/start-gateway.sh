#!/usr/bin/env bash
# Start the LiteLLM gateway for one profile, in the foreground.
#
#   scripts/start-gateway.sh [public|notrain]
#   scripts/start-gateway.sh init       # only create the key file, then exit
#
# public  -> 127.0.0.1:4000, litellm/config.public.yaml, every free pool
# notrain -> 127.0.0.1:4001, litellm/config.notrain.yaml, only pools that
#            state they do not train on prompts
#
# The gateway gets a clean environment holding only the keys its profile
# may use, read from ~/.config/claude-supervisor-router/gateway.env. Which
# keys those are comes from litellm/pools.json. A pool whose key is missing
# is simply not used; two pools (Kilo, OVHcloud) need no key at all, so the
# public gateway starts with an empty key file.
set -euo pipefail

PROFILE="${1:-public}"
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CONF_DIR="${XDG_CONFIG_HOME:-$HOME/.config}/claude-supervisor-router"
ENV_FILE="$CONF_DIR/gateway.env"
LOG_DIR="$CONF_DIR/logs"
# Pinned on purpose. Before raising it, read the release notes and prefer a
# version that has been out for a couple of weeks.
LITELLM_VERSION="${LITELLM_VERSION:-1.106.4}"

case "$PROFILE" in
  init)    PORT=0 ;;
  public)  PORT=4000 ;;
  notrain) PORT=4001 ;;
  private) echo "start-gateway: the private (Ollama) profile was removed. Use notrain, or stock Claude Code for confidential code." >&2; exit 1 ;;
  *) echo "usage: $0 [public|notrain]" >&2; exit 1 ;;
esac
[ "$PROFILE" = "init" ] || command -v uvx >/dev/null 2>&1 || { echo "start-gateway: uvx not found. Install uv first." >&2; exit 1; }
# Key names this profile may see: every pool for public, no_train pools only for notrain.
KEEP="LITELLM_MASTER_KEY $(python3 "$REPO/scripts/pools.py" --key-names "$([ "$PROFILE" = init ] && echo public || echo "$PROFILE")")"

mkdir -p "$LOG_DIR"
chmod 700 "$CONF_DIR"
if [ ! -f "$ENV_FILE" ]; then
  umask 077
  {
    echo "# Keys for the gateway process only. Mode 600. Never commit this file."
    echo "LITELLM_MASTER_KEY=sk-router-$(openssl rand -hex 24)"
    echo "# Add a line per provider you have a key for. See: ccr pools"
    python3 "$REPO/scripts/pools.py" --key-names public | tr ' ' '\n' | sed 's/^/# /; s/$/=/'
  } >"$ENV_FILE"
  echo "Created $ENV_FILE with a new gateway key."
fi
chmod 600 "$ENV_FILE"
[ "$PROFILE" = "init" ] && exit 0

# Build the child environment: only what this profile is allowed to see.
child_env=("PATH=$PATH" "HOME=$HOME" "LANG=${LANG:-en_US.UTF-8}" "TMPDIR=${TMPDIR:-/tmp}")
# The guard and the route log write under the same config folder as this script.
[ -n "${XDG_CONFIG_HOME:-}" ] && child_env+=("XDG_CONFIG_HOME=$XDG_CONFIG_HOME")
[ -n "${UV_CACHE_DIR:-}" ] && child_env+=("UV_CACHE_DIR=$UV_CACHE_DIR")
for name in $KEEP; do
  value="$(grep -E "^${name}=" "$ENV_FILE" | tail -1 | cut -d= -f2- || true)"
  if [ -z "$value" ] && [ -n "${!name:-}" ]; then
    value="${!name}"
    echo "Note: using $name from this shell. Move it into $ENV_FILE and stop exporting it."
  fi
  [ -n "$value" ] && child_env+=("$name=$value")
done

have_key=0
for entry in "${child_env[@]}"; do
  case "$entry" in PATH=*|HOME=*|LANG=*|TMPDIR=*|XDG_CONFIG_HOME=*|UV_CACHE_DIR=*|LITELLM_MASTER_KEY=*) ;; *) have_key=1 ;; esac
done
if [ "$PROFILE" = "notrain" ] && [ "$have_key" -eq 0 ]; then
  echo "start-gateway: the notrain profile has no keyless pool. Add OPENROUTER_API_KEY (or another" >&2
  echo "               no-train pool's key, see: ccr pools) to $ENV_FILE and run again." >&2
  exit 1
fi
if [ "$PROFILE" = "public" ] && [ "$have_key" -eq 0 ]; then
  echo "Note: no provider keys in $ENV_FILE. Running on the two keyless pools only (Kilo: 200 requests"
  echo "      an hour per IP address; OVHcloud: 2 a minute per model). Add keys for more: ccr pools"
fi

LOG="$LOG_DIR/gateway-$PROFILE.log"
echo "Gateway ($PROFILE) on http://127.0.0.1:$PORT  litellm $LITELLM_VERSION  log: $LOG"

# Each log line gets a timestamp so scripts/budget-alert.sh can count by day.
env -i "${child_env[@]}" \
  uvx --from "litellm[proxy]==$LITELLM_VERSION" \
  litellm --config "$REPO/litellm/config.$PROFILE.yaml" --host 127.0.0.1 --port "$PORT" 2>&1 |
  while IFS= read -r line; do
    printf '%s %s\n' "$(date +%Y-%m-%dT%H:%M:%S)" "$line"
  done | tee -a "$LOG"
