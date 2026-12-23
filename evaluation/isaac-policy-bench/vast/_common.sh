# sourced by the other scripts. Reads secrets from the environment only; never prints or stores them.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/.." && pwd)"
PY="${PYTHON:-python3}"

need_key() {  # need_key VAR_NAME
  if [ -z "${!1:-}" ]; then echo "ERROR: environment variable $1 is not set (it is read from ~/.env by your shell; this script never writes it anywhere)." >&2; exit 1; fi
}
vast() { vastai "$@" --api-key "$VAST_API_KEY"; }       # flag syntax checked against vastai 1.12.0 help
confirm() {  # confirm "question"  -> returns 0 only on an explicit y / Y
  read -r -p "$1 [y/N] " ans
  [ "$ans" = "y" ] || [ "$ans" = "Y" ]
}
resolve_ssh() {  # SSH_HOST + SSH_PORT in the environment win (no Vast API needed); else INSTANCE_ID + VAST_API_KEY
  if [ -n "${SSH_HOST:-}" ] && [ -n "${SSH_PORT:-}" ]; then
    [[ "$SSH_HOST" =~ ^[A-Za-z0-9_.-]+$ && "$SSH_PORT" =~ ^[0-9]+$ ]] || { echo "bad SSH_HOST/SSH_PORT" >&2; exit 1; }
    return 0
  fi
  resolve_ssh_vast
}
resolve_ssh_vast() {  # resolve_ssh_vast  -> sets SSH_HOST SSH_PORT from INSTANCE_ID (vastai ssh-url prints ssh://root@HOST:PORT)
  need_key VAST_API_KEY
  : "${INSTANCE_ID:?set INSTANCE_ID=<vast instance id>}"
  local url; url="$(vast ssh-url "$INSTANCE_ID")"
  SSH_HOST="$(echo "$url" | sed -E 's#^ssh://[^@]*@([^:]+):([0-9]+).*#\1#')"
  SSH_PORT="$(echo "$url" | sed -E 's#^ssh://[^@]*@([^:]+):([0-9]+).*#\2#')"
  [[ "$SSH_HOST" =~ ^[A-Za-z0-9_.-]+$ && "$SSH_PORT" =~ ^[0-9]+$ ]] || { echo "could not parse ssh url: $url" >&2; exit 1; }
}
