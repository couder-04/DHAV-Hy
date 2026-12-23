#!/usr/bin/env bash
# Stage 2 on PARAM (login node, once per update): the code checkout and the 8 pinned drivers.
# Set SRC to use an already staged checkout, or set PULSAR_REPO and PULSAR_REF for the code remote.
# Needs: GH_TOKEN exported in the shell (never written to a file), cluster/setup.sh run before (stack + uv).
# The token goes in a header for each git command only, never into .git/config (same as cluster/setup.sh).
set -euo pipefail
: "${GH_TOKEN:?export GH_TOKEN first (read -s)}"
ROOT="${PULSAR_ROOT:-/scratch/$USER/pulsar_cluster}"
STAGED_SRC="${SRC:-}"
SRC="${STAGED_SRC:-$ROOT/src/pulsar_design}"
DRV="$ROOT/drivers"
AUTH="Authorization: Basic $(printf 'x-access-token:%s' "$GH_TOKEN" | base64 | tr -d '\n')"
g() { GIT_TERMINAL_PROMPT=0 git -c http.extraHeader="$AUTH" "$@"; }   # fail, never ask for a password

if [[ -z "$STAGED_SRC" ]]; then
    REF="${PULSAR_REF:-design/redesign}"
    if [[ -d "$SRC/.git" ]]; then
        g -C "$SRC" fetch "${PULSAR_REPO:-origin}" "$REF" && git -C "$SRC" checkout -q FETCH_HEAD
    else
        g clone --branch "$REF" "${PULSAR_REPO:-https://github.com/Jayinaksha/pulsar.git}" "$SRC"
    fi
fi
(cd "$SRC" && UV_CACHE_DIR="$ROOT/.uv-cache" UV_PYTHON_INSTALL_DIR="$ROOT/.uv-python" uv sync --frozen --extra collect)

mkdir -p "$DRV"
python3 - "$SRC/deep/data/drivers.json" <<'PY' > "$DRV/.list"
import json, sys
for d in json.load(open(sys.argv[1]))["drivers"]:
    print(d["name"], d["repo"], d["commit"], d["path"])
PY
while read -r name repo commit path; do
    dest="$DRV/$name"
    if [[ "$commit" == "branch" ]]; then
        rm -rf "$dest" && cp -r "$SRC/$path" "$dest"
    else
        tmp="$DRV/.git_$name"
        [[ -d "$tmp/.git" ]] || g clone -q --filter=blob:none --no-checkout "https://github.com/$repo.git" "$tmp"
        g -C "$tmp" fetch -q origin "$commit" 2>/dev/null || g -C "$tmp" fetch -q origin
        g -C "$tmp" checkout -q "$commit" -- "$path"          # lazy blob download: needs the token header too
        rm -rf "$dest" && cp -r "$tmp/$path" "$dest"
    fi
    ls "$dest"/deploy.yaml "$dest"/*.pt >/dev/null && echo "driver ok: $name ($repo@$commit:$path)"
done < "$DRV/.list"
