#!/usr/bin/env bash
# Only the 8 pinned drivers from GitHub (for a cluster where the code came by copy and pypi is blocked).
#   read -s GH_TOKEN; export GH_TOKEN
#   SRC=<code folder holding design/pipeline/drivers.json> bash fetch_drivers.sh
# The token goes in a header for each git command only, never into .git/config (same as fetch.sh).
set -euo pipefail
: "${GH_TOKEN:?export GH_TOKEN first (read -s)}" "${SRC:?}"
ROOT="${PULSAR_ROOT:-/scratch/$USER/pulsar_cluster}"
DRV="$ROOT/drivers"
AUTH="Authorization: Basic $(printf 'x-access-token:%s' "$GH_TOKEN" | base64 | tr -d '\n')"
g() { GIT_TERMINAL_PROMPT=0 git -c http.extraHeader="$AUTH" "$@"; }   # fail, never ask for a password

mkdir -p "$DRV"
python3 - "$SRC/design/pipeline/drivers.json" <<'PY' > "$DRV/.list"
import json, sys
for d in json.load(open(sys.argv[1]))["drivers"]:
    print(d["name"], d["repo"], d["commit"], d["path"])
PY
while read -r name repo commit path; do
    dest="$DRV/$name"
    tmp="$DRV/.git_$name"
    [[ -d "$tmp/.git" ]] || g clone -q --filter=blob:none --no-checkout "https://github.com/$repo.git" "$tmp"
    if [[ "$commit" == "branch" ]]; then               # our own repo: the design branch tip
        g -C "$tmp" fetch -q origin design/redesign
        ref=FETCH_HEAD
    else
        g -C "$tmp" fetch -q origin "$commit" 2>/dev/null || g -C "$tmp" fetch -q origin
        ref="$commit"
    fi
    g -C "$tmp" checkout -q "$ref" -- "$path"          # lazy blob download: needs the token header too
    rm -rf "$dest" && cp -r "$tmp/$path" "$dest"
    ls "$dest"/deploy.yaml "$dest"/*.pt >/dev/null && echo "driver ok: $name ($repo@$(git -C "$tmp" rev-parse --short "$ref"):$path)"
done < "$DRV/.list"
