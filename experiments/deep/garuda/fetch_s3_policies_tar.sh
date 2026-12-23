#!/bin/bash
# Run on garuda's login node with GH_TOKEN exported. Exports go into s3_policies.
set -euo pipefail
: "${GH_TOKEN:?export GH_TOKEN first (read -s)}"
ROOT="${PULSAR_ROOT:-$HOME/pulsar_interIIT}"
SOURCE="$ROOT/${S3_SOURCE:-pulsar_design}"
POLICIES="$ROOT/s3_policies"
DOWNLOADS="$ROOT/downloads"
source_tool="$SOURCE/deep/jobs/s3_tests/policy_source.py"
mkdir -p "$POLICIES" "$DOWNLOADS"

manifest_lines=$(python3 - "$SOURCE/deep/s3/policies.json" <<'PY'
import json
import sys

with open(sys.argv[1], encoding="utf-8") as manifest:
    for entry in json.load(manifest)["drivers"]:
        print(entry["name"], entry["repo"], entry["commit"], entry["path"])
PY
)
while read -r name repo commit path; do
    destination=$(python3 "$source_tool" find "$POLICIES" "$name" "$repo" "$commit" "$path")
    if [[ -z "$destination" ]]; then
        staging=$(mktemp -d "$DOWNLOADS/s3_${name}_XXXXXX")
        archive="$staging/source.tgz"
        printf 'header = "Authorization: token %s"\n' "$GH_TOKEN" |
            curl -sSfL -K - "https://api.github.com/repos/$repo/tarball/$commit" -o "$archive"
        top=$(tar tzf "$archive" | sed -n '1p' | cut -d/ -f1)
        tar xzf "$archive" -C "$staging" "$top/$path"
        destination=$(mktemp -d "$POLICIES/$name.XXXXXX")
        cp -r "$staging/$top/$path/." "$destination/"
        [[ -f "$destination/deploy.yaml" ]]
        if [[ "$name" == dark_62d9c6a ]]; then
            [[ -f "$destination/final.pt" ]]
        else
            [[ -f "$destination/final.pt" || -f "$destination/policy.pt" ]]
        fi
        python3 "$source_tool" write "$destination" "$name" "$repo" "$commit" "$path"
    fi
    echo "policy ready $destination ($repo@$commit:$path)"
done <<< "$manifest_lines"
