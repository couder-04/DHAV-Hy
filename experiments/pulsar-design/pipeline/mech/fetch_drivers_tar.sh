#!/bin/bash
# The 9 pinned drivers for a machine with an old git (mech_cpu: git 1.8.3, no http.extraHeader): GitHub tarballs
# at the pinned commit through curl, the token passed on stdin (-K -) so it never shows in the process list.
# Only downloads and unpacks: run it on the login node yourself; nothing is deleted (tarballs are kept in downloads/).
#   read -s GH_TOKEN; export GH_TOKEN
#   PULSAR_ROOT=${PULSAR_HOME} bash ${PULSAR_HOME}/pulsar_design/design/pipeline/mech/fetch_drivers_tar.sh
set -euo pipefail
: "${GH_TOKEN:?export GH_TOKEN first (read -s)}"
ROOT="${PULSAR_ROOT:-$HOME/pulsar_interIIT}"
SRC="$ROOT/pulsar_design"
DRV="$ROOT/drivers"
DL="$ROOT/downloads"
mkdir -p "$DRV" "$DL"
get() {   # get owner/repo ref out.tgz
    printf 'header = "Authorization: token %s"\n' "$GH_TOKEN" |
        curl -sSfL -K - "https://api.github.com/repos/$1/tarball/$2" -o "$3"
}
python3 - "$SRC/design/pipeline/drivers.json" <<'PY' > "$DRV/.list"
import json, sys
for d in json.load(open(sys.argv[1]))["drivers"]:
    print(d["name"], d["repo"], d["commit"], d["path"])
PY
while read -r name repo commit path; do
    dest="$DRV/$name"
    if [[ -e "$dest" ]]; then
        echo "driver exists, kept: $name"
        continue
    fi
    if [[ "$commit" == "branch" ]]; then            # our own repo: already unpacked in pulsar_design
        cp -r "$SRC/$path" "$dest"
    else
        tgz="$DL/${repo//\//_}_${commit:0:12}.tgz"
        [[ -s "$tgz" ]] || get "$repo" "$commit" "$tgz"
        top=$(tar tzf "$tgz" | sed -n 1p | cut -d/ -f1)     # sed reads to the end: no SIGPIPE under pipefail
        mkdir -p "$DL/x_$name"
        tar xzf "$tgz" -C "$DL/x_$name" "$top/$path"
        cp -r "$DL/x_$name/$top/$path" "$dest"
    fi
    ls "$dest"/deploy.yaml "$dest"/*.pt >/dev/null && echo "driver ok: $name ($repo@${commit:0:8}:$path)"
done < "$DRV/.list"
