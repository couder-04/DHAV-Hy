#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
source "$here/common.sh"
ssh_target "${1:?host}" "${2:?port}"
state=${3:?local rental state JSON}
repo=$(cd "$here/../.." && pwd)
: "${BELIEF_PATH:?}" "${LIMITER_PATH:?}" "${S3_VALUES:?}" "${ROBOT_ASSETS:?}" "${ROBOT_XML_REL:?}"
: "${TEACHER_ASSETS:?}" "${TEACHERS_REL:?}"
prepare=("${ssh_cmd[@]}" "umask 077; mkdir -p '$workspace'; chmod 700 '$workspace'")
unpack=("${ssh_cmd[@]}" "cd '$workspace' && tar --no-same-owner -xzf incoming.tgz && rm incoming.tgz")
if [[ "${4:-}" == --print-command ]]; then
    print_command "${prepare[@]}"
    print_command "${scp_cmd[@]}" STAGED_TARBALL "$remote/incoming.tgz"
    print_command "${unpack[@]}"
    exit 0
fi
umask 077
temp=$(mktemp -d)
trap 'rm -rf -- "$temp"' EXIT
stage=$temp/stage
mkdir -p "$stage/assets" "$stage/repo" "$stage/ops"
cp -a "$repo/deep" "$stage/repo/"
cp -- "$here/"{common.sh,run.sh,pyproject.toml} "$stage/ops/"
cp -- "$state" "$stage/instance.json"
cp -- "$BELIEF_PATH" "$stage/assets/belief.pt"
cp -- "$LIMITER_PATH" "$stage/assets/limiter.pt"
cp -- "$S3_VALUES" "$stage/assets/s3_values.json"
cp -- "${S4_CONFIG:-$repo/deep/s4/configs/b0.json}" "$stage/assets/config.json"
# Dereference asset symlinks so the instance receives the meshes and teacher scripts.
cp -aL -- "$ROBOT_ASSETS" "$stage/assets/robot"
cp -aL -- "$TEACHER_ASSETS" "$stage/assets/teachers"
[[ -f "$stage/assets/robot/$ROBOT_XML_REL" && -f "$stage/assets/teachers/$TEACHERS_REL" ]]
python3 - "$stage" "$ROBOT_XML_REL" "$TEACHERS_REL" <<'PY'
import json
import sys
from pathlib import Path

stage, xml, teachers = sys.argv[1:]
assets = Path(stage) / "assets"
for directory, relative in (("robot", xml), ("teachers", teachers)):
    root = assets / directory
    if not (root / relative).resolve().is_relative_to(root.resolve()):
        raise SystemExit(f"{directory} path must stay inside its asset directory")
(assets / "paths.json").write_text(json.dumps({"robot_xml": xml, "teachers": teachers}))
PY
tar --exclude=__pycache__ --exclude=.git -czf "$temp/incoming.tgz" -C "$stage" .
"${prepare[@]}"
"${scp_cmd[@]}" "$temp/incoming.tgz" "$remote/incoming.tgz"
"${unpack[@]}"
