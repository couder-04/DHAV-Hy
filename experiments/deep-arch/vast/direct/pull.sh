#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/common.sh"
ssh_target "${1:?host}" "${2:?port}"
destination=${3:?local output directory}
command=("${scp_cmd[@]}" -r "$remote/results" "$destination/")
if [[ "${4:-}" == --print-command ]]; then
    print_command "${command[@]}"
else
    mkdir -p -- "$destination"
    exec "${command[@]}"
fi
