#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/common.sh"
instance=${1:?instance ID}
[[ "$instance" =~ ^[0-9]+$ ]] || exit 2
command=(vastai destroy instance "$instance" -y)
if [[ "${2:-}" == --print-command ]]; then
    print_command "${command[@]}"
else
    exec "${command[@]}"
fi
