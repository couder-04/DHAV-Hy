#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
source "$here/common.sh"

if [[ "${1:-}" == --watchdog ]]; then
    sleep_until "$2"
    for attempt in 1 2 3; do
        bash "$here/destroy.sh" "$3" && exit 0
        sleep 5
    done
    exit 1
fi

offer=${1:?offer ID}
label=${2:?robot_ label}
hours=${3:?maximum hours}
state=${4:?local state JSON path}
disk=${VAST_DISK_GB:-64}
if [[ ! "$offer" =~ ^[0-9]+$ || ! "$label" =~ ^robot_[A-Za-z0-9_.-]+$ ||
      ! "$hours" =~ ^[0-9]+([.][0-9]+)?$ || ! "$disk" =~ ^[1-9][0-9]*$ ]]; then
    echo "Usage: rent.sh OFFER_ID robot_LABEL MAX_HOURS STATE.json [--print-command]" >&2
    exit 2
fi
duration=$(awk -v hours="$hours" 'BEGIN {printf "%d", hours * 3600}')
if (( duration < 1 )); then
    echo "MAX_HOURS must allow at least one second" >&2
    exit 2
fi
command=(vastai create instance "$offer" --image vastai/pytorch:cuda-13.0.3-auto
    --label "$label" --disk "$disk" --ssh --direct --cancel-unavail --raw)
if [[ "${5:-}" == --print-command ]]; then
    print_command "${command[@]}"
    exit 0
fi

umask 077
(set -o noclobber; : > "$state")
deadline=$(( $(date +%s) + duration ))
if ! response=$("${command[@]}"); then
    rm -f -- "$state"
    exit 1
fi
if ! instance=$(python3 -c 'import json, sys; r = json.load(sys.stdin); assert r["success"]; print(int(r["new_contract"]))' <<< "$response"); then
    printf '%s\n' "$response" > "$state"
    echo "Could not identify the rental. Inspect $state immediately." >&2
    exit 1
fi
nohup bash "$here/rent.sh" --watchdog "$deadline" "$instance" \
    > "$state.watchdog.log" 2>&1 < /dev/null &
printf '{"instance_id":%s,"deadline_s":%s,"label":"%s"}\n' "$instance" "$deadline" "$label" > "$state"
printf 'Instance %s. Once SSH is ready, obtain the endpoint with vastai ssh-url %s\n' "$instance" "$instance"
