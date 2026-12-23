#!/usr/bin/env bash

workspace=/workspace/robot_s4

print_command() {
    printf '%q ' "$@"
    printf '\n'
}

sleep_until() {
    local remaining=$(( $1 - $(date +%s) ))
    if (( remaining > 0 )); then sleep "$remaining"; fi
}

ssh_target() {
    host=$1 port=$2
    if [[ ! "$host" =~ ^[A-Za-z0-9][A-Za-z0-9.-]*$ || ! "$port" =~ ^[0-9]{1,5}$ ]] ||
        (( 10#$port < 1 || 10#$port > 65535 )); then
        echo "Use a direct Vast SSH hostname and port" >&2
        exit 2
    fi
    ssh_cmd=(ssh -o BatchMode=yes -p "$port" "root@$host")
    scp_cmd=(scp -o BatchMode=yes -P "$port")
    remote="root@$host:$workspace"
}
