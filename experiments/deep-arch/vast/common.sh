#!/usr/bin/env bash
# Shared by the vast/ launchers (sourced). They run ON a rented box from the repo checkout,
# started by deep/jobs/vast/setup_instance.sh, which sets END_S (epoch s) from the job's
# max_hours (cost guard) and destroys the instance when the launcher ends.
# DRY_RUN=1 prints the commands instead of running them (tests).
set -uo pipefail
DRY_RUN="${DRY_RUN:-0}"
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
RESULTS="${RESULTS:-/workspace/results}"
PY="${PY:-$REPO/.venv/bin/python}"
: "${END_S:?END_S (epoch s) is set by setup_instance.sh from max_hours; set it when run by hand}"
export PYTHONPATH="$REPO${PYTHONPATH:+:$PYTHONPATH}" PYTHONUNBUFFERED=1

run() {   # print, then run unless DRY_RUN=1
    echo "+ $*"
    if [ "$DRY_RUN" != "1" ]; then "$@"; fi
}

gpu_count() {   # GPUs of the box (0 on a CPU box)
    nvidia-smi -L 2>/dev/null | grep -c '^GPU ' || true
}

seconds_left() {   # seconds until END_S (never negative)
    local left_s=$(( ${END_S%.*} - $(date +%s) ))
    echo $(( left_s > 0 ? left_s : 0 ))
}

log_revision() {   # log_revision <out dir> <name=value ...>: code revision, machine and config
    local out=$1
    shift
    mkdir -p "$out"
    {
        echo "time $(date -u +%FT%TZ)"
        echo "commit $(git -C "$REPO" rev-parse HEAD 2>/dev/null || cat "$REPO/COMMIT" 2>/dev/null)"
        echo "local diff:"
        git -C "$REPO" status --short 2>/dev/null
        echo "cores $(nproc)"
        echo "gpus $(gpu_count)"
        nvidia-smi --query-gpu=index,name,memory.total,compute_cap --format=csv,noheader 2>/dev/null
        echo "end_s $END_S"
        for setting in "$@"; do echo "config $setting"; done
    } > "$out/revision.txt"
    cat "$out/revision.txt"
}
