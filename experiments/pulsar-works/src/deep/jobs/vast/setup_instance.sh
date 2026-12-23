#!/usr/bin/env bash
# Runs ON the vast.ai instance, from /workspace/pulsar_setup (staged by python -m deep.jobs.vast).
# DRY_RUN=1 (default) prints every step; DRY_RUN=0 executes. Secrets are files in
# /workspace/pulsar_secrets (deploy key, kaggle.json, vast_api_key); their contents and paths are
# never printed.
#
# Cost guard (user, 1 Dec: the vast budget is small, nothing may idle): the instance releases
# itself when the work ends, fails, or MAX_HOURS passes. The work gets MAX_HOURS minus
# RESULTS_GRACE_S (exported as END_S, epoch seconds, for the launchers in vast/); then the results
# are pushed to the relay dataset and the instance is DESTROYED. If that push fails the instance is
# only STOPPED (storage billing only) so the results stay on its disk. A watchdog destroys the
# instance at MAX_HOURS whatever the script is doing. The deadline is kept in
# /workspace/guard_end_s, so a restart (resumed interruptible offer, onstart) keeps the first one.
set -euo pipefail
DRY_RUN=${DRY_RUN:-1}
cd "$(dirname "$0")"
# shellcheck disable=SC1091
source ./job.env   # VastJob fields in upper case (no secrets), plus INSTANCE_ID

WORK=/workspace
REPO_DIR=$WORK/deep
SECRETS=$WORK/pulsar_secrets
RELAY_DIR=$WORK/relay
RESULTS_DIR=$WORK/results
SNAPSHOT_DIR=$WORK/checkpoint_snapshots
GUARD_END_FILE=$WORK/guard_end_s
FINISHED_MARKER=$WORK/JOB_FINISHED
INSTANCE_ID=${INSTANCE_ID:-${CONTAINER_ID:-}}
VASTAI=${VASTAI:-uvx vastai}   # the vast CLI on the instance (reads ~/.config/vastai/vast_api_key)
case "$CHECKPOINT_SOURCE_DIR" in
    /*) ;;
    *) CHECKPOINT_SOURCE_DIR=$REPO_DIR/$CHECKPOINT_SOURCE_DIR ;;
esac

run() {
    # Print the command, then run it unless dry. Never pass secret values as arguments.
    echo "+ $*"
    if [ "$DRY_RUN" = "0" ]; then "$@"; fi
}

if [ -e "$FINISHED_MARKER" ]; then
    # A stopped instance restarted by hand to fetch results: never run the job again.
    echo "job already finished ($FINISHED_MARKER); nothing to do"
    exit 0
fi
if [ "$DRY_RUN" = "0" ]; then
    exec 9> "$WORK/setup.lock"
    flock -n 9 || { echo "another setup run holds $WORK/setup.lock"; exit 0; }
fi

# --- cost guard -------------------------------------------------------------------------------
now_s=$(date +%s)
if [ "$DRY_RUN" = "0" ] && [ -s "$GUARD_END_FILE" ]; then
    HARD_END_S=$(cat "$GUARD_END_FILE")
else
    HARD_END_S=$(awk -v start="$now_s" -v hours="$MAX_HOURS" \
        'BEGIN {printf "%d", start + hours * 3600}')
    if [ "$DRY_RUN" = "0" ]; then echo "$HARD_END_S" > "$GUARD_END_FILE"; fi
fi
END_S=$(( HARD_END_S - RESULTS_GRACE_S ))
export END_S
echo "+ cost guard: work until $END_S, release by $HARD_END_S (max_hours $MAX_HOURS)"
if [ "$DRY_RUN" = "0" ] && [ -z "$INSTANCE_ID" ]; then
    echo "no INSTANCE_ID: the instance could not release itself, refusing to start" >&2
    exit 1
fi

release_instance() {   # release_instance destroy|stop
    echo "+ $VASTAI $1 instance $INSTANCE_ID"
    if [ "$DRY_RUN" = "0" ]; then
        # shellcheck disable=SC2086
        $VASTAI "$1" instance "$INSTANCE_ID" < /dev/null || echo "vastai $1 failed"
    fi
}

sleep_until() {   # sleep_until <epoch s>
    local left_s=$(( $1 - $(date +%s) ))
    if [ "$left_s" -gt 0 ]; then sleep "$left_s"; fi
}

WATCHDOG_PID=""
RUN_PID=""
if [ "$DRY_RUN" = "0" ]; then
    # Output to a file: the watchdog must not hold the caller's pipes open.
    (
        sleep_until "$HARD_END_S"
        echo "max_hours reached: destroying the instance"
        release_instance destroy
    ) > "$WORK/watchdog.log" 2>&1 &
    WATCHDOG_PID=$!
fi

stop_watchdog() {
    if [ -n "$WATCHDOG_PID" ]; then
        pkill -P "$WATCHDOG_PID" 2>/dev/null || true
        kill "$WATCHDOG_PID" 2>/dev/null || true
    fi
}

secret_setup() {
    echo "+ install the deploy key, Kaggle and vast credentials (mode 600, not printed)"
    if [ "$DRY_RUN" = "0" ]; then
        chmod 600 "$SECRETS"/*
        mkdir -p "$HOME/.kaggle" "$HOME/.config/vastai"
        install -m 600 "$SECRETS/kaggle.json" "$HOME/.kaggle/kaggle.json"
        if [ -f "$SECRETS/vast_api_key" ]; then
            install -m 600 "$SECRETS/vast_api_key" "$HOME/.config/vastai/vast_api_key"
            install -m 600 "$SECRETS/vast_api_key" "$HOME/.vast_api_key"
        fi
        export GIT_SSH_COMMAND="ssh -i $SECRETS/deploy_key -o IdentitiesOnly=yes -o StrictHostKeyChecking=accept-new"
    fi
}

relay() {   # relay <args of python -m deep.jobs.kaggle>
    # --no-sync: keep the torch build install_torch.sh put in (a sync would restore the lock).
    run env PYTHONPATH="$REPO_DIR" uv run --no-sync --project "$REPO_DIR/$S4_ENV_DIR" \
        python -m deep.jobs.kaggle "$@" --execute
}

checkpoint() {   # copy the run's checkpoints to the instance disk and push a relay version
    local stamp
    stamp=$(date -u +%Y%m%dT%H%M%SZ)
    if [ "$DRY_RUN" = "0" ] && [ ! -d "$CHECKPOINT_SOURCE_DIR" ]; then return 0; fi
    run mkdir -p "$SNAPSHOT_DIR/$stamp" "$RELAY_DIR" || return
    run rsync -a "$CHECKPOINT_SOURCE_DIR/" "$SNAPSHOT_DIR/$stamp/" || return
    run rsync -a --delete "$SNAPSHOT_DIR/$stamp/" "$RELAY_DIR/checkpoints/" || return
    relay push "$RELAY_DIR" "$RELAY_DATASET" --version-message "checkpoint $stamp"
}

stop_run() {   # end the work's whole process group (the launcher and its children)
    if [ -n "$RUN_PID" ] && kill -0 "$RUN_PID" 2>/dev/null; then
        kill -TERM -- "-$RUN_PID" 2>/dev/null || kill -TERM "$RUN_PID" 2>/dev/null || true
    fi
}

finish() {   # on every exit (done, failed, deadline, signal): results out, then release
    local exit_code=$?
    set +e
    trap - EXIT
    stop_run
    checkpoint || echo "final checkpoint push failed; continuing with results"
    run mkdir -p "$RESULTS_DIR" "$RELAY_DIR"
    if [ "$DRY_RUN" = "0" ] && [ -f "$WORK/run.log" ]; then
        rsync -a "$WORK/run.log" "$RESULTS_DIR/"
    fi
    run rsync -a "$RESULTS_DIR/" "$RELAY_DIR/results/"
    local relay_status=0
    relay push "$RELAY_DIR" "$RELAY_DATASET" --version-message "results $LABEL" || relay_status=$?
    if [ "$DRY_RUN" = "0" ]; then date -u +%FT%TZ > "$FINISHED_MARKER"; fi
    if [ "$relay_status" = "0" ]; then
        release_instance destroy
    else
        echo "results push failed: stopping (not destroying) so the disk keeps the results"
        release_instance stop
    fi
    stop_watchdog
    if [ "$exit_code" = "0" ]; then exit_code=$relay_status; fi
    exit "$exit_code"
}
trap finish EXIT
trap 'exit 143' TERM INT

# --- setup ------------------------------------------------------------------------------------
secret_setup
if [ "$DRY_RUN" = "0" ] && [ -d "$REPO_DIR/.git" ]; then
    echo "+ repository present (restart): $REPO_DIR"
else
    run git clone "$REPO_SSH_URL" "$REPO_DIR"
fi
run git -C "$REPO_DIR" checkout --detach "$REPO_COMMIT"
# The S4 env is its own uv project (mjlab needs other MuJoCo bindings than the main project).
run uv sync --project "$REPO_DIR/$S4_ENV_DIR"
if [ "$IS_MAIN_ENV_SYNCED" = "True" ]; then run uv sync --project "$REPO_DIR" --frozen; fi
if [ -n "$TORCH_CUDA" ]; then
    # Blackwell (sm_120) needs the cu128 build; "auto" picks it from the GPU (vast/install_torch.sh).
    run env TORCH_CUDA="$TORCH_CUDA" bash "$REPO_DIR/vast/install_torch.sh" "$REPO_DIR/$S4_ENV_DIR"
    if [ "$IS_MAIN_ENV_SYNCED" = "True" ]; then
        run env TORCH_CUDA="$TORCH_CUDA" bash "$REPO_DIR/vast/install_torch.sh" "$REPO_DIR"
    fi
fi
if [ "$DRY_RUN" = "0" ] && [ -e "$WORK/data/.pulled" ]; then
    echo "+ data present (restart): $WORK/data"
else
    relay pull "$DATA_DATASET" "$WORK/data"
    if [ "$DRY_RUN" = "0" ]; then mkdir -p "$WORK/data" && touch "$WORK/data/.pulled"; fi
fi

# --- work -------------------------------------------------------------------------------------
echo "+ start: $RUN_COMMAND"
run_status=0
if [ "$DRY_RUN" = "0" ]; then
    # Own process group, so the guard can stop the launcher and all its children at once.
    (cd "$REPO_DIR" && exec setsid bash -c "$RUN_COMMAND") > "$WORK/run.log" 2>&1 &
    RUN_PID=$!
    while kill -0 "$RUN_PID" 2>/dev/null; do
        # Poll so a short or failed run does not wait a full checkpoint interval.
        next_checkpoint_s=$((SECONDS + CHECKPOINT_INTERVAL_S))
        while kill -0 "$RUN_PID" 2>/dev/null && [ "$SECONDS" -lt "$next_checkpoint_s" ]; do
            if [ "$(date +%s)" -ge "$END_S" ]; then
                echo "work deadline reached (max_hours minus the results grace): stopping"
                stop_run
            fi
            sleep 1
        done
        if ! kill -0 "$RUN_PID" 2>/dev/null; then break; fi
        checkpoint || echo "checkpoint push failed; continuing (snapshot kept on disk)"
    done
    wait "$RUN_PID" || run_status=$?
else
    echo "+ every ${CHECKPOINT_INTERVAL_S} s while the run lives:"
    checkpoint
fi
echo "+ standard analysis: $ANALYSIS_COMMAND"
analysis_status=0
if [ "$DRY_RUN" = "0" ] && [ "$run_status" = "0" ]; then
    mkdir -p "$RESULTS_DIR"
    (cd "$REPO_DIR" && bash -c "$ANALYSIS_COMMAND") > "$RESULTS_DIR/analysis.log" 2>&1 \
        || analysis_status=$?
fi
if [ "$run_status" != "0" ]; then exit "$run_status"; fi
exit "$analysis_status"
