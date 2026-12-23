#!/usr/bin/env bash
# Runs ON the vast.ai instance, from /workspace/pulsar_setup (staged by python -m deep.jobs.vast).
# DRY_RUN=1 (default) prints every step; DRY_RUN=0 executes. Secrets are files in
# /workspace/pulsar_secrets (deploy key, kaggle.json); their contents and paths are never printed.
set -euo pipefail
DRY_RUN=${DRY_RUN:-1}
cd "$(dirname "$0")"
# shellcheck disable=SC1091
source ./job.env   # VastJob fields in upper case (no secrets)

WORK=/workspace
REPO_DIR=$WORK/deep
SECRETS=$WORK/pulsar_secrets
RELAY_DIR=$WORK/relay
RESULTS_DIR=$WORK/results
SNAPSHOT_DIR=$WORK/checkpoint_snapshots

run() {
    # Print the command, then run it unless dry. Never pass secret values as arguments.
    echo "+ $*"
    if [ "$DRY_RUN" = "0" ]; then "$@"; fi
}

secret_setup() {
    echo "+ install the deploy key and Kaggle credentials (mode 600, not printed)"
    if [ "$DRY_RUN" = "0" ]; then
        chmod 600 "$SECRETS"/*
        mkdir -p "$HOME/.kaggle"
        install -m 600 "$SECRETS/kaggle.json" "$HOME/.kaggle/kaggle.json"
        export GIT_SSH_COMMAND="ssh -i $SECRETS/deploy_key -o IdentitiesOnly=yes -o StrictHostKeyChecking=accept-new"
    fi
}

relay() {   # relay <args of python -m deep.jobs.kaggle>
    run env PYTHONPATH="$REPO_DIR" uv run --project "$REPO_DIR/$S4_ENV_DIR" \
        python -m deep.jobs.kaggle "$@" --execute
}

checkpoint() {   # copy the run's checkpoints to the instance disk and push a relay version
    local stamp
    stamp=$(date -u +%Y%m%dT%H%M%SZ)
    run mkdir -p "$SNAPSHOT_DIR/$stamp" "$RELAY_DIR"
    run rsync -a "$CHECKPOINT_SOURCE_DIR/" "$SNAPSHOT_DIR/$stamp/"
    run rsync -a --delete "$CHECKPOINT_SOURCE_DIR/" "$RELAY_DIR/checkpoints/"
    relay push "$RELAY_DIR" "$RELAY_DATASET" --version-message "checkpoint $stamp"
}

secret_setup
run git clone "$REPO_SSH_URL" "$REPO_DIR"
run git -C "$REPO_DIR" checkout --detach "$REPO_COMMIT"
# The S4 env is its own uv project (mjlab needs other MuJoCo bindings than the main project);
# its pyproject selects the CUDA torch build for GPU instances.
run uv sync --project "$REPO_DIR/$S4_ENV_DIR"
relay pull "$DATA_DATASET" "$WORK/data"

echo "+ start: $RUN_COMMAND"
if [ "$DRY_RUN" = "0" ]; then
    (cd "$REPO_DIR" && bash -c "$RUN_COMMAND") > "$WORK/run.log" 2>&1 &
    RUN_PID=$!
    while kill -0 "$RUN_PID" 2>/dev/null; do
        sleep "$CHECKPOINT_INTERVAL_S"
        checkpoint || echo "checkpoint push failed; continuing (snapshot kept on disk)"
    done
    wait "$RUN_PID"
else
    echo "+ every ${CHECKPOINT_INTERVAL_S} s while the run lives:"
    checkpoint
fi
checkpoint
run mkdir -p "$RESULTS_DIR"
echo "+ standard analysis: $ANALYSIS_COMMAND"
if [ "$DRY_RUN" = "0" ]; then
    (cd "$REPO_DIR" && bash -c "$ANALYSIS_COMMAND") > "$RESULTS_DIR/analysis.log" 2>&1
fi
run rsync -a "$WORK/run.log" "$RESULTS_DIR/"
run rsync -a "$RESULTS_DIR/" "$RELAY_DIR/results/"
relay push "$RELAY_DIR" "$RELAY_DATASET" --version-message "results $LABEL"
echo "done; fetch with: vastai copy C.<instance>:$RESULTS_DIR/ local:<dir>/"
