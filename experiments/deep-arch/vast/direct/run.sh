#!/usr/bin/env bash
# Run on the instance. Use --print-command locally to inspect the training arguments.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
source "$here/common.sh"
results="$workspace/results"
venv="$workspace/venv"
assets="$workspace/assets"
seed=${SEED:-0}
robot_xml="$assets/robot/${ROBOT_XML_REL:-dhav1w.xml}"
teachers="$assets/teachers/${TEACHERS_REL:-teachers.json}"

training_command() {
    command=("$venv/bin/python" -m deep.s4.train --device cuda:0 --seed "$seed"
        --config "$assets/config.json" --robot-xml "$robot_xml" --belief-path "$assets/belief.pt"
        --limiter-path "$assets/limiter.pt" --s3-values "$assets/s3_values.json"
        --teachers "$teachers" --output-dir "$results/seed_$seed")
    if [[ -n "${STEPS:-}" ]]; then command+=(--steps "$STEPS"); fi
}

if [[ "${1:-}" == --print-command ]]; then
    training_command
    print_command "${command[@]}"
    exit 0
fi

if [[ "${1:-}" == --watchdog ]]; then
    sleep_until "$2"
    # Send the credential over stdin rather than exposing it in argv or the log.
    key=${CONTAINER_API_KEY:?Vast instance API key}
    [[ "$key" =~ ^[A-Za-z0-9_-]+$ ]]
    printf 'header = "Authorization: Bearer %s"\n' "$key" |
        curl --config - --fail --silent --show-error --retry 3 --request DELETE \
            "https://console.vast.ai/api/v0/instances/$3/"
    exit
fi

if [[ "${1:-}" == --worker ]]; then
    exec 9>"$workspace/train.lock"
    flock -n 9
    train_end=$2
    trap 'printf "%s\n" "$?" > "$results/exit_status"' EXIT
    rm -f "$results/exit_status"
    export UV_PROJECT_ENVIRONMENT="$venv" PYTHONUNBUFFERED=1
    remaining=$(( train_end - $(date +%s) ))
    (( remaining > 0 ))
    if ! command -v uv >/dev/null; then
        export UV_INSTALL_DIR="$workspace/bin" UV_NO_MODIFY_PATH=1
        curl --fail --silent --show-error --location --max-time "$remaining" \
            https://astral.sh/uv/install.sh | timeout "$remaining" sh
        export PATH="$UV_INSTALL_DIR:$PATH"
    fi
    remaining=$(( train_end - $(date +%s) ))
    (( remaining > 0 ))
    timeout "$remaining" uv sync --project "$here" --python 3.12 --no-dev
    "$venv/bin/python" -c 'import mujoco, mjlab, torch, warp; assert mujoco.mj_versionString().startswith("3.10."); assert torch.version.cuda == "13.0"; assert torch.cuda.is_available(); assert warp.__version__ == "1.19.0"'
    readarray -t paths < <(python3 -c 'import json, sys; d=json.load(open(sys.argv[1])); print(d["robot_xml"]); print(d["teachers"])' "$assets/paths.json")
    robot_xml="$assets/robot/${paths[0]}"
    teachers="$assets/teachers/${paths[1]}"
    cd "$workspace/repo"
    training_command
    remaining=$(( train_end - $(date +%s) ))
    (( remaining > 0 ))
    timeout --signal=TERM --kill-after=10 "$remaining" "${command[@]}"
    exit
fi

mkdir -p "$results"
read -r deadline instance < <(python3 -c 'import json, sys; d=json.load(open(sys.argv[1])); print(int(d["deadline_s"]), int(d["instance_id"]))' "$workspace/instance.json")
grace=${RESULTS_GRACE_S:-300}
[[ "$grace" =~ ^[1-9][0-9]*$ ]]
[[ -n "${CONTAINER_API_KEY:-}" && "${CONTAINER_ID:-}" == "$instance" ]] ||
    { echo "Vast instance identity or scoped API key is missing" >&2; exit 2; }
train_end=$(( deadline - grace ))
(( train_end > $(date +%s) )) || { echo "Rental has no time left before result collection" >&2; exit 2; }
# Use the absolute rent deadline so restarting SSH cannot extend the billing budget.
nohup bash "$here/run.sh" --watchdog "$deadline" "$instance" \
    >> "$results/watchdog.log" 2>&1 < /dev/null &
nohup bash "$here/run.sh" --worker "$train_end" >> "$results/train.log" 2>&1 < /dev/null &
echo "Training PID $!. Work ends by $train_end, rental ends by $deadline (UTC epoch seconds)."
