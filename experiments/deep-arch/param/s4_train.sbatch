#!/usr/bin/env bash
#SBATCH --job-name=s4-train
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=0
#SBATCH --output=%x_%j.out
# Override --gres and set SEED2 to run two independent seeds.
set -euo pipefail

cd "${S4_REPO:-${SLURM_SUBMIT_DIR:-$PWD}}"
IFS=, read -r -a devices <<< "${CUDA_VISIBLE_DEVICES:?Slurm must expose the allocated GPUs}"
seeds=("${SEED:-0}")
if [[ -n "${SEED2:-}" ]]; then seeds+=("$SEED2"); fi
if [[ -n "${ARMS_FILE:-}" ]]; then
    mapfile -t arms < "$ARMS_FILE"
    expected_lanes=${#arms[@]}
    python=${S4_PY:-/var/tmp/pulsar_s4/venv/bin/python}
else
    : "${ROBOT_XML:?}" "${BELIEF_PATH:?}" "${LIMITER_PATH:?}" "${S3_VALUES:?}" "${TEACHERS:?}" "${OUT:?}"
    expected_lanes=${#seeds[@]}
    if [[ "${SEED2:-}" == "${seeds[0]}" ]]; then
        echo "SEED2 must differ from SEED" >&2
        exit 2
    fi
    venv=${VENV:-${SLURM_TMPDIR:-/tmp}/pulsar_s4_train_${SLURM_JOB_ID:-local}}
    python=$venv/bin/python
fi
if (( expected_lanes == 0 || expected_lanes != ${#devices[@]} )); then
    echo "Submit with one GPU per seed or arm" >&2
    exit 2
fi

command_for_lane() {
    local lane=$1
    command=("$python" -m deep.s4.train --device cuda:0)
    if [[ -n "${ARMS_FILE:-}" ]]; then
        command+=(--config "${arms[$lane]}")
    else
        command+=(--config "${S4_CONFIG:-deep/s4/configs/b0.json}" --seed "${seeds[$lane]}"
            --robot-xml "$ROBOT_XML" --belief-path "$BELIEF_PATH" --limiter-path "$LIMITER_PATH"
            --s3-values "$S3_VALUES" --teachers "$TEACHERS" --output-dir "$OUT/seed_${seeds[$lane]}")
    fi
    if [[ -n "${STEPS:-}" ]]; then command+=(--steps "$STEPS"); fi
}

if [[ "${1:-}" == --print-command ]]; then
    for lane in "${!devices[@]}"; do
        command_for_lane "$lane"
        printf 'CUDA_VISIBLE_DEVICES=%q ' "${devices[$lane]}"
        printf '%q ' "${command[@]}"
        printf '\n'
    done
    exit 0
fi

if [[ -z "${ARMS_FILE:-}" ]]; then
    : "${WHEELS:?cu12 Warp wheel directory}" "${REQUIREMENTS:?req_param_cu12_mj310 path}"
    : "${TORCH_SITE:?installed CUDA Torch site-packages directory}"
    if rg -qi '^\s*mujoco[-_.]core\b' "$REQUIREMENTS"; then
        echo "Use the MuJoCo 3.10 requirements without mujoco-core" >&2
        exit 2
    fi
    export UV_OFFLINE=1
    uv venv --python "${S4_PYTHON:-3.12}" "$venv"
    find_links=(--find-links "$WHEELS")
    if [[ -n "${EXTRA_FIND_LINKS:-}" ]]; then find_links+=(--find-links "$EXTRA_FIND_LINKS"); fi
    uv pip install --python "$python" --no-index --no-deps "${find_links[@]}" -r "$REQUIREMENTS"
    site=$("$python" -c "import sysconfig; print(sysconfig.get_paths()['purelib'])")
    printf '%s\n' "$TORCH_SITE" > "$site/zz_torch_site.pth"
    "$python" -c 'import mujoco, mjlab, torch; assert mujoco.mj_versionString().startswith("3.10."); assert torch.cuda.is_available()'
fi

export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}" PYTHONUNBUFFERED=1
pids=()
for lane in "${!devices[@]}"; do
    command_for_lane "$lane"
    CUDA_VISIBLE_DEVICES="${devices[$lane]}" "${command[@]}" &
    pids+=("$!")
done
status=0
for pid in "${pids[@]}"; do wait "$pid" || status=1; done
exit "$status"
