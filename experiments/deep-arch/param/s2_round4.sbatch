#!/usr/bin/env bash
# S2 round 4 (brief_s2_round4.md) on ONE exclusive PARAM GPU node (2 x A100), reusing the round 3 job
# (`python -m deep.jobs.round3 --plan round4`): runs packed on both GPUs under MPS, admitted by the
# measured RAM and GPU-memory rules (peak RssAnon + 25 % and
# logged GPU peak + 25 % + 1 GB per run), 4-0 first, then the arms. On the
# cores the GPU runs leave free (SIDE_WORK=1, on ONE node only) it also runs, at nice 19 on disjoint
# cores, (a) the S2 collections of COLLECT_PLAN and (b) the S3 measurement tests; both stop 30 min
# before the walltime. Resubmit with the same OUT to resume. No "robot" in new names.
#
# Required:  SRC PACK SPLIT OUT EXPECTED_COUNTS ROUND4_VALUES (JSON, every Round4Values field)
# Optional:  PART=all|ref|arms|data (default all = 4-0 + K2 + arms), DATA_SOURCE (with PART=data),
#            RUNS (comma list), RUNS_PER_GPU (default 6), GPU_MEMORY_GB (default 80),
#            SPEED_PROBE=off|all (default: off; all times baseline / tf32 / bf16 / compile,
#            table in $OUT/speed_probe.json), CONFIG_OVERRIDES, PREP_TMPDIR (memory-
#            mapped rows; default /tmp, must be node-local disk, not tmpfs), SIDE_WORK (1 = side work here)
# Side work (SIDE_WORK=1):
#   COLLECT_PLAN  file, one collection per line, run one after another:
#                 "<name> <target episodes> <collector args...>" (args of deep.data.collection.cli
#                 without --out/--episodes/--workers/--seed, e.g. --scripts S --drivers a,b ...)
#   S3_POLICIES S3_POLICY_SOURCES S3_SCRIPTS S3_FLAGS (e.g. "--all-cells --self-contact --smoothness
#                 --speeds ...", see deep/jobs/s3_tests/run_flags.py)
#
# Core split (CPU numbers of this allocation, from nproc):
#   JOB_CORES   = TRAIN_CORES + 8   the round 3 job: training workers + its 8 report cores (REPORT_CORES)
#   SPARE       = nproc - JOB_CORES
#   COLLECT_CORES = SPARE / 2       collector workers (one MuJoCo episode each)
#   S3_CORES    = SPARE - COLLECT_CORES   S3 workers
#   48 cores, TRAIN_CORES 20: job 0-27 (training 0-19, reports 20-27), collection 28-37, S3 38-47.
#   SIDE_WORK=0: the job takes every core.
#
# COLLECT_FIRST=1 (deep/jobs/round4_chain): the node chain instead of the single job.
#   Stage 1 at once: old-data split (second held-out driver by the Q9 rule) + pack with the
#   grip-change labels rebuilt offline from ROUND3_DATA (read-only) into $OUT/old_data/data, then
#   the old-data round 4 training ($OUT/old_data/job, --data-generation old, both GPUs from the
#   start: one run per GPU until a run has logged 300 updates, then the measured RAM / VRAM rule;
#   no separate speed probe unless SPEED_PROBE=all). Once the first 2 runs are admitted: round-3
#   re-scoring on GPU0 at nice 19 ($OUT/rescore_round3) and, with S4_SMOKE=1, S4_SMOKE_SCRIPT
#   (default param/s4_smoke_steps.sh) on GPU1 at nice 10 on 4 cores ($OUT/s4_smoke).
#   Collection (COLLECT_PLAN, every line to its target) on the collection cores, S3 on its cores.
#   COLLECT_PLAN names the C4 (validation), S2-1 (train), and S2-6 (extra train) cohorts.
#   S2-1 and S2-6 specify the same --budget and D68 --guaranteed-axis-shares JSON.
#   When collection and old-data training end, split + clean + pack and train each cohort.
#   NEW_JOB_ARGS can override hardware and run settings. ROUND3_LABEL_FIX is required for
#   a round-3 split with D53 exclusions.
#   Required: SRC OUT ROUND4_VALUES GAIT_FAMILY ROUND3_DATA (comma list of round-3 collect folders)
#             and PACK SPLIT (the round-3 pack + split, for the re-scoring)
#   Optional: COLLECT_PLAN, NEVER_HELDOUT (space list, e.g. the c787840 driver), OLD_RUNS,
#             OLD_DATA_C3=1, RESCORE_RUNS (space list of round-3 run folders), RESCORE_PRIOR,
#             S4_SMOKE=1, S4_SMOKE_SCRIPT, NEW_JOB_ARGS
#
#   sbatch --export=ALL [--reservation=iitp] [--nodelist=rpgpu009] param/s2_round4.sbatch
#SBATCH --job-name=pulsar_s2_round4
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --partition=gpu
#SBATCH --gres=gpu:2
#SBATCH --exclusive
#SBATCH --mem=0
#SBATCH --time=4-00:00:00
#SBATCH --signal=B:TERM@900
#SBATCH --output=%x_%j.out
set -uo pipefail
COLLECT_FIRST="${COLLECT_FIRST:-0}"
: "${SRC:?}" "${PACK:?}" "${SPLIT:?}" "${OUT:?}" "${ROUND4_VALUES:?}"
if (( COLLECT_FIRST == 1 )); then
    : "${GAIT_FAMILY:?}" "${ROUND3_DATA:?}"
else
    : "${EXPECTED_COUNTS:?}"
fi
SRC="$(cd "$SRC" && pwd)" || exit 1
PY="${PY:-$SRC/.venv/bin/python}"
cd "$SRC" || exit 1
mkdir -p "$OUT" || exit 1
OUT="$(cd "$OUT" && pwd)" || exit 1
export PYTHONPATH="$SRC${PYTHONPATH:+:$PYTHONPATH}" PYTHONUNBUFFERED=1
export MUJOCO_GL=glfw XFARM_GL=glfw  # PARAM nodes have no EGL/OSMesa (collection, S3)
export TMPDIR="${PREP_TMPDIR:-/tmp}"
echo "$(date +%T) node $(hostname), cores $(nproc), job $SLURM_JOB_ID, code $(cat "$SRC/COMMIT" 2>/dev/null), out $OUT"
df -hT "$TMPDIR" | tail -1
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader || exit 1
"$PY" -c "import torch, sys; print(torch.__version__, 'cuda', torch.cuda.device_count()); sys.exit(torch.cuda.device_count() < 2)" || exit 1
LEFT_S=$(squeue -h -j "$SLURM_JOB_ID" -o %L | awk -F'[-:]' '
    NF == 4 {print $1*86400+$2*3600+$3*60+$4}
    NF == 3 {print $1*3600+$2*60+$3}
    NF == 2 {print $1*60+$2}
')
[[ "$LEFT_S" =~ ^[0-9]+$ ]] || { echo "could not read remaining Slurm time"; exit 1; }
END_S=$(( $(date +%s) + LEFT_S ))
SIDE_END_S=$(( END_S - 1800 ))

# Core split (see the header).
mapfile -t CORES < <(taskset -cp $$ | awk -F': ' '{print $2}' | tr ',' '\n' |
    awk -F- '{ if (NF == 2) for (c = $1; c <= $2; c++) print c; else print $1 }')
NCPU=${#CORES[@]}
SIDE_WORK="${SIDE_WORK:-1}"
TRAIN_CORES="${TRAIN_CORES:-20}"
JOB_CORES=$(( SIDE_WORK == 1 ? TRAIN_CORES + 8 : NCPU ))
(( JOB_CORES <= NCPU )) || { echo "TRAIN_CORES $TRAIN_CORES + 8 > $NCPU cores"; exit 1; }
SPARE=$(( NCPU - JOB_CORES ))
# Without a collection plan the collection half of the spare cores goes to S3 instead.
if [[ -n "${COLLECT_PLAN:-}" ]]; then COLLECT_CORES=$(( SPARE / 2 )); else COLLECT_CORES=0; fi
S3_CORES=$(( SPARE - COLLECT_CORES ))
core_list() { local IFS=,; echo "${CORES[*]:$1:$2}"; }
JOB_SET=$(core_list 0 "$JOB_CORES")
COLLECT_SET=$(core_list "$JOB_CORES" "$COLLECT_CORES")
S3_SET=$(core_list $(( JOB_CORES + COLLECT_CORES )) "$S3_CORES")
if (( COLLECT_FIRST == 1 )) && [[ -n "${COLLECT_PLAN:-}" ]] &&
   { [[ ! -f "$COLLECT_PLAN" ]] || (( COLLECT_CORES == 0 )); }; then
    echo "COLLECT_PLAN requires a readable plan and separate collection cores" >&2
    exit 1
fi
echo "cores: job $JOB_SET | collection ${COLLECT_SET:-none} | S3 ${S3_SET:-none}"

ARGS=(--plan round4 --part "${PART:-all}" --round4-values "$ROUND4_VALUES"
      --runs-per-gpu "${RUNS_PER_GPU:-6}" --gpu-memory-gb "${GPU_MEMORY_GB:-80}"
      --speed-probe "${SPEED_PROBE:-off}" --pack "$PACK" --split "$SPLIT" --out "$OUT"
      --devices cuda:0,cuda:1 --walltime-end-s "$END_S" --expected-counts "${EXPECTED_COUNTS:-}")
[[ -n "${DATA_SOURCE:-}" ]] && ARGS+=(--data-source "$DATA_SOURCE")
[[ -n "${RUNS:-}" ]] && ARGS+=(--runs "$RUNS")
[[ -n "${CONFIG_OVERRIDES:-}" ]] && ARGS+=(--config-overrides "$CONFIG_OVERRIDES")

# MPS as round 3 (required).
export CUDA_MPS_PIPE_DIRECTORY="/tmp/pulsar_mps_${SLURM_JOB_ID}/pipe" CUDA_MPS_LOG_DIRECTORY="$OUT/mps_${SLURM_JOB_ID}"
mkdir -p "$CUDA_MPS_PIPE_DIRECTORY" "$CUDA_MPS_LOG_DIRECTORY" || exit 1
nvidia-cuda-mps-control -d || exit 1
SIDE_PIDS=()
stop_side() { for side_pid in "${SIDE_PIDS[@]}"; do kill -TERM "$side_pid" 2>/dev/null; done; }
trap 'stop_side; echo quit | nvidia-cuda-mps-control' EXIT
sleep 2
"$PY" -c "import torch; torch.zeros(1, device='cuda:1'); print('mps ok')" || exit 1

if (( SIDE_WORK == 1 )); then
    if (( COLLECT_FIRST == 1 )); then
        echo "collection: in the chain (COLLECT_FIRST=1)"
    elif [[ -n "${COLLECT_PLAN:-}" && -f "$COLLECT_PLAN" && COLLECT_CORES -gt 0 ]]; then
        mkdir -p "$OUT/collection"
        (
            while read -r name target rest; do
                [[ -z "$name" || "$name" == \#* ]] && continue
                (( $(date +%s) < SIDE_END_S )) || break
                read -ra collector <<< "$rest"
                echo "$(date +%T) collection $name: target $target episodes"
                "$PY" -m deep.jobs.round3.side_collection --out "$OUT/collection/$name" \
                    --workers "$COLLECT_CORES" --deadline-s "$SIDE_END_S" \
                    --target-episodes "$target" -- "${collector[@]}" || echo "collection $name exit $?"
            done < "$COLLECT_PLAN"
        ) > "$OUT/collection/collection.log" 2>&1 &
        # The subshell is pinned and niced as a whole; every child inherits both.
        taskset -cp "$COLLECT_SET" $! > /dev/null && renice -n 19 -p $! > /dev/null
        SIDE_PIDS+=($!)
        echo "collection: on ($COLLECT_CORES cores) -> $OUT/collection"
    else
        echo "collection: off (no COLLECT_PLAN file or no cores)"
    fi
    if [[ -n "${S3_POLICIES:-}" && -n "${S3_FLAGS:-}" && S3_CORES -gt 2 ]]; then
        mkdir -p "$OUT/s3_tests"
        SRC="$SRC" PY="$PY" POLICIES="$S3_POLICIES" POLICY_SOURCES="${S3_POLICY_SOURCES:?}" \
            SCRIPTS="${S3_SCRIPTS:?}" RUN_NAME="${S3_RUN_NAME:-s3_round4}" S3_OUT="$OUT/s3_tests" \
            WORKERS="$S3_CORES" SAFETY_S=1800 S3_FLAGS="$S3_FLAGS" \
            taskset -c "$S3_SET" nice -n 19 bash "$SRC/param/s3_tests.sbatch" \
            > "$OUT/s3_tests/s3_tests_${SLURM_JOB_ID}.log" 2>&1 &
        SIDE_PIDS+=($!)
        echo "S3 tests: on ($S3_CORES workers) -> $OUT/s3_tests"
    else
        echo "S3 tests: off (S3_POLICIES / S3_FLAGS unset or too few cores)"
    fi
    # Stop the side work 30 min before the walltime whatever it is doing.
    ( sleep $(( SIDE_END_S - $(date +%s) > 0 ? SIDE_END_S - $(date +%s) : 0 )); kill -TERM "${SIDE_PIDS[@]}" 2>/dev/null ) &
fi

if (( COLLECT_FIRST == 1 )); then
    # Side GPU work: the last 4 job cores (re-scoring) and the 4 before (S4 smoke), niced.
    RESCORE_SET=$(core_list $(( JOB_CORES - 4 )) 4)
    SMOKE_SET=$(core_list $(( JOB_CORES - 8 )) 4)
    OLD_ARGS=(--runs-per-gpu "${RUNS_PER_GPU:-6}" --gpu-memory-gb "${GPU_MEMORY_GB:-80}"
              --speed-probe "${SPEED_PROBE:-off}" --devices cuda:0,cuda:1
              --data-generation old --unmeasured-admission one_per_gpu --measure-after-updates 300)
    [[ "${OLD_DATA_C3:-0}" == 1 ]] && OLD_ARGS+=(--old-data-c3)
    [[ -n "${OLD_RUNS:-}" ]] && OLD_ARGS+=(--runs "$OLD_RUNS")
    [[ -n "${CONFIG_OVERRIDES:-}" ]] && OLD_ARGS+=(--config-overrides "$CONFIG_OVERRIDES")
    NEW_DEFAULT=(--runs-per-gpu "${RUNS_PER_GPU:-6}" --gpu-memory-gb "${GPU_MEMORY_GB:-80}"
                 --speed-probe "${SPEED_PROBE:-off}" --devices cuda:0,cuda:1)
    [[ -n "${CONFIG_OVERRIDES:-}" ]] && NEW_DEFAULT+=(--config-overrides "$CONFIG_OVERRIDES")
    to_json() { "$PY" -c 'import json, sys; print(json.dumps(sys.argv[1:]))' "$@"; }
    NEW_ARGS="${NEW_JOB_ARGS:-$(to_json "${NEW_DEFAULT[@]}")}"
    CHAIN=(--out "$OUT" --gait-family "$GAIT_FAMILY" --round4-values "$ROUND4_VALUES"
           --old-dirs ${ROUND3_DATA//,/ } --walltime-end-s "$END_S" --job-cores "$JOB_SET"
           --old-job-args "$(to_json "${OLD_ARGS[@]}")" --new-job-args "$NEW_ARGS"
           --source-split "$SPLIT" --rescore-pack "$PACK" --rescore-split "$SPLIT" --rescore-cores "$RESCORE_SET")
    [[ -n "${NEVER_HELDOUT:-}" ]] && CHAIN+=(--never-heldout $NEVER_HELDOUT)
    [[ -n "${ROUND3_LABEL_FIX:-}" ]] && CHAIN+=(--old-label-fix "$ROUND3_LABEL_FIX")
    if [[ -n "${RESCORE_RUNS:-}" ]]; then
        CHAIN+=(--rescore-runs $RESCORE_RUNS)
    else
        RESCORE_ROOT="${RESCORE_ROOT:-$PWD/robot_runs/s2_round3_20261129/job/runs}"
        CHAIN+=(--rescore-runs "$RESCORE_ROOT"/N{1,2,3,4}_s{0,1,2})
    fi
    [[ -n "${RESCORE_PRIOR:-}" ]] && CHAIN+=(--rescore-prior "$RESCORE_PRIOR")
    if [[ -n "${COLLECT_PLAN:-}" && -f "$COLLECT_PLAN" && COLLECT_CORES -gt 0 ]]; then
        CHAIN+=(--controlled-collection --collect-plan "$COLLECT_PLAN" --collect-cores "$COLLECT_SET"
                --collect-workers "$COLLECT_CORES")
    fi
    if [[ "${S4_SMOKE:-0}" == 1 ]]; then
        CHAIN+=(--s4-smoke-script "${S4_SMOKE_SCRIPT:-$SRC/param/s4_smoke_steps.sh}"
                --s4-smoke-cores "$SMOKE_SET"
                --s4-smoke-device "${S4_SMOKE_DEVICE:-cuda:1}")  # "all": both GPUs visible
    fi
    "$PY" -m deep.jobs.round4_chain "${CHAIN[@]}" &
    pid=$!
else
    taskset -c "$JOB_SET" "$PY" -m deep.jobs.round3 "${ARGS[@]}" &
    pid=$!
fi
trap 'echo "$(date +%T) signal: forwarding TERM"; kill -TERM "$pid" 2>/dev/null; stop_side' TERM USR1
while true; do
    wait "$pid"; rc=$?
    kill -0 "$pid" 2>/dev/null || break
done
echo "$(date +%T) round 4 exit $rc; stages: $OUT/stages.jsonl (chain: $OUT/chain.jsonl); summary: $OUT/report_job_summary.json"
exit "$rc"
