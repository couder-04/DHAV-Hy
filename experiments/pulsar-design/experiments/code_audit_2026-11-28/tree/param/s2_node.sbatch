#!/usr/bin/env bash
# S2 job 1 on ONE param_iuac GPU node (contract E, graph v2): both A100s, all CPU cores, everything in one job.
# The dependency scheduler runs every task of graph v2; the GPU work shares one queue over both cards.
#   cd "$SRC"
#   sbatch [-A <account>] --export=ALL,SRC=<code root>,DATA=<pack dir or dir1,dir2,...>,SPLIT=<split.json>,OUT=<job dir> param/s2_node.sbatch
# DATA holds commas, so export it in the shell first (sbatch --export splits on commas): export DATA=dir1,dir2,...
# Account: param_iuac (CLUSTER_USER) uses its default account nsmext (-A iitp is invalid there); own PARAM uses -A iitp.
# Resume: submit again with the same OUT; finished tasks are skipped (tasks/<key>/DONE.json), runs resume from checkpoint.
# Python: PY (default $SRC/.venv/bin/python). A uv Python under /home did not start on compute nodes (20 Nov): use an
# env whose Python lives in /scratch, and test it in a 1-minute job first.
#SBATCH --job-name=pulsar_s2_job1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --partition=gpu
#SBATCH --gres=gpu:2
# --exclusive: the whole node, all CPU cores (the job reads its affinity at P0)
#SBATCH --exclusive
# --mem=0: PARAM nodes register no memory size, never pass --mem=<size>
#SBATCH --mem=0
#SBATCH --time=06:00:00
# walltime trap: TERM to this script 15 min before the end
#SBATCH --signal=B:TERM@900
#SBATCH --output=%x_%j.out
set -uo pipefail
: "${SRC:?}" "${DATA:?}" "${OUT:?}"
SRC="$(cd "$SRC" && pwd)" || exit 1                 # absolute, so paths survive cd
PY="${PY:-$SRC/.venv/bin/python}"
RULES="${RULES:-$SRC/deep/training/job/rules.json}"
PROCS_PER_GPU="${PROCS_PER_GPU:-1}"
mkdir -p "$OUT" || exit 1
cd "$SRC" || exit 1
export PYTHONPATH="$SRC${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}" MKL_NUM_THREADS="${MKL_NUM_THREADS:-4}"
echo "$(date +%T) node $(hostname), cores $(nproc), job $SLURM_JOB_ID, out $OUT"
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader || echo "no nvidia-smi"
"$PY" -c "import os, sys, torch; print(sys.version.split()[0], torch.__version__, 'cuda', torch.cuda.device_count(), 'affinity', len(os.sched_getaffinity(0)))" || { echo "python env check failed"; exit 1; }

# NVIDIA MPS when more than one worker process per card (PK measures streams vs MPS; default 1 process, CUDA streams)
if (( PROCS_PER_GPU > 1 )) && command -v nvidia-cuda-mps-control >/dev/null; then
    export CUDA_MPS_PIPE_DIRECTORY="/tmp/mps_pipe_${SLURM_JOB_ID}" CUDA_MPS_LOG_DIRECTORY="/tmp/mps_log_${SLURM_JOB_ID}"
    mkdir -p "$CUDA_MPS_PIPE_DIRECTORY" "$CUDA_MPS_LOG_DIRECTORY"
    if nvidia-cuda-mps-control -d; then
        trap_mps='echo quit | nvidia-cuda-mps-control'
    else
        unset CUDA_MPS_PIPE_DIRECTORY CUDA_MPS_LOG_DIRECTORY; PROCS_PER_GPU=1
    fi
fi

ARGS=(--rules "$RULES" --data "$DATA" --out "$OUT" --gpus 0,1 --procs-per-gpu "$PROCS_PER_GPU")
[[ -n "${SPLIT:-}" ]] && ARGS+=(--split "$SPLIT")
"$PY" -m deep.training.job.run "${ARGS[@]}" &
pid=$!
# the walltime trap: forward TERM (and USR1) to the scheduler; it stops starting tasks and writes the partial report
trap 'echo "$(date +%T) signal: forwarding TERM to the scheduler"; kill -TERM "$pid" 2>/dev/null' TERM USR1
rc=0
while kill -0 "$pid" 2>/dev/null; do
    wait "$pid"; rc=$?                    # wait returns early when a trapped signal arrives: loop until it ends
done
[[ -n "${trap_mps:-}" ]] && eval "$trap_mps"
echo "$(date +%T) deep.training.job.run exit $rc (0 done, 1 done with an ALL stop, 2 stopped by the signal); report: $OUT/report/report.html"
exit "$rc"
