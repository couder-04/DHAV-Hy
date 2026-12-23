#!/usr/bin/env bash
# Build the S2 screen inputs on one param_iuac CPU node.
#   SRC=/path/to/deep DATA=/path/to/collect1,/path/to/collect2 GAIT_FAMILY=/path/to/gait_family.json \
#     OUT=/path/to/job sbatch /path/to/deep/param/s2_pack.sbatch
# Account: param_iuac uses its default account nsmext.
# Python: PY defaults to $SRC/.venv/bin/python. Use an environment whose Python runs on compute nodes.
# Submit from a scratch job directory so the Slurm log lands there.
#SBATCH --job-name=pulsar_s2_pack
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --partition=cpu
#SBATCH --exclusive
#SBATCH --mem=0
#SBATCH --exclude=rpcn460
#SBATCH --time=04:00:00
#SBATCH --output=%x_%j.out
set -uo pipefail
: "${SRC:?}" "${DATA:?}" "${GAIT_FAMILY:?}" "${OUT:?}"
SRC="$(cd "$SRC" && pwd)" || exit 1
PY="${PY:-$SRC/.venv/bin/python}"
cd "$SRC" || exit 1
mkdir -p "$OUT" || exit 1
OUT="$(cd "$OUT" && pwd)" || exit 1
export GAIT_FAMILY PYTHONPATH="$SRC${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}" MKL_NUM_THREADS="${MKL_NUM_THREADS:-4}"
echo "$(date +%T) node $(hostname), cores $(nproc), job $SLURM_JOB_ID, out $OUT"
"$PY" -c "import sys, numpy, scipy; from deep.data import cleaning, pack, split; print(sys.version.split()[0], 'numpy', numpy.__version__, 'scipy', scipy.__version__)" || { echo "$(date +%T) python env check failed"; exit 1; }

echo "$(date +%T) split"
"$PY" -m deep.data.split --dirs "$DATA" --out "$OUT/split.json" || exit 1
echo "$(date +%T) clean"
"$PY" -m deep.data.clean --dirs "$DATA" --split "$OUT/split.json" --out "$OUT/checks.json" || exit 1
echo "$(date +%T) pack"
"$PY" -m deep.data.pack --dirs "$DATA" --split "$OUT/split.json" --out "$OUT/pack" || exit 1
echo "$(date +%T) pack ready for s2_screen.sbatch"
printf 'PACK=%q\nSPLIT=%q\n' "$OUT/pack" "$OUT/split.json"
