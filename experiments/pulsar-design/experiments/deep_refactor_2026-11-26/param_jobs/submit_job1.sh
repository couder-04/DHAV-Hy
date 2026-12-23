# Runs ON param_iuac login node: only sbatch submissions (no compute here). Everything inside TEAM/pulsar.
set -euo pipefail
X=${PULSAR_SCRATCH}
SRC=$X/pulsar_deep
OUT=$X/pulsar_runs/s2_job1_20261126
if [ -e "$OUT" ]; then echo "refusing: $OUT exists"; exit 1; fi
mkdir -p "$OUT"
cd "$OUT"
DATA=$(ls -d $X/pulsar_data/s2_32k/s2_collect_*_full | paste -sd,)
echo "folders: $(echo "$DATA" | tr ',' '\n' | wc -l)"
PACK_JOB=$(sbatch --parsable -p gpu --gres=gpu:2 -t 01:00:00 -J pulsar_s2_pack \
  --export=ALL,SRC=$SRC,DATA=$DATA,GAIT_FAMILY=$SRC/deep/data/gait_family.json,OUT=$OUT/inputs \
  $SRC/param/s2_pack.sbatch)
echo "pack job: $PACK_JOB"
SCREEN_JOB=$(sbatch --parsable --dependency=afterok:$PACK_JOB -t 03:00:00 -J pulsar_s2_smoke \
  --export=ALL,SRC=$SRC,PACK=$OUT/inputs/pack,SPLIT=$OUT/inputs/split.json,OUT=$OUT/smoke,SEEDS=1,UPDATES=300 \
  $SRC/param/s2_screen.sbatch)
echo "smoke screen job: $SCREEN_JOB (runs after $PACK_JOB succeeds)"
squeue -u CLUSTER_USER -n pulsar_s2_pack,pulsar_s2_smoke -o "%.10i %.16j %.8T %.10l %.20S %R"
