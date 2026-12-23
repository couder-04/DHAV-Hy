#!/usr/bin/env bash
# S2 job 1, full screen, ONE node: pack all collect folders, check the episode total, then the screen
# (10 networks x 3 seeds, 23,220 updates each = rules.json "updates"), 2 runs per A100.
# Runs from TEAM/pulsar/pulsar_runs; code = pulsar_deep at commit 6423590 (not edited here).
# The folder list is built inside the job: never pass a comma list through sbatch --export (it splits at commas).
# Resubmit with the same OUT_ROOT: a complete, verified pack is reused (the screen skips runs already DONE).
#SBATCH --job-name=pulsar_s2_full
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --partition=gpu
#SBATCH --reservation=iitp
#SBATCH --gres=gpu:2
#SBATCH --exclusive
#SBATCH --mem=0
#SBATCH --time=12:00:00
#SBATCH --signal=B:TERM@900
#SBATCH --output=%x_%j.out
set -uo pipefail
X=${PULSAR_SCRATCH}
export SRC=$X/pulsar_deep
export OUT_ROOT=$X/pulsar_runs/s2_full_20261126_r2
EXPECT_FOLDERS=16
EXPECT_MIN_EPISODES=30000

DATA=$(ls -d $X/pulsar_data/s2_32k/s2_collect_*_full | paste -sd,)
n_folders=$(tr ',' '\n' <<< "$DATA" | grep -c .)
echo "$(date +%T) folders: $n_folders"
if (( n_folders != EXPECT_FOLDERS )); then echo "expected $EXPECT_FOLDERS folders"; exit 1; fi

# 1. + 2. pack (CPU work, same node), unless a complete pack from an earlier attempt is there.
# Resume (lesson 7): the split step refuses to overwrite split.json, so a resubmit with the same
# OUT_ROOT used to fail here. A pack is reused only when its manifest passes the folder / episode
# check AND every mapped file matches its SHA-256 (pack.verify); otherwise the job stops, so a half
# pack is never overwritten or used.
MANIFEST=$OUT_ROOT/inputs/pack/manifest.json
pack_check() {
    "$SRC/.venv/bin/python" - "$MANIFEST" "$EXPECT_FOLDERS" "$EXPECT_MIN_EPISODES" <<'EOF2'
import json, sys
manifest = json.load(open(sys.argv[1]))
n_folders = len(manifest["folders"])
n_episodes = sum(count["episodes"] for count in manifest["counts"].values())
print("pack check: folders", n_folders, "episodes (all sets, test, excluded)", n_episodes,
      {name: count["episodes"] for name, count in manifest["counts"].items()})
sys.exit(0 if n_folders == int(sys.argv[2]) and n_episodes >= int(sys.argv[3]) else 1)
EOF2
}
pack_hashes_ok() {
    "$SRC/.venv/bin/python" -c "import sys; from deep.data import pack; pack.verify(sys.argv[1])" \
        "$OUT_ROOT/inputs/pack"
}
if [[ -f "$MANIFEST" && -f "$OUT_ROOT/inputs/split.json" ]]; then
    echo "$(date +%T) earlier pack found: checking it instead of packing again"
    pack_check || { echo "$(date +%T) earlier pack fails the count check: stop (inspect $OUT_ROOT/inputs)"; exit 1; }
    pack_hashes_ok || { echo "$(date +%T) earlier pack fails pack.verify: stop (inspect $OUT_ROOT/inputs)"; exit 1; }
    echo "$(date +%T) earlier pack complete and verified: pack step skipped"
elif [[ -e "$OUT_ROOT/inputs" ]]; then
    echo "$(date +%T) $OUT_ROOT/inputs exists without a complete pack: stop (inspect it, or use a new OUT_ROOT)"
    exit 1
else
    export DATA GAIT_FAMILY=$SRC/deep/data/gait_family.json OUT=$OUT_ROOT/inputs
    bash "$SRC/param/s2_pack.sbatch" || { echo "$(date +%T) pack failed"; exit 1; }
    # the pack must hold every folder and every episode (the 1-folder bug of job 812096)
    pack_check || exit 1
fi

# 3. full screen: this shell becomes the screen script, so the walltime TERM reaches its trap
export PACK=$OUT_ROOT/inputs/pack SPLIT=$OUT_ROOT/inputs/split.json OUT=$OUT_ROOT/screen
export SEEDS=3 UPDATES=23220 PER_DEVICE=2
exec bash "$SRC/param/s2_screen.sbatch"
