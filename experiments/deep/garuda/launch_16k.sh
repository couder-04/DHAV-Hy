#!/bin/bash
# 16k Stage 2 collect on garuda (24 Nov plan). Only qsub here: run it on the login node yourself; work runs on the nodes.
#   bash pulsar_design/garuda/launch_16k.sh canary   # 4 x 400 episodes, one job per node (~20 min)
#   bash pulsar_design/garuda/launch_16k.sh main     # 8 x 1800 episodes, 4 run at a time (~2 x 90 min)
# Speed basis: 21 episodes/min per 28-core node with the full settings (smoke 5378). 1800 episodes ~ 86 min, inside
# the 4 h walltime with 2.8x margin; parts are saved every 8 episodes, so a killed job keeps what it finished.
# Seeds: one distinct SEED per job (canary 81000-81003, main 82000-82007); validate.py rejects duplicate worlds.
# After each wave (inside the container):
#   export PYTHONPATH=/work/pulsar_design
#   /work/venv312/bin/python -m deep.data.validate /work/runs/s2_collect_<job>_full ...
set -euo pipefail
cd "${PULSAR_ROOT:-$HOME/pulsar_interIIT}"
PBS=pulsar_design/garuda/udocker_collect.pbs
case "${1:-}" in
    canary) for i in 0 1 2 3; do
                qsub -N s2_can$i -r n -l select=1:ncpus=28:mem=100gb:host=node$((i + 1)) -l walltime=01:00:00 \
                     -v ARM=full,EPISODES=400,SEED=$((81000 + i)) $PBS
            done ;;
    main)   for i in 0 1 2 3 4 5 6 7; do
                qsub -N s2_main$i -r n -l select=1:ncpus=28:mem=100gb -l walltime=04:00:00 \
                     -v ARM=full,EPISODES=1800,SEED=$((82000 + i)) $PBS
            done ;;
    *)      echo "usage: launch_16k.sh canary|main"; exit 1 ;;
esac
qstat -a | tail -10
