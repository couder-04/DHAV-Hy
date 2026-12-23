#!/bin/bash
#SBATCH --job-name=pulsar_s0s
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --mem=0
#SBATCH --time=03:00:00
#SBATCH --output=/scratch/CLUSTER_USER/pulsar_cluster/runs/stage0/0s/job_%j.out
# Stage 0s: Sia's 1106 policy (as submitted on 12 Nov).
#  part 1: organisers' evaluator, one process per forward command, flat / uneven / stairs, payload 0 and 10 kg,
#          with the submitted contract ("asis") and with official wheel damping and wheel clip ("off").
#  part 2: farm_speed courses and dashes, 30 seeds, full stick 3.4 (our cap) and 6.0 (declared command range).
# The evaluator runs from a private copy (evsrc) so it writes its scene files there, not into the team folder.
set -u
R=/scratch/CLUSTER_USER/pulsar_cluster/runs
W=$R/stage0/0s
X=$HOME/TEAM/pulsar/tools
mkdir -p $W/evsrc $W/work $W/tmp
cp -rn $X/src/dark/scripts $X/src/dark/pulsar_loco $W/evsrc/
EV=$W/evsrc/scripts/eval_policy_dhav1w.py
export PATH="$X/envs/train/bin:$X/mamba/envs/tools/bin:$PATH" PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 MUJOCO_GL=glfw XFARM_GL=glfw \
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLBACKEND=Agg TMPDIR=$W/tmp
md5sum $EV $W/code/final.pt $W/code/deploy.yaml $W/code/deploy_off.yaml
: > $W/tasks.txt
for var in asis off; do for pay in 0 10; do for ter in flat uneven stairs; do
  for vx in 1 2 3 3.4 4 4.5 5 5.5 6; do echo "$var $pay $ter $vx" >> $W/tasks.txt; done
  echo "$var $pay $ter side" >> $W/tasks.txt
done; done; done
echo "asis 0 drop 3.4" >> $W/tasks.txt
run_one() {
  var=$1; pay=$2; ter=$3; vx=$4
  dep=$W/code/deploy.yaml; [ $var = off ] && dep=$W/code/deploy_off.yaml
  out=$W/ev/$var/pay$pay/$ter/vx$vx; mkdir -p $out; cd $W/work
  export DHAV_ASSETS_DIR=$W/evsrc/pulsar_loco/mjlab/assets/dhav1w
  for try in 1 2 3; do
    if [ $vx = side ]; then
      python $EV --policy $W/code/final.pt --deploy-cfg $dep --label sia --terrain $ter --payload-kg $pay \
        --axes lateral yaw --vy -0.5 0.5 --wz -0.5 0.5 --duration 8 --transient 2.5 --out $out > $out/log.txt 2>&1 && break
    else
      python $EV --policy $W/code/final.pt --deploy-cfg $dep --label sia --terrain $ter --payload-kg $pay \
        --axes forward --vx $vx --duration 8 --transient 2.5 --out $out > $out/log.txt 2>&1 && break
    fi
    sleep $((RANDOM % 5 + 1))
  done
  echo "ev $var pay$pay $ter $vx exit=$? try=$try $(date +%T)"
}
export -f run_one; export W EV
xargs -P $(( ${SLURM_CPUS_PER_TASK:-48} - 2 )) -L 1 bash -c 'run_one "$@"' _ < $W/tasks.txt
echo "part1 done $(date)"
export DHAV_ASSETS_DIR=$X/src/dark/pulsar_loco/mjlab/assets/dhav1w
SC=course_flat,course_grass,course_marble,course_bumps_5cm,course_bumps_10cm,dash_standing,dash_standing_payload
for cfg in "asis 3.4 deploy.yaml" "asis 6.0 deploy.yaml" "off 6.0 deploy_off.yaml"; do
  set -- $cfg; O=$W/farm/$1_vx$2; mkdir -p $O
  ( cd $W/code && python -m envsuite run --policy final.pt --deploy $3 --farm farm_speed --scenarios $SC --seed 0 --episodes 30 \
      --no-video --plots none --workers $(( ${SLURM_CPUS_PER_TASK:-48} - 2 )) --vx-max $2 --out $O/out > $O/run.log 2>&1 )
  echo "farm $1 vx$2 exit=$? $(date)"
  grep -E '^\[(course|dash)[a-z0-9_]*\] ' $O/run.log | cut -c1-160
done
echo "done $(date)"
