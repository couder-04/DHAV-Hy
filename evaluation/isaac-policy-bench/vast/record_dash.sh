#!/usr/bin/env bash
# Runs ON THE INSTANCE (from /workspace/isaac_eval): one recorded 100 m dash of one policy in one environment preset.
#   bash vast/record_dash.sh <policy folder name in assets/policies> <env preset> [ideal|nominal] [seed_offset] [record|norecord]
# Output: results/dash_<policy>_<env>_<profile>_s<seed>/ (metrics, step log, videos/). Gains, obs history, wheel limit and command range
# come from assets/policies/<policy>/robot.yaml (that policy's deploy.yaml). Each run has its own recording flag file, so runs can be parallel.
set -uo pipefail
cd "$(dirname "$0")/.."
export ACCEPT_EULA=Y PRIVACY_CONSENT=Y OMNI_KIT_ACCEPT_EULA=YES OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
POL="${1:?policy folder name}"; ENV="${2:?environment preset}"; PROFILE="${3:-ideal}"; SEED="${4:-0}"; REC="${5:-record}"
SCEN="${SCENARIO:-dash_100m}"; TAG="${PROFILE//[:=;|]/_}"          # SCENARIO=dash_100m_5ms for the 5 m/s dash
OUT="results/dash_${SCEN}_${POL}_${ENV}_${TAG}_s${SEED}"; FLAG="/workspace/rec_${SCEN}_${POL}_${ENV}_${TAG}_${SEED}.flag"
mkdir -p results/logs; rm -rf "$OUT"; rm -f "$FLAG"
[ -f "assets/usd/field_${ENV}.usd" ] || /isaac-sim/python.sh scripts/build_field.py --env "$ENV" --no-mdl > "results/logs/build_${ENV}.log" 2>&1
[ "$REC" = record ] && echo "120 chase" > "$FLAG"
S=$(date +%s)
/isaac-sim/python.sh scripts/run_policy.py --backend isaac --policy-dir "assets/policies/${POL}" --scenarios "$SCEN" --profiles "$PROFILE" --seeds 1 --first-seed "$SEED" \
    --env "$ENV" --quality preview --flag-file "$FLAG" --out "$OUT" > "results/logs/dash_${SCEN}_${POL}_${ENV}_${TAG}_s${SEED}.log" 2>&1
echo "DONE exit=$? $(( $(date +%s) - S )) s  out=$OUT" > "results/logs/dash_${SCEN}_${POL}_${ENV}_${TAG}_s${SEED}.status"
