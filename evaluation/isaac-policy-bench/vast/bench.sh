#!/usr/bin/env bash
# Runs ON THE INSTANCE (from /workspace/isaac_eval). Isaac Sim benchmark of one policy; see docs/BENCHMARK.md.
#   bash vast/bench.sh <policy.pt> <name> [extra bench.py args, e.g. --plan  or  --stages realistic  or  --sweep-keys action_delay_ms,strength]
# Runs the simulator stages (intake, realistic, attribution, sweep). The hardware/self-contact analysis needs MuJoCo (not in Isaac's
# Python): after `vast/pull.sh`, run on the laptop:  python scripts/bench.py --policy P --name N --backend isaac --stages hardware,report
set -uo pipefail
cd "$(dirname "$0")/.."
export ACCEPT_EULA=Y PRIVACY_CONSENT=Y OMNI_KIT_ACCEPT_EULA=YES
POLICY="${1:?policy .pt file}"; NAME="${2:?short name for the results folder}"; shift 2
mkdir -p results/logs
for ENV in $(/isaac-sim/python.sh -c "import yaml;print(' '.join(yaml.safe_load(open('configs/bench.yaml'))['environments']))" 2>/dev/null | tail -1); do
  [ -f "assets/usd/field_${ENV}.usd" ] || /isaac-sim/python.sh scripts/build_field.py --env "$ENV" --no-mdl > "results/logs/build_${ENV}.log" 2>&1
done
/isaac-sim/python.sh scripts/bench.py --policy "$POLICY" --name "$NAME" --backend isaac --stages intake,realistic,attribution,sweep "$@" 2>&1 | tee "results/logs/bench_${NAME}.log"
echo "bench exit=${PIPESTATUS[0]}"
