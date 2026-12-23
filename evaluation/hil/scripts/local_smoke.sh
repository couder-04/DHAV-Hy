#!/usr/bin/env bash
# One loopback case on this machine: brain and body both on 127.0.0.1.
# This checks that the policy loads and hold_5 runs. It is not a Pi latency measurement.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
# shellcheck disable=SC1091
source "$ROOT/env.sh"
PY="${PY:-python}"
POLICY="${POLICY:-$ROOT/policies/dhav_hy_rarl/MODEL_A/final.pt}"
SP="${SENSOR_PORT:-47010}"
TP="${TARGET_PORT:-47011}"

"$PY" ops_kit/hil/onboard.py --policy "$POLICY" --listen 127.0.0.1 \
  --sensor-port "$SP" --target-port "$TP" --js none --log '' --duration 180 &
OPID=$!
cleanup() { kill "$OPID" 2>/dev/null || true; wait "$OPID" 2>/dev/null || true; }
trap cleanup EXIT
# TorchScript warmup is inside onboard.py; give it a moment before the body dials in.
sleep 8
"$PY" ops_kit/hil/hil.py run --policy "$POLICY" --case hold_5 --profile off \
  --pi 127.0.0.1 --sensor-port "$SP" --target-port "$TP"
