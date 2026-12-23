#!/usr/bin/env bash
# Pack submit/code for a Kaggle dataset upload (unified slip train).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
OUT="${1:-$ROOT/../kaggle_unified_slip_code.zip}"
TMP="$(mktemp -d)"
STAGE="$TMP/xterra_unified_slip"
mkdir -p "$STAGE"

rsync -a \
  --exclude '__pycache__' \
  --exclude '*.pyc' \
  --exclude 'artifacts*' \
  --exclude 'mujoco_menagerie' \
  --exclude '.venv' \
  --exclude 'tb' \
  --exclude 'checkpoints' \
  "$ROOT/" "$STAGE/"

# Ensure notebook is included at pack root too (handy on Kaggle).
cp -f "$ROOT/train_kaggle_unified_slip.ipynb" "$STAGE/" 2>/dev/null || true

rm -f "$OUT"
( cd "$TMP" && zip -qr "$OUT" xterra_unified_slip )
rm -rf "$TMP"
echo "Wrote $OUT"
echo "Upload this zip as a Kaggle Dataset, then open train_kaggle_unified_slip.ipynb as a Kernel with that dataset + Internet on."
