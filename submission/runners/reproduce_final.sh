#!/usr/bin/env bash
# Rebuilds final.pt (BT2_20_R6_CBF_WIN35_WTX) from the packaged expert checkpoints
# and supervisor settings, then checks the rebuild against the shipped final.pt
# (network weights, every supervisor setting, and actions on a test stream).
# Run from the repository root with torch 2.x, numpy and pyyaml installed.
set -euo pipefail
OUT=${OUT:-rebuilt}
PYTHON=${PYTHON:-python3}
"$PYTHON" runners/export_neon_v5.py \
  --src checkpoints/composite_source/V5_MID100_WTX_final.pt \
  --deploy checkpoints/composite_source/V5_MID100_WTX_deploy.yaml \
  --mid_ckpt checkpoints/lineage/wsA_ULTRA_MID_BT2_model_20.pt \
  --high_ckpt checkpoints/lineage/wsD_ULTRA_HIGH_BT2_model_20.pt \
  --out "$OUT" --wtx \
  --set $(grep -v '^#' configs/supervisor_settings.txt | xargs)
"$PYTHON" runners/verify_rebuild.py final.pt "$OUT/final.pt"
# The packaged builder adds five settings that are switched off (0.0); ignore only those.
INERT='^    (rc_damp_high|rc_fold_lim|sc_hi38|sc_raw_dq|tau_p50_dwell): 0\.0$'
diff deploy.yaml <(grep -v -E "$INERT" "$OUT/deploy.yaml") && echo "deploy.yaml identical"
