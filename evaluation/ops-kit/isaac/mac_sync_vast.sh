#!/usr/bin/env bash
# Run ON THE MAC: bring Isaac results (JSON, summaries, mp4 videos) and any MuJoCo benchmark runs back from the
# instance into ops_kit/isaac/results/<date>/. Do this BEFORE destroying an instance: destroy deletes its disk.
set -euo pipefail
HOST="${VAST_HOST:-vast}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DST="$HERE/results/$(date +%Y%m%d)"
mkdir -p "$DST"
rsync -az "$HOST:xterra/isaac_runs/" "$DST/isaac_runs/" || true
rsync -az "$HOST:xterra/runs/" "$DST/mujoco_runs/" 2>/dev/null || true
echo "[sync] -> $DST"
find "$DST" -name "*.mp4" | head -20
