#!/usr/bin/env bash
# One entry point for Isaac Sim runs on the vast.ai instance. Headless by default; you choose when to watch.
#
#   run_play.sh <mode> [policy.pt] [isaac_play.py args ...]
#
#   modes
#     headless   numbers only                      run_play.sh headless final.pt --case om_ramp25_vx+0
#     watch      live picture in the Mac browser   run_play.sh watch final.pt --cmd 6 0 0 --duration 40 --loop
#                (MJPEG on port 8081 over the SSH tunnel; works through any vast.ai port setup)
#     video      record an mp4                     run_play.sh video final.pt --case dash_full
#     stream     full Isaac Sim UI over WebRTC     run_play.sh stream final.pt --cmd 3 0 0 --loop
#                (needs ports 49100/tcp + 47998/udp reachable: see README "WebRTC")
#     suite      every flat/ramp case of the benchmark, headless, one JSON each + summary
#                CASES=quick|organiser|ps|dash|all run_play.sh suite final.pt
#
# policy defaults to ~/xterra/dark/submission/final.pt (deploy.yaml must sit next to it)
set -euo pipefail
[ -f "$HOME/.isaac_env" ] && . "$HOME/.isaac_env"
XT="${XT:-$HOME/xterra}"
MODE="${1:-help}"; shift || true
POL="$XT/dark/submission/final.pt"
if [ "${1:-}" != "" ] && [ "${1#--}" = "$1" ]; then POL="$1"; shift; fi
USD="$XT/usd/dhav1w.usd"
MJCF="$XT/dark/xterra_loco/mjlab/assets/dhav1w/xmls/dhav1w.xml"
STAMP="$(date +%m%d-%H%M%S)"
RUNS="$XT/isaac_runs"
mkdir -p "$RUNS"
cd "${ISAACLAB:-$HOME/IsaacLab}"
P=(./isaaclab.sh -p "$XT/ops_kit/isaac/isaac_play.py" --usd "$USD" --policy "$POL" --mjcf "$MJCF")

case "$MODE" in
  headless) "${P[@]}" --headless --out "$RUNS/run-$STAMP.json" "$@" ;;
  watch)    echo "[run_play] on the Mac: ssh -L 8081:localhost:8081 vast   then open http://localhost:8081"
            "${P[@]}" --headless --mjpeg-port 8081 --realtime "$@" ;;
  video)    "${P[@]}" --headless --video "$RUNS/video-$STAMP.mp4" --out "$RUNS/video-$STAMP.json" "$@"
            echo "[run_play] video: $RUNS/video-$STAMP.mp4  (Mac: bash mac_sync_vast.sh)" ;;
  stream)   echo "[run_play] connect the Isaac Sim WebRTC Streaming Client to this instance's public IP"
            PUBLIC_IP="${PUBLIC_IP:-$(curl -s ifconfig.me || true)}" "${P[@]}" --livestream 2 --realtime "$@" ;;
  suite)
    OUTD="$RUNS/suite-$(basename "$(dirname "$POL")")-$STAMP"; mkdir -p "$OUTD"
    names=$(python "$XT/ops_kit/bench/cases.py" --json | python -c "
import json,sys; sys.path.insert(0,'$XT/ops_kit/bench'); import cases as C
cs=C.select(json.load(sys.stdin),'${CASES:-organiser}')
print(' '.join(c['name'] for c in cs if c['scene'] in ('flat','ramp')))")
    for n in $names; do
      echo "[suite] $n"
      timeout 1800 "${P[@]}" --headless --case "$n" --out "$OUTD/$n.json" "$@" > "$OUTD/$n.log" 2>&1 || echo "  (exit $?)"
      grep -h '^\[isaac\] {' "$OUTD/$n.log" | tail -1 | cut -c1-220 || true
    done
    python "$XT/ops_kit/isaac/summarize_isaac.py" "$OUTD" | tee "$OUTD/SUMMARY.md" ;;
  *) sed -n '2,20p' "$0" ;;
esac
