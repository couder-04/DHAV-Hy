#!/usr/bin/env bash
# Run ON THE THIRD RASPBERRY PI. Starts the brain: onboard.py, one torch thread, the onboard load model on,
# listening for sensors on :47010 and sending targets to the laptop on :47031.
#
# Install this folder as ~/xterra/rpi3 (from the laptop):
#     scp -r laneC/pi <user>@<pi>:~/xterra/rpi3
# It does NOT replace the usual payload. The Pi still needs ~/xterra from ops_kit/rpi4/push_to_pi.sh:
#     PI_HOST=<pi> bash ops_kit/rpi4/push_to_pi.sh policies/<name>/final.pt
#
#   bash ~/xterra/rpi3/START_BRAIN.sh policies/<name>/final.pt     # start, and wait until it is listening
#   bash ~/xterra/rpi3/START_BRAIN.sh status                       # is a brain running?
#   bash ~/xterra/rpi3/START_BRAIN.sh stop                         # stop it
#
# One thread is not a tuning choice: the torch 2.15.0+cu132 wheel SIGILLs at two threads on a Pi 4, and the
# robot's own board runs one. The spare cores are for the kernel and --load-sim hw, never a second policy.
set -euo pipefail

XT="${XT:-$HOME/xterra}"
SENSOR_PORT="${SENSOR_PORT:-47010}"     # this board listens here
TARGET_PORT="${TARGET_PORT:-47031}"     # the laptop listens there (lane C's port; A is 47011, B is 47021)
LOG="${LOG:-$XT/onboard_lane_C.log}"
WAIT_S="${WAIT_S:-90}"                  # a Pi 4 needs a while to import torch and load the policy

cmd="${1:-}"
case "$cmd" in
  stop)
    pkill -f '[o]nboard.py' 2>/dev/null || true
    echo "[pi] onboard stopped on $(hostname)"; exit 0;;
  status)
    if pgrep -f '[o]nboard.py' >/dev/null; then
      echo "[pi] brain running on $(hostname): $(pgrep -f '[o]nboard.py' | tr '\n' ' ')"
      tail -2 "$LOG" 2>/dev/null || true
    else
      echo "[pi] no brain running on $(hostname)"; exit 1
    fi; exit 0;;
  "") echo "usage: bash START_BRAIN.sh <policy-path-under-~/xterra> | status | stop" >&2; exit 2;;
esac

POL="$cmd"
case "$POL" in /*) ;; *) POL="$XT/$POL";; esac
[ -f "$POL" ] || { echo "[pi] no policy at $POL — run push_to_pi.sh from the laptop first" >&2; exit 2; }
[ -f "$XT/ops_kit/hil/onboard.py" ] || { echo "[pi] no $XT/ops_kit/hil — run push_to_pi.sh first" >&2; exit 2; }

# shellcheck disable=SC1090
[ -f "$HOME/.xterra_env" ] && . "$HOME/.xterra_env"
sudo systemctl stop xterra-live 2>/dev/null || true     # the live service would hold the same ports
pkill -f '[o]nboard.py' 2>/dev/null || true
sleep 1

cd "$XT"
nohup python ops_kit/hil/onboard.py --policy "$POL" --listen 0.0.0.0 \
  --threads 1 --cpu 3 --js none --load-sim hw \
  --sensor-port "$SENSOR_PORT" --target-port "$TARGET_PORT" > "$LOG" 2>&1 < /dev/null &
echo "$!" > "$XT/.onboard_lane_C.pid"

k=0
while [ "$k" -lt "$WAIT_S" ] && ! grep -q listening "$LOG" 2>/dev/null && pgrep -f '[o]nboard.py' >/dev/null; do
  sleep 1; k=$((k + 1))
done
if grep -m1 listening "$LOG" 2>/dev/null; then
  echo "[pi] brain up after ${k}s on $(hostname): sensors :$SENSOR_PORT, targets :$TARGET_PORT"
  echo "[pi] now, on the laptop:  POLICY=<policy> PI=$(hostname -I 2>/dev/null | awk '{print $1}') bash laneC/preflight.sh"
else
  echo "[pi] the brain did not come up in ${k}s. Last lines of $LOG:" >&2
  tail -20 "$LOG" >&2 || true
  exit 2
fi
