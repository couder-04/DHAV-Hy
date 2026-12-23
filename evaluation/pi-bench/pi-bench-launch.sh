#!/bin/bash
# Runs the policy_pi_bench2 timing kit on the Pi from Terminal.app.
# The Pi has no route to the internet, and sudo needs a password, so:
#   - torch/numpy are installed from wheels copied off this Mac
#   - xterra-live is frozen with SIGSTOP (same user) and resumed afterward
set -u
KIT="$(cd "$(dirname "$0")" && pwd)"
mkdir -p "$KIT/logs"
LOG="$KIT/logs/pi-bench-run.log"
exec > >(tee "$LOG") 2>&1

echo "== $(date) scp bench =="
scp -o BatchMode=yes -r \
  "$KIT" \
  xterra-pi-lan:policy_pi_bench2

echo "== $(date) scp wheels =="
scp -o BatchMode=yes -r /tmp/pi_wheels xterra-pi-lan:

echo "== $(date) remote bench =="
ssh -o BatchMode=yes -o ServerAliveInterval=30 xterra-pi-lan 'bash -s' << 'EOF'
set -u
echo "== freeze viewer =="
pid=$(pgrep -f 'ops_kit/rpi4/pi_live.py' | head -1 || true)
if [ -n "${pid}" ]; then
  echo "$pid" > /tmp/xterra_live_pid
  kill -STOP "$pid"
  echo "stopped $pid"
  ps -o pid,stat,cmd -p "$pid" || true
else
  echo "viewer not running"
  rm -f /tmp/xterra_live_pid
fi
resume() {
  if [ -f /tmp/xterra_live_pid ]; then
    kill -CONT "$(cat /tmp/xterra_live_pid)" && echo "resumed viewer $(cat /tmp/xterra_live_pid)" || echo "resume_failed"
  fi
}
trap resume EXIT

echo "== venv (offline wheels) =="
cd ~/policy_pi_bench2
python3 -m venv .venv
.venv/bin/python -m pip install --no-index --find-links ~/pi_wheels "torch==2.15.0" numpy
.venv/bin/python -c "import torch, numpy; print('torch', torch.__version__, 'numpy', numpy.__version__)"

echo "== bench =="
bash run.sh
echo "== pack =="
python3 -m zipfile -c results.zip results
ls -lh results.zip
echo ALL_DONE
EOF

echo "== $(date) fetch results =="
mkdir -p "$KIT/results_from_pi"
scp -o BatchMode=yes -r xterra-pi-lan:policy_pi_bench2/results \
  xterra-pi-lan:policy_pi_bench2/results.zip \
  "$KIT/results_from_pi/"
echo MAC_DONE
