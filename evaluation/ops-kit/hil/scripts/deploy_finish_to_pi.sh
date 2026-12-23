#!/usr/bin/env bash
# Backup + copy HIL finish files to the Pi, then import-check and print hashes/versions.
# Usage: PI_HOST=xterra-pi-lan bash ops_kit/hil/scripts/deploy_finish_to_pi.sh
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"
HIL="$ROOT/ops_kit/hil"
HOST="${PI_HOST:-xterra-pi-lan}"
REMOTE_HIL="${REMOTE_HIL:-~/xterra/ops_kit/hil}"
STAMP="$(date +%Y%m%d_%H%M%S)"
FILES=(onboard.py wire.py pacing.py gates.py)

echo "[deploy] host=$HOST  remote=$REMOTE_HIL  stamp=$STAMP"
ssh -o ConnectTimeout=8 "$HOST" "mkdir -p $REMOTE_HIL/.bak_$STAMP && cd $REMOTE_HIL && for f in ${FILES[*]}; do
  if [ -f \"\$f\" ]; then cp -p \"\$f\" \".bak_$STAMP/\$f\"; echo backed_up \$f; fi
done"

for f in "${FILES[@]}"; do
  scp "$HIL/$f" "$HOST:$REMOTE_HIL/$f"
  echo "[deploy] copied $f"
done

ssh "$HOST" "bash -lc '
  set -e
  . ~/.xterra_env 2>/dev/null || true
  cd $REMOTE_HIL
  python -c \"import onboard; import gates; import pacing; import wire; print(\\\"import_ok\\\")\"
  python - <<\"PY\"
import hashlib, sys
from pathlib import Path
try:
    import torch
    tv = torch.__version__
except Exception as e:
    tv = f\"? ({e})\"
files = [\"onboard.py\", \"wire.py\", \"pacing.py\", \"gates.py\"]
print(f\"python {sys.version.split()[0]}  torch {tv}\")
for f in files:
    h = hashlib.sha256(Path(f).read_bytes()).hexdigest()[:16]
    print(f\"hash {f}={h}…\")
PY
'"

echo "[deploy] done. Restart onboard WITHOUT --inject-delay-ms for scored runs."
echo "[deploy] backups on Pi: $REMOTE_HIL/.bak_$STAMP/"
