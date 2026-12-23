#!/usr/bin/env bash
# Run ON THE MAC each time you rent a new instance: points the "vast" SSH shortcut at it.
#   bash mac_vast_ssh.sh <ip> <port>        (both from the instance card's Connect / "Direct ssh connect" line,
#                                            e.g. "ssh -p 41234 root@203.0.113.7" -> 203.0.113.7 41234)
# Creates ~/.ssh/vast_key once (no passphrase) and prints the public key to paste into vast.ai -> Account -> Keys.
set -euo pipefail
IP="${1:?usage: $0 <ip> <port>}"; PORT="${2:?usage: $0 <ip> <port>}"
KEY="$HOME/.ssh/vast_key"
CFG="$HOME/.ssh/config"
mkdir -p "$HOME/.ssh" && chmod 700 "$HOME/.ssh"
if [ ! -f "$KEY" ]; then
  ssh-keygen -t ed25519 -f "$KEY" -N "" -C "vast $(whoami)@$(hostname -s)"
  echo "[vast] new key. Paste this ONE line into vast.ai -> Account -> Keys (it is already on your clipboard):"
  cat "$KEY.pub"; pbcopy < "$KEY.pub" 2>/dev/null || true
  echo "[vast] keys added after an instance started only reach NEW instances: add the key before renting."
fi
touch "$CFG"; chmod 600 "$CFG"
# drop an old "Host vast" block, then append the new one
awk 'BEGIN{skip=0} /^Host vast$/{skip=1; next} /^Host /{skip=0} !skip' "$CFG" > "$CFG.tmp" && mv "$CFG.tmp" "$CFG"
cat >> "$CFG" <<EOF
Host vast
    HostName $IP
    Port $PORT
    User root
    IdentityFile $KEY
    IdentitiesOnly yes
    ServerAliveInterval 30
    ServerAliveCountMax 6
    StrictHostKeyChecking accept-new
    UserKnownHostsFile ~/.ssh/known_hosts_vast
    # live views: 8081 = Isaac follow-camera stream (run_play.sh watch), 8080 = MuJoCo viewer (pi_live.py),
    # 6006 = TensorBoard
    LocalForward 8081 localhost:8081
    LocalForward 8080 localhost:8080
    LocalForward 6006 localhost:6006
EOF
echo "[vast] ~/.ssh/config -> Host vast = root@$IP:$PORT"
ssh -o BatchMode=yes -o ConnectTimeout=15 vast 'echo "[vast] connected: $(hostname)"; nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader' \
  || echo "[vast] not reachable yet (instance still starting, or the key was added after it started)"
