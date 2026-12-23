#!/usr/bin/env bash
# Run ON THE MAC once: SSH key + ~/.ssh/config entry "xterra-pi" + copy the key to the Pi.
#
#   bash mac_setup_pi.sh <pi-address> [pi-user]
#     pi-address: the Pi's IP (e.g. 192.168.1.42) or <hostname>.local
#     pi-user:    the user you set in Raspberry Pi Imager (Ubuntu Server's default is "ubuntu")
#
# Afterwards:  ssh xterra-pi            (no password)
#              ssh -L 8080:localhost:8080 xterra-pi    (live viewer tunnel)
set -euo pipefail
ADDR="${1:?usage: $0 <pi-address> [pi-user]}"
USER_PI="${2:-ubuntu}"
KEY="$HOME/.ssh/xterra_pi"
mkdir -p "$HOME/.ssh" && chmod 700 "$HOME/.ssh"

if [ ! -f "$KEY" ]; then
  ssh-keygen -t ed25519 -f "$KEY" -N "" -C "xterra-pi $(whoami)@$(hostname -s)"
fi

if ! grep -q "^Host xterra-pi$" "$HOME/.ssh/config" 2>/dev/null; then
  cat >> "$HOME/.ssh/config" <<EOF

Host xterra-pi
    HostName $ADDR
    User $USER_PI
    IdentityFile $KEY
    IdentitiesOnly yes
    ServerAliveInterval 30
    ServerAliveCountMax 4
    # the live viewer: open http://localhost:8080 on the Mac while this session is open
    LocalForward 8080 localhost:8080
EOF
  chmod 600 "$HOME/.ssh/config"
  echo "[mac] added 'Host xterra-pi' to ~/.ssh/config"
else
  echo "[mac] ~/.ssh/config already has 'Host xterra-pi' (edit HostName there if the Pi's address changed)"
fi

echo "[mac] copying the public key: type the Pi user's password ONE last time when asked"
ssh-copy-id -i "$KEY.pub" -o IdentitiesOnly=yes "$USER_PI@$ADDR"
ssh -o BatchMode=yes xterra-pi 'echo "[pi] key login works: $(hostname), $(uname -m), $(. /etc/os-release; echo $PRETTY_NAME)"'
echo "[mac] next: bash $(dirname "$0")/push_to_pi.sh"
