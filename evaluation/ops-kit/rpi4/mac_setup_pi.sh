#!/usr/bin/env bash
# Run ON THE MAC once per board: SSH key + ~/.ssh/config entry + copy the key to the Pi.
#
#   bash mac_setup_pi.sh <pi-address> [pi-user] [host-alias]
#     pi-address: the Pi's IP (e.g. 192.168.1.42) or <hostname>.local
#     pi-user:    the user you set in Raspberry Pi Imager (Ubuntu Server's default is "ubuntu")
#     host-alias: the ~/.ssh/config name (default xterra-pi). The HIL farm wants xterra-pi-a, xterra-pi-b, ...:
#                   bash mac_setup_pi.sh 192.168.2.12 ubuntu xterra-pi-a
#                   bash mac_setup_pi.sh 192.168.2.13 ubuntu xterra-pi-b
#
# Afterwards:  ssh <host-alias>         (no password)
#              ssh -L 8080:localhost:8080 xterra-pi    (live viewer tunnel)
set -euo pipefail
ADDR="${1:?usage: $0 <pi-address> [pi-user]}"
USER_PI="${2:-ubuntu}"
ALIAS="${3:-xterra-pi}"
KEY="$HOME/.ssh/xterra_pi"
mkdir -p "$HOME/.ssh" && chmod 700 "$HOME/.ssh"

if [ ! -f "$KEY" ]; then
  ssh-keygen -t ed25519 -f "$KEY" -N "" -C "xterra-pi $(whoami)@$(hostname -s)"
fi

# the live viewer tunnel only on the single-board alias: farm lanes hold ssh sessions to several boards at once,
# and a second LocalForward 8080 would fail to bind
FWD=""
[ "$ALIAS" = "xterra-pi" ] && FWD=$'\n    # the live viewer: open http://localhost:8080 on the Mac while this session is open\n    LocalForward 8080 localhost:8080'
if ! grep -q "^Host $ALIAS$" "$HOME/.ssh/config" 2>/dev/null; then
  cat >> "$HOME/.ssh/config" <<EOF

Host $ALIAS
    HostName $ADDR
    User $USER_PI
    IdentityFile $KEY
    IdentitiesOnly yes
    ServerAliveInterval 30
    ServerAliveCountMax 4$FWD
EOF
  chmod 600 "$HOME/.ssh/config"
  echo "[mac] added 'Host $ALIAS' to ~/.ssh/config"
else
  echo "[mac] ~/.ssh/config already has 'Host $ALIAS' (edit HostName there if the Pi's address changed)"
fi

echo "[mac] copying the public key: type the Pi user's password ONE last time when asked"
ssh-copy-id -i "$KEY.pub" -o IdentitiesOnly=yes "$USER_PI@$ADDR"
ssh -o BatchMode=yes "$ALIAS" 'echo "[pi] key login works: $(hostname), $(uname -m), $(. /etc/os-release; echo $PRETTY_NAME)"'
echo "[mac] next: PI_HOST=$ALIAS bash $(dirname "$0")/push_to_pi.sh"
