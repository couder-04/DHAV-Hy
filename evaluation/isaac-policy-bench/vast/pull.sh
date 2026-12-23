#!/usr/bin/env bash
# Downloads results/ from the instance to ./results/. Run this BEFORE destroying the instance.
# Usage: SSH_HOST=1.2.3.4 SSH_PORT=1234 vast/pull.sh   (or INSTANCE_ID=123 with VAST_API_KEY set)
source "$(dirname "$0")/_common.sh"
resolve_ssh
mkdir -p "$ROOT/results"
rsync -az --info=progress2 -e "ssh -p $SSH_PORT -o StrictHostKeyChecking=accept-new" "root@$SSH_HOST:/workspace/isaac_eval/results/" "$ROOT/results/"
echo "results are in $ROOT/results. Check them, then destroy the instance from the Vast console or vast/destroy.sh"
