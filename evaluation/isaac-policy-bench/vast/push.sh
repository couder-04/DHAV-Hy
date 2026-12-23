#!/usr/bin/env bash
# Uploads the project to /workspace/isaac_eval on the instance. Usage: SSH_HOST=1.2.3.4 SSH_PORT=1234 vast/push.sh   (or INSTANCE_ID=123 with VAST_API_KEY set)
source "$(dirname "$0")/_common.sh"
resolve_ssh
ssh -p "$SSH_PORT" -o StrictHostKeyChecking=accept-new "root@$SSH_HOST" "mkdir -p /workspace/isaac_eval"
rsync -az --info=progress2 --delete --exclude 'results/*' --exclude '.venv' --exclude '__pycache__' --exclude '.pytest_cache' \
      --exclude 'vast/.offers.json' --exclude 'assets/usd' --exclude 'assets/textures' \
      -e "ssh -p $SSH_PORT -o StrictHostKeyChecking=accept-new" "$ROOT/" "root@$SSH_HOST:/workspace/isaac_eval/"
echo "uploaded. Next on the instance:  ssh -p $SSH_PORT root@$SSH_HOST   then   cd /workspace/isaac_eval && bash vast/on_instance_setup.sh"
