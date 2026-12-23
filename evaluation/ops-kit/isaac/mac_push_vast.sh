#!/usr/bin/env bash
# Run ON THE MAC. Copies what the vast.ai instance needs (~45 MB) to ~/xterra there.
#   bash mac_push_vast.sh                    # sim2sim, robot model + URDF + meshes, submission, ops_kit
#   bash mac_push_vast.sh extra/final.pt ... # also extra policies (with their deploy.yaml) to ~/xterra/policies/<dir>/
# Uses the "vast" entry of ~/.ssh/config (README step 4). Re-run after every new instance: instances are disposable.
set -euo pipefail
HOST="${VAST_HOST:-vast}"
XT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
D="$XT/dark"
RS=(rsync -az --exclude __pycache__ --exclude .DS_Store --exclude '*.pyc')
ssh "$HOST" 'mkdir -p ~/xterra/dark/xterra_loco/mjlab/assets ~/xterra/policies'
"${RS[@]}" "$D/scripts/" "$HOST:xterra/dark/scripts/"
"${RS[@]}" "$D/xterra_loco/mjlab/assets/dhav1w/" "$HOST:xterra/dark/xterra_loco/mjlab/assets/dhav1w/"
"${RS[@]}" --exclude final_weights.pt "$D/submission/" "$HOST:xterra/dark/submission/"
"${RS[@]}" --exclude runs/ "$XT/ops_kit/" "$HOST:xterra/ops_kit/"
for p in "$@"; do
  # zsh does not treat '#' as a comment when a line is pasted, so a trailing note
  # ("# on the Mac") arrives here as extra arguments. Ignore anything that is not a policy file.
  case "$p" in
    *.pt) [ -f "$p" ] || { echo "[push] not a file: $p" >&2; exit 1; } ;;
    *) echo "[push] skip (not a .pt policy): $p" >&2; continue ;;
  esac
  name="$(basename "$(dirname "$p")")"
  ssh "$HOST" "mkdir -p ~/xterra/policies/$name"
  "${RS[@]}" "$p" "$HOST:xterra/policies/$name/final.pt"
  [ -f "$(dirname "$p")/deploy.yaml" ] && "${RS[@]}" "$(dirname "$p")/deploy.yaml" "$HOST:xterra/policies/$name/deploy.yaml"
done
echo "[push] done. First time on a new instance:  ssh vast  then  tmux new -s setup  and  bash ~/xterra/ops_kit/isaac/setup_isaac.sh"
