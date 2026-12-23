#!/usr/bin/env bash
# Run ON THE MAC: copy what the other laptop ("the peer") needs to host a HIL lane (~40 MB).
#
# The peer runs the physics, so it needs more than a Pi does: the two bench trees and xfarm, which
# s2r_hil.py's setup_env puts on sys.path, and copykit's measured leg curve.
#
#   bash push_to_peer.sh                       # stage a tarball to carry over (no ssh needed)
#   PEER_HOST=me@peer bash push_to_peer.sh     # rsync straight there, like push_to_pi.sh
#   bash push_to_peer.sh path/to/other.pt ...  # also include extra policies (deploy.yaml beside each)
#
# Staging is the default because ssh to the peer is not set up: it is plugged into its own Pi, on its own
# network. The tarball is the same file set either way, so the peer's tree_sha matches whichever you use.
#
# On the peer the files land as ~/xterra/… , then:
#   bash ~/xterra/ops_kit/peer/setup_peer_linux.sh
set -euo pipefail
XT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"     # the xTerra folder on the Mac
HOST="${PEER_HOST:-}"
STAGE="${PEER_STAGE:-$XT/runs/peer_payload}"
# `.git` is not optional to exclude: ops_kit is its own repository and its history is 535 MB, far more than
# everything else here put together. The peer's code identity is `tree_sha`, which needs no history.
EX=(--exclude __pycache__ --exclude .DS_Store --exclude '*.pyc' --exclude '*.egg-info'
    --exclude .git --exclude .git/ --exclude .venv --exclude '*.npz.tmp')

# Every path the rig imports from, and nothing else. `ops_kit/runs` is 600 MB of our own results and
# `xfarm/runs` is 2.6 GB; neither is code, and the peer records its own.
#   src                                          dest (under ~/xterra)
SET=(
  "ops_kit/                                      ops_kit/                                      --exclude runs/"
  "dark/scripts/                                 dark/scripts/                                 "
  "dark/xterra_loco/mjlab/assets/dhav1w/         dark/xterra_loco/mjlab/assets/dhav1w/         "
  "dark/submission/                              dark/submission/                              --exclude final_weights.pt"
  "dark/sf28_full/sim/                           dark/sf28_full/sim/                           --exclude runs/ --exclude out/"
  "sim2real_bench/                               sim2real_bench/                               "
  "sim2real-bench/                               sim2real-bench/                               --exclude tests/ --exclude docs/ --exclude examples/"
  "xfarm/xfarm/                                  xfarm/xfarm/                                  "
)

copy_to_stage() {
  rm -rf "$STAGE"
  mkdir -p "$STAGE"
  for row in "${SET[@]}"; do
    read -r src dest rest <<<"$row"
    [ -d "$XT/$src" ] || { echo "[push] missing $XT/$src" >&2; exit 1; }
    mkdir -p "$STAGE/$dest"
    # shellcheck disable=SC2086
    rsync -a "${EX[@]}" $rest "$XT/$src" "$STAGE/$dest"
  done
}

copy_to_host() {
  for row in "${SET[@]}"; do
    read -r src dest rest <<<"$row"
    [ -d "$XT/$src" ] || { echo "[push] missing $XT/$src" >&2; exit 1; }
    ssh "$HOST" "mkdir -p ~/xterra/$dest"
    # shellcheck disable=SC2086
    rsync -az "${EX[@]}" $rest "$XT/$src" "$HOST:xterra/$dest"
  done
}

if [ -n "$HOST" ]; then
  echo "[push] rsync to $HOST:xterra"
  copy_to_host
  for p in "$@"; do
    name="$(basename "$(dirname "$p")")"
    ssh "$HOST" "mkdir -p ~/xterra/policies/$name"
    rsync -az "$p" "$HOST:xterra/policies/$name/final.pt"
    [ -f "$(dirname "$p")/deploy.yaml" ] && rsync -az "$(dirname "$p")/deploy.yaml" "$HOST:xterra/policies/$name/deploy.yaml"
  done
  DEST="$HOST:xterra"
else
  echo "[push] staging to $STAGE (set PEER_HOST to rsync instead)"
  copy_to_stage
  for p in "$@"; do
    name="$(basename "$(dirname "$p")")"
    mkdir -p "$STAGE/policies/$name"
    cp "$p" "$STAGE/policies/$name/final.pt"
    [ -f "$(dirname "$p")/deploy.yaml" ] && cp "$(dirname "$p")/deploy.yaml" "$STAGE/policies/$name/deploy.yaml"
  done
  TAR="$STAGE.tar.gz"
  rm -f "$TAR"
  tar -czf "$TAR" -C "$(dirname "$STAGE")" "$(basename "$STAGE")"
  DEST="$TAR"
fi

# The code identity of what was just sent. The peer is not a git checkout, so `git_sha` there is "" and P1-7's
# same-code check would pass by comparing nothing; `tree_sha` hashes the files, so it is comparable. Print the
# Mac's value here and the peer's `runs/peer_env.json` after setup: they must be equal before a lane runs.
"$XT/.mujoco-venv/bin/python" - "$XT" "$STAGE" <<'EOF'
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(sys.argv[1]) / "ops_kit" / "hil"))
import lanes as LN
mac = LN.tree_sha(sys.argv[1])
print(f"[push] code sha  {LN.git_sha(sys.argv[1]) or '(not a checkout)'}"
      + ("  (UNCOMMITTED CHANGES)" if LN.git_dirty(sys.argv[1]) else ""))
print(f"[push] tree sha  {mac}")
stage = pathlib.Path(sys.argv[2])
if stage.is_dir():
    sent = LN.tree_sha(stage)
    print(f"[push] staged    {sent}" + ("  MATCHES" if sent == mac else "  DIFFERS — the payload is not this tree"))
    sys.exit(0 if sent == mac else 1)
EOF

cat <<MSG

[push] done -> $DEST
  On the peer:
    tar -xzf $(basename "${TAR:-payload.tar.gz}") && mv $(basename "$STAGE") ~/xterra     # if you carried the tarball
    bash ~/xterra/ops_kit/peer/setup_peer_linux.sh
  Then compare ~/xterra/runs/peer_env.json's tree_sha with the value above. A lane whose tree_sha differs is
  running other code, and P1-7 cannot see it because an rsync'd tree has no git sha.
MSG
