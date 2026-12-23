#!/usr/bin/env bash
# One-time setup of an x86-64 Linux laptop as a HIL rig host ("the peer"), for lane C.
#
# Run ON THE PEER, after push_to_peer.sh has copied ~/xterra over:
#
#   bash ~/xterra/ops_kit/peer/setup_peer_linux.sh              # install, then run the acceptance check
#   bash ~/xterra/ops_kit/peer/setup_peer_linux.sh --no-tests   # install only
#
# What the peer does: it runs the MuJoCo physics and talks over UDP to a brain — either the Pi plugged into
# it (lane C) or an emulator process on the peer itself (a screening lane). It does NOT need a GPU, a display,
# or a joystick: setup_env sets MUJOCO_GL=disable and the rig drives the robot over the wire.
#
# This is the Pi's setup_rpi4.sh for a laptop, with three differences that matter:
#   - x86-64, not aarch64;
#   - the pins come from ops_kit/peer/requirements_hil.txt, read off the Mac's live venv. MuJoCo and numpy
#     decide the physics and the scoring, so lane C's rows belong in one report with lanes A and B only if
#     these match. They will still not match bit for bit across architectures, which is why each machine
#     checks against its own golden trace;
#   - torch comes from the CPU index. PyPI's x86-64 torch is the CUDA build: multi-gigabyte, and on a
#     screening lane, where this laptop is the brain, it would run the policy on hardware the robot has not
#     got. The brain's torch IS compared across board lanes, where the brain is a Pi.
set -euo pipefail
WANT_TESTS=1
[ "${1:-}" = "--no-tests" ] && WANT_TESTS=0
XT="${XTERRA_DIR:-$HOME/xterra}"
VENV="${XTERRA_VENV:-$HOME/xterra-venv}"
REQ="$XT/ops_kit/peer/requirements_hil.txt"
say() { printf '\n\033[1;36m[peer]\033[0m %s\n' "$*"; }
die() { printf '\n\033[1;31m[peer] %s\033[0m\n' "$*" >&2; exit 1; }

[ -f "$REQ" ] || die "no $REQ. Run push_to_peer.sh from the Mac first."

arch="$(uname -m)"
[ "$arch" = "x86_64" ] || die "this script is for an x86-64 Linux laptop (uname -m = x86_64); found $arch.
A Raspberry Pi uses ops_kit/rpi4/setup_rpi4.sh instead."
[ "$(uname -s)" = "Linux" ] || die "this script is for Linux; found $(uname -s)."
. /etc/os-release
say "OS: ${PRETTY_NAME:-unknown}, $(nproc) cores, $(awk '/MemTotal/{printf "%.1f GB", $2/1048576}' /proc/meminfo) RAM"

# 3.12 specifically: the pins were resolved for it, and torch 2.15.0+cpu has no wheel for every other minor.
PY=""
for c in python3.12 python3; do
  command -v "$c" >/dev/null 2>&1 || continue
  v="$("$c" -c 'import sys; print("%d.%d" % sys.version_info[:2])')"
  [ "$v" = "3.12" ] && { PY="$c"; break; }
done
if [ -z "$PY" ]; then
  say "installing Python 3.12"
  sudo apt-get update -y
  sudo DEBIAN_FRONTEND=noninteractive apt-get install -y python3.12 python3.12-venv python3.12-dev \
    || die "could not install Python 3.12 from apt. On Ubuntu 22.04 add the deadsnakes PPA, or install
3.12 another way; then re-run. The pins in requirements_hil.txt were resolved for 3.12 and the Mac runs
3.12.13, so another minor version is a different environment, not this one."
  PY=python3.12
fi
say "python: $("$PY" -c 'import sys; print(sys.version.split()[0])') ($PY)"

say "apt packages (build tools, rsync, ping, and the GL libraries MuJoCo links against even when not rendering)"
sudo apt-get update -y
# iputils-ping: LinkMonitor runs one `ping -n -i 1 -O` per peer so a network dropout leaves evidence in the
# run's CSV rather than looking like a slow policy. A minimal image does not always have ping.
sudo DEBIAN_FRONTEND=noninteractive apt-get install -y \
  build-essential git rsync tmux curl iputils-ping \
  libgl1 libegl1 libgles2 libglu1-mesa libosmesa6 libopenblas0 || true

say "venv at $VENV"
[ -d "$VENV" ] || "$PY" -m venv "$VENV"
"$VENV/bin/pip" install --upgrade pip wheel
# torch first, from the CPU index, so the pinned +cpu wheel wins before anything else can pull in the CUDA one
"$VENV/bin/pip" install --index-url https://download.pytorch.org/whl/cpu \
  "$(grep -E '^torch==' "$REQ")"
"$VENV/bin/pip" install -r <(grep -vE '^\s*(#|$|torch==)' "$REQ")

cat > "$HOME/.xterra_env" <<EOF
# sourced by the xterra scripts on this laptop
export MUJOCO_GL=disable
export DARK_REPO=$XT/dark
export ORGM_WORK=\$HOME/.cache/xterra_orgm
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export PATH=$VENV/bin:\$PATH
EOF
grep -q xterra_env "$HOME/.bashrc" || echo '[ -f ~/.xterra_env ] && . ~/.xterra_env' >> "$HOME/.bashrc"
# shellcheck disable=SC1091
. "$HOME/.xterra_env"

say "what got installed"
# Also written to a file. The Mac cannot ssh to this laptop, so `peer_env.json` travelling back by hand is how
# lane C's environment gets checked against lanes A and B at all.
XTERRA_DIR="$XT" python - <<'EOF'
import json, os, pathlib, platform, sys
import mujoco, numpy, torch, yaml
print(f"  {platform.system()}/{platform.machine()}  python {sys.version.split()[0]}")
print(f"  mujoco {mujoco.__version__}  torch {torch.__version__}  numpy {numpy.__version__}  "
      f"pyyaml {yaml.__version__}")
xt = pathlib.Path(os.environ["XTERRA_DIR"])
sys.path.insert(0, str(xt / "ops_kit" / "hil"))
import lanes as LN
out = xt / "runs" / "peer_env.json"
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps({
    "host": platform.node(),
    "machine": f"{platform.system()}/{platform.machine()}",
    "python": platform.python_version(),
    "mujoco": mujoco.__version__, "torch": torch.__version__, "numpy": numpy.__version__,
    "pyyaml": yaml.__version__,
    # an rsync'd tree is not a checkout, so git_sha is "" here and tree_sha is the comparable identity
    "code_sha": LN.git_sha(xt), "tree_sha": LN.tree_sha(xt),
}, indent=2) + "\n")
print(f"  wrote {out}")
if "+cu" in torch.__version__ or torch.version.cuda:
    sys.exit("  REFUSING: this is a CUDA torch build. A screening lane here would run the policy on hardware "
             "the robot has not got. Reinstall from https://download.pytorch.org/whl/cpu")
if not torch.__version__.startswith("2.15.0"):
    sys.exit(f"  REFUSING: torch {torch.__version__}, not the pinned 2.15.0. Reinstall from "
             "https://download.pytorch.org/whl/cpu")
EOF

if [ "$WANT_TESTS" = 1 ]; then
  # The acceptance check for this machine. Not a formality: the rig has never run on Linux, and these cover
  # the wire's SO_TIMESTAMPNS branch, /dev/shm logging, the pacing clamp and the scoring the lane reports.
  say "acceptance check: ops_kit/hil/tests (a few minutes; it starts real rigs on localhost)"
  cd "$XT/ops_kit/hil"
  if python -m pytest tests -q 2>&1 | tail -30; then
    say "tests pass. This laptop can host a lane."
  else
    die "tests failed on this laptop. Send the output to the Mac before running a lane: a lane whose host
fails its own suite produces rows nobody can act on."
  fi
  # This machine's own golden trace, once the suite is green. An arm64 Mac and an x86-64 Linux box will not
  # match bit for bit (different torch and MuJoCo kernels in a closed loop), so the world check compares each
  # machine against a trace it recorded itself, and skips loudly until there is one.
  say "recording this laptop's golden world trace"
  HIL_RECORD_REF=1 python -m pytest tests/test_track_merge.py -q 2>&1 | tail -5
  say "commit tests/data/ref_hold5_off__Linux-x86_64.npz so this check stays a check"
fi

say "done. Next:
  the Pi for lane C:  bash ~/xterra/ops_kit/rpi4/setup_rpi4.sh   (on the Pi itself, over its own link)
  a screening lane:   bash emu/run_emu_rig.sh                    (from the rpi3 package, needs a Pi's card)"
