#!/bin/bash
# mech_cpu: user-space container setup with udocker (PRoot: no root, no namespaces; works on the CentOS 7 kernel).
# DOWNLOADS ONLY, typed by the user on the login node: udocker itself, a Python 3.12 image (glibc 2.36), and the exact
# wheels collection needs (uv.lock versions; torch = the CPU build of the same version). Builds and runs happen in
# PBS jobs (udocker_smoke.pbs). Nothing is deleted; everything lives in ${PULSAR_HOME}.
#   bash ${PULSAR_HOME}/pulsar_design/design/pipeline/mech/udocker_setup.sh
set -euo pipefail
ROOT="${PULSAR_ROOT:-$HOME/pulsar_interIIT}"
MECH="$ROOT/pulsar_design/design/pipeline/mech"
export UDOCKER_DIR="$ROOT/.udocker"
VER=1.3.17
IMAGE=python:3.12-slim-bookworm
mkdir -p "$ROOT/downloads" "$ROOT/wheels"
U="$ROOT/udocker-$VER/udocker/udocker"                       # the tarball unpacks to udocker-<ver>/udocker/
if [[ ! -x "$U" ]]; then
    [[ -s "$ROOT/downloads/udocker-$VER.tar.gz" ]] || curl -sSfL \
        "https://github.com/indigo-dc/udocker/releases/download/$VER/udocker-$VER.tar.gz" -o "$ROOT/downloads/udocker-$VER.tar.gz"
    tar xzf "$ROOT/downloads/udocker-$VER.tar.gz" -C "$ROOT"
fi
"$U" install                                                  # fetches the PRoot tools into UDOCKER_DIR
"$U" pull "$IMAGE"
"$U" inspect -p s2py >/dev/null 2>&1 || "$U" create --name=s2py "$IMAGE"
# wheels for Python 3.12 / glibc 2.36, downloaded by pip inside the container (download only)
"$U" run --nobanner -v "$ROOT:/work" s2py \
    pip download --quiet --dest /work/wheels \
        --extra-index-url https://download.pytorch.org/whl/cpu \
        -r /work/pulsar_design/design/pipeline/mech/requirements_collect.txt \
        -c /work/pulsar_design/design/pipeline/mech/constraints_collect.txt
echo "udocker $("$U" --version 2>&1 | head -1), image $IMAGE, $(ls "$ROOT/wheels" | wc -l) wheels, $(du -sh "$ROOT/wheels" | cut -f1)"
ls "$ROOT/wheels" | grep -E "^(torch|mujoco|numpy|scipy)-"
