#!/bin/bash
# Clone the official evaluation suite next to the code (read-only clone; nothing is pushed to it).
# Pinned to the exact commit all results in this repository were produced with.
set -euo pipefail
cd "$(dirname "$0")/.."
[ -d environments/.git ] || git clone https://github.com/energy-dust/environments.git environments
git -C environments checkout 6f6b09a8ee480d2b8b3c9400397f2828e58c73db
echo "envsuite ready: $(git -C environments rev-parse --short HEAD)"
echo "install its dependencies into the same environment:  uv pip install -e environments   (or: pip install -e environments)"
