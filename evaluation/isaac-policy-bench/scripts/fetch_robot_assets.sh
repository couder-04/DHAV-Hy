#!/usr/bin/env bash
# Copies the DHAV-Hy robot description from YOUR copy of the official repository into assets/ (it is not shipped here: it has its own license,
# see docs/ROBOT_ASSETS.md). Nothing is downloaded; you point it at a folder you already have.
#   bash scripts/fetch_robot_assets.sh /path/to/official-repo/xterra_loco/mjlab/assets/dhav1w
# The source folder must contain: xmls/dhav1w.xml  xmls/scene_flat.xml  urdf/dhav1w_rl.urdf  meshes/  LICENSE
# (dhav1w_constants.py is optional). The LICENSE file is copied unmodified and must stay next to the files.
set -euo pipefail
SRC="${1:?usage: fetch_robot_assets.sh <folder with xmls/ urdf/ meshes/ LICENSE>}"
HERE="$(cd "$(dirname "$0")/.." && pwd)"; DST="$HERE/assets"
for f in xmls/dhav1w.xml xmls/scene_flat.xml urdf/dhav1w_rl.urdf LICENSE; do
  [ -f "$SRC/$f" ] || { echo "missing $SRC/$f"; exit 1; }
done
[ -d "$SRC/meshes" ] || { echo "missing $SRC/meshes"; exit 1; }
mkdir -p "$DST"
cp -r "$SRC/xmls" "$SRC/urdf" "$SRC/meshes" "$DST/"
cp "$SRC/LICENSE" "$DST/LICENSE"
for f in dhav1w_constants.py; do [ -f "$SRC/$f" ] && cp "$SRC/$f" "$DST/$f" || true; done
echo "copied the robot description into $DST"
echo "It is covered by assets/LICENSE (xTerra Robotics). Do not commit it to a public repository: assets/ is in .gitignore."
echo "next: python scripts/policy_add.py --src <your policy folder> --name <name>"
