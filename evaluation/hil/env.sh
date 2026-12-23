#!/usr/bin/env bash
# Source this from the repo root before any HIL command:
#   source env.sh
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export DHAV_ASSETS_DIR="$ROOT/dark/xterra_loco/mjlab/assets/dhav1w"
export ORG_STARTER="$ROOT/dark"
export ORG_TOOL_PKG="${ORG_TOOL_PKG:-xfarm}"
export ORG_ROBOT_TAG="${ORG_ROBOT_TAG:-dhav1w}"
export ORG_SHADOW="${ORG_SHADOW:-$ROOT/ops_kit/runs/org_shadow}"
# Headless Linux. A machine with a window can use: export MUJOCO_GL=glfw
export MUJOCO_GL="${MUJOCO_GL:-egl}"
