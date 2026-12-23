#!/usr/bin/env bash
# S4 physics profile (1 Dec 2026, "find the bottleneck"): MuJoCo Warp's own benchmark
# (`mujoco_warp.testspeed`) on the organisers' robot on a flat floor, per-stage times
# (--event_trace), contacts / constraints per step (--measure_alloc) and solver iterations
# (--measure_solver). VARIANTS lists "<name>|<extra testspeed flags>" lines; model overrides that
# change the physics (cone, iterations) are measured for their cost only, not adopted here.
# Builds the offline S4 venv exactly as param/s4_smoke_steps.sh (same variables) unless VENV
# already holds one. Run inside a GPU allocation (sbatch, or srun --overlap into one).
#   OUT=<folder> SRC=... WHEELS=... REQUIREMENTS=... [EXTRA_FIND_LINKS TORCH_SITE S4_PYTHON VENV]
#   ROBOT_XML=<dhav1w.xml> [NWORLD=4096] [NSTEP=200] [DEVICE=cuda:0] bash param/s4_physics_profile.sh
set -euo pipefail
: "${OUT:?}" "${SRC:?}" "${WHEELS:?}" "${REQUIREMENTS:?}" "${ROBOT_XML:?}"
NWORLD="${NWORLD:-4096}"
NSTEP="${NSTEP:-200}"
DEVICE="${DEVICE:-cuda:0}"
VENV="${VENV:-${SLURM_TMPDIR:-/tmp}/robot_s4_venv_profile}"
mkdir -p "$OUT"
if [[ ! -x "$VENV/bin/python" ]]; then
    FIND_LINKS=(--find-links "$WHEELS")
    if [[ -n "${EXTRA_FIND_LINKS:-}" ]]; then FIND_LINKS+=(--find-links "$EXTRA_FIND_LINKS"); fi
    export UV_OFFLINE=1
    uv venv --python "${S4_PYTHON:-3.12}" "$VENV"
    uv pip install --python "$VENV/bin/python" --no-index --no-deps "${FIND_LINKS[@]}" \
        -r "$REQUIREMENTS"
    if [[ -n "${TORCH_SITE:-}" ]]; then
        site=$("$VENV/bin/python" -c "import sysconfig; print(sysconfig.get_paths()['purelib'])")
        echo "$TORCH_SITE" > "$site/zz_torch_site.pth"
    fi
fi
# The robot file has no floor: a wrapper next to a copy of it includes it and adds a plane. The
# robot file finds its meshes at ../meshes, so the copy keeps that layout (meshes linked).
mkdir -p "$OUT/model/xmls"
ln -sfn "$(cd "$(dirname "$ROBOT_XML")/../meshes" && pwd)" "$OUT/model/meshes"
cp "$ROBOT_XML" "$OUT/model/xmls/robot.xml"
SCENE="$OUT/model/xmls/scene_floor.xml"
cat > "$SCENE" <<XML
<mujoco model="dhav1w_floor">
  <include file="robot.xml"/>
  <worldbody>
    <geom name="floor" type="plane" size="0 0 0.05" contype="1" conaffinity="1"/>
  </worldbody>
</mujoco>
XML
DEFAULT_VARIANTS=$'v0_ours|--override=opt.integrator=implicitfast --nconmax=256 --njmax=1024
v1_measure_need|--override=opt.integrator=implicitfast --measure_alloc --measure_solver
v2_pyramidal_cost_only|--override=opt.integrator=implicitfast --override=opt.cone=pyramidal --nconmax=256 --njmax=1024
v3_iterations20_cost_only|--override=opt.integrator=implicitfast --override=opt.iterations=20 --nconmax=256 --njmax=1024'
while IFS='|' read -r name flags; do
    [[ -z "$name" ]] && continue
    # shellcheck disable=SC2086
    if "$VENV/bin/python" -m mujoco_warp.testspeed "$SCENE" --nworld "$NWORLD" --nstep "$NSTEP" \
        --keyframe 0 --device "$DEVICE" --event_trace $flags > "$OUT/$name.txt" 2>&1; then
        echo "$name: done ($OUT/$name.txt)"
    else
        echo "$name: FAILED (see $OUT/$name.txt)"
    fi
done <<< "${VARIANTS:-$DEFAULT_VARIANTS}"
