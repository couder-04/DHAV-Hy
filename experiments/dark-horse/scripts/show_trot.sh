#!/usr/bin/env bash
# Live viewer: trained CPG trot (g2, iteration 200), 2 m/s then 3 m/s then 1 m/s, 30 s each.
cd "$HOME/dark"; . .venv/bin/activate
export PYGLFW_LIBRARY_VARIANT=x11; unset WAYLAND_DISPLAY; export DISPLAY="${DISPLAY:-:0}"
P=~/kaggle_stage/out_gait1/results/g2/export/model_200/final.pt
for v in 2.0 3.0 1.0; do
  echo ">>> trot at command $v m/s"
  timeout -s KILL 38 python scripts/sim2sim_mujoco_dhav1w.py --model xterra_loco/mjlab/assets/dhav1w/xmls/scene_flat.xml \
    --policy "$P" --cmd-vel $v 0 0 --duration 30 --viewer 2>&1 | grep -E "ps=[0-9]*00 |Final:|Error|Traceback"
done
echo ">>> ALL DONE"
