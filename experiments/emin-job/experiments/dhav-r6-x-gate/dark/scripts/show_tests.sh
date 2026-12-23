#!/usr/bin/env bash
# Live (windowed) replay of both checkpoints on every terrain, 12 s each.
cd "$HOME/dark"; . .venv/bin/activate
export PYGLFW_LIBRARY_VARIANT=x11; unset WAYLAND_DISPLAY; export DISPLAY="${DISPLAY:-:0}"
X=xterra_loco/mjlab/assets/dhav1w/xmls
A=$(ls -d logs/him_rsl_rl/mjlab/highspeed/phase1/*research_2k_b)/model_500.pt
B=$(ls ~/kaggle_stage/out_100/results/him_rsl_rl/mjlab/highspeed/phase1/*/model_99.pt)
for s in flat uneven stairs_h04 stairs_h10; do
  for pair in "iteration-1500:$A" "kaggle-99:$B"; do
    name=${pair%%:*}; ck=${pair#*:}
    echo ">>> $s / $name"
    timeout -s KILL 22 python scripts/sim2sim_mujoco_dhav1w.py --model $X/scene_$s.xml --policy "$ck" --cmd-vel 3.0 0 0 --duration 12 --viewer 2>&1 | grep -E "Final:|Error|Traceback"
  done
done
echo ">>> ALL DONE"
