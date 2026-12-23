#!/usr/bin/env bash
# Live viewer: the Kaggle results, best first. Settle 1 s at zero command, then step to 5 m/s.
cd "$HOME/dark"; . .venv/bin/activate
export PYGLFW_LIBRARY_VARIANT=x11; unset WAYLAND_DISPLAY; export DISPLAY="${DISPLAY:-:0}"
X=xterra_loco/mjlab/assets/dhav1w/xmls/scene_flat.xml
K=~/kaggle_stage
# The optimiser would steal the CPU and put the viewer in slow motion.
PIDS=$(ps -eo pid,cmd | grep "[l]aunch_opt.py" | awk '{print $1}')
[ -n "$PIDS" ] && kill -STOP $PIDS
trap '[ -n "$PIDS" ] && kill -CONT $PIDS' EXIT
for pair in "dhav-train_t14_best:$K/out_t/results/t14/export/model_1999/final.pt" \
            "dhav-train_t8:$K/out_t/results/t8/export/model_1999/final.pt" \
            "dhav-hybrid_h5:$K/out_h/results/h5/export/model_1999/final.pt" \
            "dhav-hybrid_h3:$K/out_h/results/h3/export/model_1999/final.pt"; do
  name=${pair%%:*}; ck=${pair#*:}
  echo ">>> $name, command 5.0 m/s"
  timeout -s KILL 26 python scripts/sim2sim_mujoco_dhav1w.py --model $X --policy "$ck" \
    --cmd-vel 5.0 0 0 --go-at 1.0 --duration 18 --viewer --track-cam 2>&1 | grep -E "ps=[0-9]*00 |Final:|Error|Traceback"
done
echo ">>> ALL DONE"
