#!/usr/bin/env bash
# dhav-hybrid in the viewer with internal collisions drawn: h5 then h3, each 1 s at zero
# command so the zero-command stance shows, then 5 m/s.
cd "$HOME/dark"; . .venv/bin/activate
K=~/kaggle_stage/out_h/results
O=analysis/launch/collisions
PIDS=$(ps -eo pid,cmd | grep "[l]aunch_opt.py" | awk '{print $1}')
[ -n "$PIDS" ] && kill -STOP $PIDS
trap '[ -n "$PIDS" ] && kill -CONT $PIDS' EXIT
for arm in h5 h3; do
  echo ">>> dhav-hybrid $arm"
  timeout -s KILL 100 python scripts/show_collisions.py $K/$arm/export/model_1999/final.pt --cmd 5.0 --seconds 18 \
    --json $O/${arm}_cmd5_viewer.json 2>&1 | grep -E "INTERNAL|^ +[0-9]+\.[0-9]+ +[0-9]+\.[0-9]+ +[0-9]+\.[0-9]+ +[A-Za-z]|time\(s\)|Error|Traceback"
done
echo ">>> ALL DONE"
